"""ReLU-KAN 卷积层（arXiv:2406.02075v2 基函数 + ConvKAN 核参数化思想）。

设计动机（对应接入方案 P0/P1/P2）：
- 现有 `conv_kan.KANConv2d` 用 de Boor 递推计算 B 样条基函数，递归 + Python 循环，
  在卷积里逐像素算基函数又慢又吃显存；B 样条形状/位置训练中不可变。
- 本模块把基函数换成 ReLU-KAN 基（仅 ReLU / 乘法 / 平方，完全向量化）：

      R_i(x) = [ReLU(e_i - x) * ReLU(x - s_i)]^2 * 16 / (e_i - s_i)^4

  e_i / s_i 为可学习参数（每输入通道一组），训练中自适应目标形状与位置；
  铃形、有界、光滑（平方），对低信噪比输入（红外小目标）比原始样条更稳。

三个层：
- ReLUKANConv2d        ：标准卷积核参数化（base 线性核 + spline 基组合），P0/P2 用
- KANDepthwiseConv2d   ：深度可分离版（groups=channels），P1（KANBlock 内 DWConv 替换）用

与 `conv_kan.KANConv2d` 接口对齐：forward(x) -> y，不依赖外部库。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_relu_kan_basis(x: torch.Tensor, s: torch.Tensor,
                           e: torch.Tensor) -> torch.Tensor:
    """ReLU-KAN 基函数。

    R_i(x) = [ReLU(e_i - x) * ReLU(x - s_i)]^2 * 16 / (e_i - s_i)^4

    Args:
        x: (B, C, H, W) 输入
        s: (C, n_basis) 基函数左端点（可学习，每输入通道一组）
        e: (C, n_basis) 基函数右端点（可学习，每输入通道一组）

    Returns:
        basis: (B, C, n_basis, H, W)
    """
    B, C, H, W = x.shape
    n_basis = s.shape[-1]
    x = x.unsqueeze(-1)                              # (B, C, H, W, 1)
    s = s.view(1, C, 1, 1, n_basis)
    e = e.view(1, C, 1, 1, n_basis)
    # 铃形支撑域 [s_i, e_i]：左端 ReLU(e_i - x)、右端 ReLU(x - s_i)
    r = torch.relu(e - x) * torch.relu(x - s)
    # 归一化：max(r) = (e_i - s_i)^2 / 4 -> r^2 max = (e_i - s_i)^4 / 16
    denom = (e - s).clamp(min=1e-6) ** 4
    basis = (r ** 2) * (16.0 / denom)
    return basis.permute(0, 1, 4, 2, 3).contiguous()  # (B, C, n_basis, H, W)


def _init_basis_params(channels: int, n_basis: int, device=None, dtype=None):
    """初始化基位置：n_basis 个交叠铃形铺满 [-1, 1]（类比 ReLU-KAN 论文 Fig.3）。

    每输入通道一组 s/e，初始覆盖输入动态范围；训练中随参数学习自适应。
    """
    centers = torch.linspace(-1.0, 1.0, n_basis, device=device, dtype=dtype)
    half = 1.0 / max(n_basis - 1, 1)
    s = centers.view(1, -1).expand(channels, n_basis).contiguous() - half
    e = centers.view(1, -1).expand(channels, n_basis).contiguous() + half
    return s, e


class ReLUKANConv2d(nn.Module):
    """标准卷积的 ReLU-KAN 参数化。

    结构（与 KANConv2d 一致）：
        y = Conv2d(x, W_base) + Σ_i Conv2d(R_i(x), W_spline_i)

    spline 系数初始化为小量（×0.1），训练初期接近普通卷积、稳定起步；
    e/s 为可学习基位置，训练中自适应小目标形状/边缘等局部模式。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核尺寸（默认3）
        n_basis: ReLU-KAN 基函数个数（默认8；轻量场景可 4~5 减显存/计算）
        padding: 填充（默认1，保持分辨率）
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 n_basis: int = 8, padding: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.n_basis = n_basis
        self.padding = padding

        # 线性基卷积核（标准卷积）
        self.base_weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))

        # 样条系数卷积核：每个基函数一组 (out, in, k, k)
        self.spline_weight = nn.Parameter(
            torch.empty(out_channels, in_channels * n_basis, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.spline_weight, a=math.sqrt(5))
        with torch.no_grad():
            self.spline_weight.mul_(0.1)  # 初期接近普通卷积

        # 可学习基位置：每输入通道一组（C_in, n_basis）
        s, e = _init_basis_params(in_channels, n_basis)
        self.s = nn.Parameter(s)
        self.e = nn.Parameter(e)

        # 可学习残差尺度（per-output-channel）
        self.act_scale = nn.Parameter(torch.ones(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        base = F.conv2d(x, self.base_weight, padding=self.padding)
        basis = compute_relu_kan_basis(x, self.s, self.e)     # (B, C, N, H, W)
        basis = basis.view(B, C * self.n_basis, H, W)
        spline = F.conv2d(basis, self.spline_weight, padding=self.padding)
        return base + spline * self.act_scale.view(1, -1, 1, 1)

    def extra_repr(self) -> str:
        return (f"in={self.in_channels}, out={self.out_channels}, k={self.kernel_size}, "
                f"n_basis={self.n_basis}")


class KANDepthwiseConv2d(nn.Module):
    """深度可分离版 ReLU-KAN 卷积（groups=channels，每通道独立 KAN 核）。

    用途（P1）：替换 `kan_block.KANBlock` 内的 DWConv——token KAN 负责跨通道混合，
    空间局部聚合交给 KAN 化的深度可分离卷积，形成"token KAN + 卷积 KAN"互补。

    参数规模：base (C,1,k,k) + spline (C,N,k,k)，远小于标准 ReLUKANConv2d，
    适合在 KANBlock 内逐层使用而不显著增参。

    Args:
        channels: 输入 = 输出通道数
        kernel_size: 卷积核尺寸（默认3）
        n_basis: 基函数个数（默认8）
        padding: 填充（默认1，保持分辨率）
    """

    def __init__(self, channels: int, kernel_size: int = 3,
                 n_basis: int = 8, padding: int = 1):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.n_basis = n_basis
        self.padding = padding

        self.base_weight = nn.Parameter(
            torch.empty(channels, 1, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))

        self.spline_weight = nn.Parameter(
            torch.empty(channels, n_basis, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.spline_weight, a=math.sqrt(5))
        with torch.no_grad():
            self.spline_weight.mul_(0.1)

        s, e = _init_basis_params(channels, n_basis)
        self.s = nn.Parameter(s)
        self.e = nn.Parameter(e)

        self.act_scale = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        base = F.conv2d(x, self.base_weight, padding=self.padding, groups=self.channels)
        basis = compute_relu_kan_basis(x, self.s, self.e)     # (B, C, N, H, W)
        basis = basis.view(B, C * self.n_basis, H, W)
        spline = F.conv2d(basis, self.spline_weight, padding=self.padding,
                          groups=self.channels)
        return base + spline * self.act_scale.view(1, -1, 1, 1)

    def extra_repr(self) -> str:
        return (f"channels={self.channels}, k={self.kernel_size}, "
                f"n_basis={self.n_basis}")
