"""ConvKAN：B 样条卷积核（CVPR 2024 ConvKAN 核心思想）。

真正的卷积 KAN 不是"换激活函数"，而是把卷积核参数化为 B 样条基函数的组合：

    y = W_base · x  +  Σ_i  W_spline_i · B_i(x)

其中 B_i(x) 是输入 x 经第 i 个 B 样条基函数逐点映射后的结果，
W_base 是线性基卷积核，W_spline 是可学习的样条系数卷积核。

相比固定核 + ReLU，B 样条核能自适应拟合更复杂的局部模式（边缘、
角点、小目标形状等），适合红外小目标这类高度非线性的局部响应。

实现：de Boor 递推计算 B 样条基函数（grid_size=5, order=3 → N=8 基）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def compute_b_spline_basis(x: torch.Tensor, n_basis: int, order: int,
                           grid_min: float = -1.0, grid_max: float = 1.0) -> torch.Tensor:
    """计算 open uniform B 样条基函数值（de Boor 递推）。

    0 阶基有 M = n_basis + order 个，逐阶递推到 order 阶得到 n_basis 个基。

    Args:
        x: (B, C, H, W) 输入
        n_basis: 目标阶（order 阶）基函数个数 = grid_size + order
        order: 样条阶数（degree）
        grid_min / grid_max: 内部网格范围

    Returns:
        basis: (B, C, n_basis, H, W)
    """
    B, C, H, W = x.shape
    device = x.device

    # 内部节点：n_inner + 1 个，均匀分布在 [grid_min, grid_max]
    n_inner = n_basis - order
    inner = torch.linspace(grid_min, grid_max, n_inner + 1, device=device)
    # open uniform：两端各 pad order 个重复节点
    knots = torch.cat([inner[:1].repeat(order), inner, inner[-1:].repeat(order)])
    M = knots.numel() - 1  # 0 阶基函数数 = n_basis + order

    x_flat = x.unsqueeze(-1)  # (B, C, H, W, 1)

    # 0 阶基：knots[i] <= x < knots[i+1]
    knots_l = knots[:M].view(1, 1, 1, 1, M)
    knots_r = knots[1:M + 1].view(1, 1, 1, 1, M)
    basis = ((x_flat >= knots_l) & (x_flat < knots_r)).float()
    # 右边界闭：x == knots[M] 归入最后一个基
    edge = (x_flat == knots[M]).float().squeeze(-1)  # (B, C, H, W)
    basis[..., -1] = basis[..., -1] + edge

    # de Boor 递推至 order 阶
    for k in range(1, order + 1):
        nb = M - k  # 本阶基函数数
        idx = torch.arange(nb, device=device)
        # 左项权重: (x - knots[i]) / (knots[i+k] - knots[i])
        lden = (knots[idx + k] - knots[idx]).clamp(min=1e-8)
        lw = (x_flat - knots[idx].view(1, 1, 1, 1, nb)) / lden.view(1, 1, 1, 1, nb)
        left = lw * basis[..., :nb]
        # 右项权重: (knots[i+k+1] - x) / (knots[i+k+1] - knots[i+1])
        rden = (knots[idx + k + 1] - knots[idx + 1]).clamp(min=1e-8)
        rw = (knots[idx + k + 1].view(1, 1, 1, 1, nb) - x_flat) / rden.view(1, 1, 1, 1, nb)
        right = rw * basis[..., 1:nb + 1]
        basis = left + right

    # (B, C, H, W, n_basis) -> (B, C, n_basis, H, W)
    return basis.permute(0, 1, 4, 2, 3).contiguous()


class KANConv2d(nn.Module):
    """B 样条卷积 KAN 层。

    结构：
        y = Conv2d(x, W_base) + Σ_i Conv2d(B_i(x), W_spline_i)

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核尺寸（默认3）
        grid_size: B 样条网格段数（默认5）
        spline_order: B 样条阶数（默认3）
        padding: 填充（默认1，保持分辨率）
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 grid_size: int = 5, spline_order: int = 3, padding: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.padding = padding
        self.n_basis = grid_size + spline_order

        # 线性基卷积核（标准卷积）
        self.base_weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))

        # 样条系数卷积核：每个基函数一组 (out, in, k, k)
        self.spline_weight = nn.Parameter(
            torch.empty(out_channels, in_channels * self.n_basis, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.spline_weight, a=math.sqrt(5))
        # 样条部分初始化为小量，训练初期接近普通卷积，稳定起步
        with torch.no_grad():
            self.spline_weight.mul_(0.1)

        # 可学习残差尺度（per-output-channel）
        self.act_scale = nn.Parameter(torch.ones(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: (B, C_in, H, W)

        Returns:
            y: (B, C_out, H, W)
        """
        B, C, H, W = x.shape

        # 线性部分
        base = F.conv2d(x, self.base_weight, padding=self.padding)

        # 样条部分：x 逐点经 B 样条基函数展开
        basis = compute_b_spline_basis(x, self.n_basis, self.spline_order)  # (B, C, N, H, W)
        # 展平通道：把每个通道的 N 个基并成一组
        basis = basis.view(B, C * self.n_basis, H, W)
        spline = F.conv2d(basis, self.spline_weight, padding=self.padding)

        out = base + spline * self.act_scale.view(1, -1, 1, 1)
        return out

    def extra_repr(self) -> str:
        return (f"in={self.in_channels}, out={self.out_channels}, k={self.kernel_size}, "
                f"grid={self.grid_size}, order={self.spline_order}, n_basis={self.n_basis}")


class KANActivation2d(nn.Module):
    """逐通道可学习 KAN 激活函数（多基函数混合，保留旧接口）。

    φ(x)_c = w_res_c · SiLU(x_c) + w_poly_c · x_c^2 + w_gauss_c · exp(-x_c^2)

    Args:
        channels: 通道数
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        # 每个基函数一个权重
        self.w_res = nn.Parameter(torch.ones(channels) * 0.5)
        self.w_poly = nn.Parameter(torch.zeros(channels))
        self.w_gauss = nn.Parameter(torch.ones(channels) * 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: (B, C, H, W)

        Returns:
            激活后特征 (B, C, H, W)
        """
        w_res = self.w_res.view(1, -1, 1, 1)
        w_poly = self.w_poly.view(1, -1, 1, 1)
        w_gauss = self.w_gauss.view(1, -1, 1, 1)

        res = F.silu(x)
        poly = x ** 2
        gauss = torch.exp(-x ** 2)

        return w_res * res + w_poly * poly + w_gauss * gauss

    def extra_repr(self) -> str:
        return f"channels={self.channels}"


class ConvKANBlock(nn.Module):
    """ConvKAN Block：2 × (Conv3×3 + BN + KAN激活)。

    与 encoder.ConvBlock 接口完全一致，可无缝替换。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = KANActivation2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = KANActivation2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        return x

    def extra_repr(self) -> str:
        return f"in_channels={self.conv1.in_channels}, out_channels={self.conv1.out_channels}"
