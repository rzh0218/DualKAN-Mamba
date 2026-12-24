"""KAN 线性层：Wav-KAN（墨西哥帽）与 Gaussian-KAN（高斯）。

复用自 IRKAN 的 WaveletKANLinear 结构，四矩阵 W/T/S/B 同维度：

    y_q = Σ_p [ w_qp · φ((x_p − t_qp) / s_qp) + b_qp · SiLU(x_p) ]

输入 x: (B, L, C_in)，输出 (B, L, C_out)。
W / T / S / B 均为 C_out × C_in 的可学习矩阵。

实现用 .sum(dim=) 而非 einsum，以兼容 Apple MPS 后端。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet import mexican_hat, gaussian_rbf


class _BaseKANLinear(nn.Module):
    """KAN 线性层基类：四矩阵结构 + SiLU 残差基。

    子类只需实现 _activation(z) 方法定义激活函数形状。
    """

    def __init__(self, in_channels: int, out_channels: int, s_init: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # 四个 C_out × C_in 可学习矩阵
        self.W = nn.Parameter(torch.randn(out_channels, in_channels) * 0.1)   # 激活权重
        self.T = nn.Parameter(torch.zeros(out_channels, in_channels))           # 平移（阈值）
        self.S = nn.Parameter(torch.full((out_channels, in_channels), s_init)) # 尺度（感受野）
        self.B = nn.Parameter(torch.randn(out_channels, in_channels) * 0.1)   # SiLU 基权重

    def _activation(self, z: torch.Tensor) -> torch.Tensor:
        """激活函数，子类实现。"""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C_in)
        # 转置后 .contiguous()，避免 MPS 后端反向传播时非连续张量报错
        T = self.T.t().contiguous()
        S = self.S.t().contiguous()
        W = self.W.t().contiguous()
        B = self.B.t().contiguous()
        # z: (B, L, C_in, C_out) —— 每对 (输入通道 p, 输出通道 q) 独立做激活变换
        z = (x.unsqueeze(-1) - T) / S
        phi = self._activation(z)                       # (B, L, C_in, C_out)
        # 对输入通道 p 求和：(B,L,C_in,C_out) * (C_in,C_out) -> (B,L,C_out)
        wave = (phi * W).sum(dim=2)
        base = (F.silu(x).unsqueeze(-1) * B).sum(dim=2)
        return wave + base

    def extra_repr(self) -> str:
        return f"in_channels={self.in_channels}, out_channels={self.out_channels}"


class WaveletKANLinear(_BaseKANLinear):
    """Wav-KAN 线性层：墨西哥帽小波激活。

    复用自 IRKAN。激活函数 ψ(z) = norm · (1−z²) · exp(−z²/2)。
    """

    def _activation(self, z: torch.Tensor) -> torch.Tensor:
        return mexican_hat(z)


class GaussianKANLinear(_BaseKANLinear):
    """Gaussian-KAN 线性层：高斯激活。

    与 WaveletKANLinear 结构完全一致，激活函数换为高斯 g(z) = exp(−z²/2)。
    对应 SPEC.md 中背景分支的高斯低通倾向：φ(x) = exp(−(x−t)²/2σ²)，
    其中 t 对应平移矩阵 T，σ 对应尺度矩阵 S。
    """

    def _activation(self, z: torch.Tensor) -> torch.Tensor:
        return gaussian_rbf(z)
