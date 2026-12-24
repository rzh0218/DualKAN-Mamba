"""显式高斯空间平滑模块（gaussian_smooth，SPEC §3.4.5）。

真正意义上的空间低通：逐像素核宽的高斯平滑，深度可分离（先水平再垂直 1D 卷积）。
工程实现（SPEC §9 T5 / §10 R9 闭合）：σ 分桶 + 软插值 ——
- 将 σ∈[σ_min, σ_max] 离散为 K 个桶中心，预计算各桶 1D 高斯核（固定 buffer，不可训练）；
- 每个像素按 σ 到桶中心的距离做 softmax 软分配（对 σ 可微，梯度回传 σ 图）；
- 输出 = Σ_k w_k(x,y) · (桶 k 的深度可分离高斯卷积结果)。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSmooth2d(nn.Module):
    """逐像素核宽、深度可分离的显式高斯空间平滑。

    Args:
        channels: 输入通道数（分组卷积 groups=channels）
        sigma_min: 最小核宽（像素）
        sigma_max: 最大核宽（像素）
        n_buckets: σ 分桶数（默认 8）
    """

    def __init__(self, channels: int, sigma_min: float = 0.5, sigma_max: float = 4.0,
                 n_buckets: int = 8):
        super().__init__()
        assert sigma_max > sigma_min > 0
        self.channels = channels
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.n_buckets = int(n_buckets)

        # 桶中心与带宽
        self.register_buffer(
            "bucket_centers",
            torch.linspace(self.sigma_min, self.sigma_max, self.n_buckets),
        )
        self.bandwidth = (self.sigma_max - self.sigma_min) / self.n_buckets

        # 各桶 1D 高斯核（固定，不可训练），kernel_size = 2·max_radius + 1
        self.max_radius = int(math.ceil(3.0 * self.sigma_max))
        kernel_size = 2 * self.max_radius + 1
        idx = torch.arange(-self.max_radius, self.max_radius + 1, dtype=torch.float32)
        kernels = []
        for k in range(self.n_buckets):
            sigma_k = self.bucket_centers[k].item()
            radius_k = int(math.ceil(3.0 * sigma_k))
            g = torch.exp(-0.5 * (idx / sigma_k) ** 2)
            g[torch.abs(idx) > radius_k] = 0.0          # 严格支撑
            g = g / (g.sum() + 1e-12)
            kernels.append(g)
        self.register_buffer("kernel_1d", torch.stack(kernels))  # (K, Ks)

        self.padding = self.max_radius

    def _assign_weights(self, sigma: torch.Tensor) -> torch.Tensor:
        """软分配：w_k(x,y) = softmax_k(−(σ−σ_k)²/(2·bandwidth²))。

        Args:
            sigma: (B, 1, H, W)

        Returns:
            (B, n_buckets, H, W)，沿桶维归一化
        """
        d2 = (sigma - self.bucket_centers.view(1, -1, 1, 1)) ** 2
        logits = -d2 / (2 * self.bandwidth ** 2)
        return torch.softmax(logits, dim=1)             # (B, K, H, W)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 待平滑特征 (B, C, H, W)
            sigma: 逐像素核宽 (B, 1, H, W) ∈ [sigma_min, sigma_max]

        Returns:
            F_smooth: (B, C, H, W)
        """
        B, C, H, W = x.shape
        assert sigma.shape == (B, 1, H, W)
        w = self._assign_weights(sigma)                 # (B, K, H, W)
        K = self.n_buckets
        kh = self.kernel_1d.view(K, 1, 1, -1)           # (K,1,1,Ks) 水平
        kv = self.kernel_1d.view(K, 1, -1, 1)           # (K,1,Ks,1) 垂直
        out = torch.zeros_like(x)
        for k in range(K):
            x_h = F.conv2d(x, kh[k:k + 1].repeat(C, 1, 1, 1), groups=C,
                           padding=(0, self.padding))
            x_hv = F.conv2d(x_h, kv[k:k + 1].repeat(C, 1, 1, 1), groups=C,
                            padding=(self.padding, 0))
            out = out + w[:, k:k + 1] * x_hv
        return out

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, σ∈[{self.sigma_min}, {self.sigma_max}], "
            f"buckets={self.n_buckets}, kernel_size={2 * self.max_radius + 1}"
        )
