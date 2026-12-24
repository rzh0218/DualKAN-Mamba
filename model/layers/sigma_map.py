"""空间σ图生成模块（sigma_map，SPEC §3.4.4）。

流程：隐状态特征 F_ssm → 1×1 卷积 → （可选）双线性上采样 → Sigmoid m∈[0,1]
→ σ_spatial = σ_min + (σ_max − σ_min)·m ∈ [σ_min, σ_max]。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSigmaMap(nn.Module):
    """空间自适应核宽图：从 SSM 隐状态生成逐像素 σ。

    Args:
        in_channels: F_ssm 通道数
        sigma_min: 最小核宽（像素，默认 0.5）
        sigma_max: 最大核宽（像素，默认 4.0）
        upsample_factor: 1×1conv 后的双线性上采样倍率（默认 1，即保持特征分辨率）
    """

    def __init__(
        self,
        in_channels: int,
        sigma_min: float = 0.5,
        sigma_max: float = 4.0,
        upsample_factor: int = 1,
    ):
        super().__init__()
        assert sigma_max > sigma_min > 0
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.upsample_factor = int(upsample_factor)
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, f_ssm: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            f_ssm: SSM 隐状态/输出 (B, C, H', W')

        Returns:
            sigma_spatial: (B, 1, H', W') ∈ [sigma_min, sigma_max]
        """
        m = self.conv(f_ssm)                                # (B, 1, H', W')
        if self.upsample_factor > 1:
            m = F.interpolate(
                m, scale_factor=self.upsample_factor, mode="bilinear", align_corners=False
            )
        m = torch.sigmoid(m)                                # ∈ [0,1]
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * m
        return sigma

    def extra_repr(self) -> str:
        return (
            f"sigma∈[{self.sigma_min}, {self.sigma_max}], "
            f"upsample_factor={self.upsample_factor}"
        )
