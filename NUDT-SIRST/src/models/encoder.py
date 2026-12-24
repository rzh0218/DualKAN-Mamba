"""共享浅层 CNN 编码器（M1 确定结构）。

结构：N 级下采样，基于 ConvBlock（2×Conv3×3+BN+激活）。

block_type 扩展：
- "conv": 普通 ConvBlock（默认）
- "kan_conv": 第一级用 KANConv2d（B 样条卷积核），其余级普通卷积
- "conv_kan": 旧版——ConvBlock 内 ReLU 换 KAN 激活（实验证明负增益，保留兼容）
"""
import torch
import torch.nn as nn

from .layers.conv_kan import ConvKANBlock, KANConv2d
from .layers.spd_conv import SPDConv


class ConvBlock(nn.Module):
    """2 × (Conv3×3 + BN + ReLU)。复用自 IRKAN。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class KANConvBlock(nn.Module):
    """第一级 KAN 卷积块：KANConv2d(B样条核) → BN → ReLU → Conv → BN → ReLU。

    只有第一层是 B 样条卷积核（全分辨率细节提取），第二层普通卷积稳定特征。
    """

    def __init__(self, in_channels: int, out_channels: int,
                 grid_size: int = 5, spline_order: int = 3):
        super().__init__()
        self.layers = nn.Sequential(
            KANConv2d(in_channels, out_channels, 3, grid_size=grid_size,
                      spline_order=spline_order, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SharedEncoder(nn.Module):
    """共享浅层 CNN 编码器。

    Args:
        in_channels: 输入通道数（红外灰度图=1）
        base_channels: 基础通道数（默认32，第二级=64）
        num_stages: 下采样级数（默认2）
        block_type: "conv"（默认，普通 Conv+ReLU）/ "conv_kan"（旧版，KAN 可学习激活）
                    / "kan_conv"（第一级 B 样条卷积核）
        downsample: "maxpool"（旧版默认）或 "spd_conv"（重排 + 3×3 Conv + BN + ReLU）
        max_channels: 可选通道上限；五级实验建议设为 4 * base_channels。
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32,
                 num_stages: int = 2, block_type: str = "conv",
                 downsample: str = "maxpool", max_channels: int = None):
        super().__init__()
        if num_stages < 1:
            raise ValueError("num_stages must be positive")
        if downsample not in ("maxpool", "spd_conv"):
            raise ValueError(f"Unknown downsample: {downsample}")
        if max_channels is not None and max_channels < base_channels:
            raise ValueError("max_channels must be at least base_channels")
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        self.block_type = block_type
        self.downsample = downsample
        self.max_channels = max_channels

        self.pool = nn.MaxPool2d(2)
        self.stages = nn.ModuleList()
        self.stage_channels = []

        c_in = in_channels
        c_out = base_channels
        for stage_idx in range(num_stages):
            if max_channels is not None:
                c_out = min(c_out, max_channels)
            self.stage_channels.append(c_out)
            if block_type == "conv_kan":
                # 旧版：ConvBlock 内 ReLU 换 KAN 激活
                self.stages.append(ConvKANBlock(c_in, c_out))
            elif block_type == "kan_conv" and stage_idx == 0:
                # 第一级用 B 样条卷积核（全分辨率细节提取）
                self.stages.append(KANConvBlock(c_in, c_out))
            else:
                self.stages.append(ConvBlock(c_in, c_out))
            c_in = c_out
            c_out = c_out * 2

        self.out_channels = self.stage_channels[-1]
        # None registers no parameters/buffers and leaves legacy checkpoints intact.
        self.downsamplers = (nn.ModuleList(SPDConv(c) for c in self.stage_channels)
                             if downsample == "spd_conv" else None)

    def _downsample(self, x: torch.Tensor, stage_idx: int) -> torch.Tensor:
        if self.downsamplers is None:
            return self.pool(x)
        return self.downsamplers[stage_idx](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入图像 (B, in_channels, H, W)

        Returns:
            F_enc: 编码特征 (B, out_channels, H/4, W/4)（num_stages=2 时）
        """
        for stage_idx, stage in enumerate(self.stages):
            x = stage(x)
            x = self._downsample(x, stage_idx)
        return x

    def forward_features(self, x: torch.Tensor):
        """返回各级 ConvBlock 输出（下采样前）+ 最终编码特征，供多尺度解码使用。

        注意：ConvBlock 保分辨率（padding=1），下采样由各级之后的所选模块完成，
        因此 feats[i]（下采样前）分辨率 = H/2^i，最终项为全部池化后的 H/2^n。

        Args:
            x: 输入图像 (B, in_channels, H, W)

        Returns:
            feats: list[Tensor]
                   feats[i]（i<n）: 第 i+1 级 ConvBlock 输出，形状 (B, C, H/2^i, W/2^i)
                   feats[n]: 最终编码特征 (B, out_channels, H/2^n, W/2^n)
                   （num_stages=2 → [全分辨率, H/2, H/4]）
        """
        feats = []
        for stage_idx, stage in enumerate(self.stages):
            x = stage(x)
            feats.append(x)
            x = self._downsample(x, stage_idx)
        feats.append(x)          # 最终（全部池化后）
        return feats

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, base_channels={self.base_channels}, "
                f"num_stages={self.num_stages}, out_channels={self.out_channels}, "
                f"downsample={self.downsample}, max_channels={self.max_channels}")
