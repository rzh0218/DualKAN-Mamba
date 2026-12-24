"""ReLU-KAN 卷积的块级封装（接入方案 P0 / P1 / P2）。

- ReLUSharedEncoder ：共享编码器变体（P0：block_type="relu_kan_conv" 时第一级用 ReLUKANConv2d）
- ReLUKANConvBlock ：P0 的第一级块（ReLUKANConv2d → BN → ReLU → Conv → BN → ReLU）
- KANBlockRK        ：P1（token KANLinear + KANDepthwiseConv2d，替代原 KANBlock 内的 DWConv）
- UTargetDecoderRK  ：P2（U 型解码器变体，dec1/dec2 的高分辨率卷积可换 ReLUKANConv2d）

所有类的接口与原版（encoder.SharedEncoder / kan_block.KANBlock / dual_kan.UTargetDecoder）
保持一致，仅新增可选项；原文件一律不修改。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder import ConvBlock
from .kan_block import KANBlock
from .kan_linear import WaveletKANLinear
from .relu_kan_conv import ReLUKANConv2d, KANDepthwiseConv2d


class ReLUKANConvBlock(nn.Module):
    """P0：第一级 ReLU-KAN 卷积块。

    与 encoder.KANConvBlock 同接口，但核参数化用 ReLU-KAN 基（替代 B 样条）：
        ReLUKANConv2d → BN → ReLU → Conv → BN → ReLU
    """

    def __init__(self, in_channels: int, out_channels: int, n_basis: int = 8):
        super().__init__()
        self.layers = nn.Sequential(
            ReLUKANConv2d(in_channels, out_channels, 3, n_basis=n_basis, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ReLUSharedEncoder(nn.Module):
    """共享编码器变体（复制 SharedEncoder，仅扩展 block_type）。

    block_type:
        - "conv"（默认）：普通 ConvBlock，与原版完全一致
        - "relu_kan_conv"：第一级（全分辨率）用 ReLUKANConvBlock（P0），其余级普通卷积

    forward / forward_features 与原版 SharedEncoder 相同。
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32,
                 num_stages: int = 2, block_type: str = "conv", n_basis: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        self.block_type = block_type

        self.pool = nn.MaxPool2d(2)
        self.stages = nn.ModuleList()

        c_in = in_channels
        c_out = base_channels
        for stage_idx in range(num_stages):
            if block_type == "relu_kan_conv" and stage_idx == 0:
                self.stages.append(ReLUKANConvBlock(c_in, c_out, n_basis=n_basis))
            else:
                self.stages.append(ConvBlock(c_in, c_out))
            c_in = c_out
            c_out = c_out * 2

        self.out_channels = base_channels * (2 ** (num_stages - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x = stage(x)
            x = self.pool(x)
        return x

    def forward_features(self, x: torch.Tensor):
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
            x = self.pool(x)
        feats.append(x)
        return feats

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, base_channels={self.base_channels}, "
                f"num_stages={self.num_stages}, out_channels={self.out_channels}, "
                f"block_type={self.block_type}")


class KANBlockRK(nn.Module):
    """P1：KANBlock 变体——空间聚合用 KANDepthwiseConv2d（ReLU-KAN 深度可分离）。

    结构与 kan_block.KANBlock 一致（Tokenization → depth × (KANLinear → DWConv) → LN），
    仅把 DWConv（普通 3×3 深度可分离卷积）换成 KANDepthwiseConv2d：
    token KAN 负责跨通道混合，KAN 化深度卷积负责空间局部建模（小目标形状/边缘）。

    Args:
        in_channels / out_channels / depth / s_init: 与 KANBlock 相同
        n_basis: KANDepthwiseConv2d 基函数个数（默认8）
    """

    def __init__(self, in_channels: int, out_channels: int, depth: int = 3,
                 s_init: float = 1.0, n_basis: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depth = depth
        self.n_basis = n_basis

        self.tok_conv = nn.Conv2d(in_channels, out_channels, 1)
        self.tok_ln = nn.LayerNorm(out_channels)

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(nn.ModuleList([
                WaveletKANLinear(out_channels, out_channels, s_init=s_init),
                KANDepthwiseConv2d(out_channels, 3, n_basis=n_basis, padding=1),
            ]))

        self.out_ln = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        x = self.tok_conv(x)                                   # (B, C_out, H, W)
        x = x.flatten(2).transpose(1, 2).contiguous()          # (B, HW, C_out)
        x = self.tok_ln(x)
        for kan, dw in self.blocks:
            x = kan(x)                                          # (B, HW, C_out)
            x = x.transpose(1, 2).contiguous().view(B, -1, H, W)
            x = dw(x)                                           # KAN 化空间聚合
            x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.out_ln(x)
        x = x.transpose(1, 2).contiguous().view(B, -1, H, W)
        return x

    def extra_repr(self) -> str:
        return f"in={self.in_channels}, out={self.out_channels}, depth={self.depth}, n_basis={self.n_basis}"


class UTargetDecoderRK(nn.Module):
    """P2：U 型目标解码器变体（复制 dual_kan.UTargetDecoder）。

    在 dec1（256²）/ dec2（128²）高分辨率路径上，把第一个 3×3 卷积换成
    ReLUKANConv2d（轻量 n_basis，默认5），让核自适应小目标局部模式。

    Args:
        kan_conv_stages: 使用 KAN 卷积的解码级，1=dec1(256²)，2=dec2(128²)
                         （默认 (2,)：128² 计算/显存更友好；可试 (1,) 或 (1,2)）
        n_basis: 轻量基函数个数（默认5）
    """

    def __init__(self, in_channels: int = 96, f2_channels: int = 48,
                 f1_channels: int = 48, mid_channels: int = 64,
                 depth: int = 3, s_init: float = 1.0,
                 kan_conv_stages=(2,), n_basis: int = 5):
        super().__init__()
        self.kan_conv_stages = tuple(kan_conv_stages)
        self.n_basis = n_basis
        # 复用原 KANBlock 的 token 结构（64² 处 KAN 提取目标线索）
        self.kan = KANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
        self.dec3 = ConvBlock(mid_channels, mid_channels)                      # 64²
        self.dec2 = self._dec_block(mid_channels + f2_channels, mid_channels, 2)  # 128²
        self.dec1 = self._dec_block(mid_channels + f1_channels, 32, 1)         # 256²
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def _dec_block(self, in_ch: int, out_ch: int, stage: int) -> nn.Module:
        if stage in self.kan_conv_stages:
            return nn.Sequential(
                ReLUKANConv2d(in_ch, out_ch, 3, n_basis=self.n_basis, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
        return ConvBlock(in_ch, out_ch)

    def forward(self, feat: torch.Tensor, f2: torch.Tensor,
                f1: torch.Tensor) -> torch.Tensor:
        d = self.kan(feat)                                             # 64²
        d = self.dec3(d)
        d = F.interpolate(d, scale_factor=2, mode="bilinear",
                          align_corners=False)                         # 128²
        d = self.dec2(torch.cat([d, f2], dim=1))
        d = F.interpolate(d, scale_factor=2, mode="bilinear",
                          align_corners=False)                         # 256²
        d = self.dec1(torch.cat([d, f1], dim=1))
        return F.softplus(self.out_conv(d))

    def extra_repr(self) -> str:
        return f"kan_conv_stages={self.kan_conv_stages}, n_basis={self.n_basis}"
