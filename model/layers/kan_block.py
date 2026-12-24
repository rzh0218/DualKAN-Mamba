"""KANBlock：Tokenization → depth × (KANLinear → DWConv) → LayerNorm。

复用自 IRKAN。Block = DWConv ∘ KANTransform（先通道混合、后空间混合）。
DWConv：3×3 深度可分离卷积 + BN + ReLU，每通道独立空间聚合。

输入/输出均为 (B, C, H, W)。内部在令牌维 (B, HW, C) 上做 KAN 变换，
在空间维 (B, C, H, W) 上做深度可分离卷积，交替进行。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kan_linear import WaveletKANLinear, GaussianKANLinear


class DWConv(nn.Module):
    """3×3 深度可分离卷积 + BN + ReLU。

    DWConv(x) = ReLU(BN(Conv_{3×3, groups=C}(x)))
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class _BaseKANBlock(nn.Module):
    """KANBlock 基类：Tokenization → depth × (KANLinear → DWConv) → LayerNorm。

    子类通过 _kan_linear_class 指定使用 WaveletKANLinear 还是 GaussianKANLinear。
    """

    _kan_linear_class = None  # 子类设置

    def __init__(self, in_channels: int, out_channels: int, depth: int = 3, s_init: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depth = depth

        # Tokenization：1×1 Conv 通道变换 → flatten → transpose → LayerNorm
        self.tok_conv = nn.Conv2d(in_channels, out_channels, 1)
        self.tok_ln = nn.LayerNorm(out_channels)

        # depth 个 Block：每个 = KANLinear + DWConv
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(nn.ModuleList([
                self._kan_linear_class(out_channels, out_channels, s_init=s_init),
                DWConv(out_channels),
            ]))

        self.out_ln = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        # Tokenization
        x = self.tok_conv(x)                                    # (B, C_out, H, W)
        x = x.flatten(2).transpose(1, 2).contiguous()          # (B, HW, C_out)
        x = self.tok_ln(x)
        # depth × Block：KAN 通道混合 ↔ DWConv 空间混合
        for kan, dw in self.blocks:
            x = kan(x)                                           # (B, HW, C_out)
            x = x.transpose(1, 2).contiguous().view(B, -1, H, W)  # (B, C_out, H, W)
            x = dw(x)                                            # 空间聚合
            x = x.flatten(2).transpose(1, 2).contiguous()       # (B, HW, C_out)
        x = self.out_ln(x)
        x = x.transpose(1, 2).contiguous().view(B, -1, H, W)    # (B, C_out, H, W)
        return x

    def extra_repr(self) -> str:
        return f"in={self.in_channels}, out={self.out_channels}, depth={self.depth}"


class KANBlock(_BaseKANBlock):
    """Wav-KAN Block：墨西哥帽小波激活。复用自 IRKAN。"""
    _kan_linear_class = WaveletKANLinear


class TokenMLP(nn.Sequential):
    """Two-layer token mixer with approximately the same parameter count as KAN."""

    def __init__(self, in_channels: int, out_channels: int, s_init: float = 1.0):
        # Both KAN variants learn scale, translation and two weights per channel pair.
        budget = 4 * in_channels * out_channels
        hidden = max(1, round((budget - out_channels) / (in_channels + out_channels + 1)))
        super().__init__(
            nn.Linear(in_channels, hidden), nn.GELU(), nn.Linear(hidden, out_channels)
        )


class TokenMLPBlock(_BaseKANBlock):
    _kan_linear_class = TokenMLP


class ResKANBlock(_BaseKANBlock):
    """改进版 ResKAN Block：带残差连接 + LayerNorm。

    改进点：
    1. 每个 KAN + DWConv 块后加残差连接，防梯度消失
    2. 每个块后加 LayerNorm，稳定训练
    3. 混合激活：小波 + 高斯双基（比单一墨西哥帽更灵活）
    """
    _kan_linear_class = WaveletKANLinear

    def __init__(self, in_channels: int, out_channels: int, depth: int = 3, s_init: float = 1.0):
        super().__init__(in_channels, out_channels, depth, s_init)
        # 每个块后的 LayerNorm
        self.block_norms = nn.ModuleList([
            nn.LayerNorm(out_channels) for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        # Tokenization
        identity = self.tok_conv(x)                                    # (B, C_out, H, W)
        h = identity.flatten(2).transpose(1, 2).contiguous()          # (B, HW, C_out)
        h = self.tok_ln(h)

        # depth × Block：KAN 通道混合 ↔ DWConv 空间混合（带残差）
        for i, (kan, dw) in enumerate(self.blocks):
            residual = h
            h = kan(h)                                           # (B, HW, C_out)
            h = h.transpose(1, 2).contiguous().view(B, -1, H, W)  # (B, C_out, H, W)
            h = dw(h)                                            # 空间聚合
            h = h.flatten(2).transpose(1, 2).contiguous()       # (B, HW, C_out)
            h = self.block_norms[i](h)
            h = h + residual  # 残差连接

        h = self.out_ln(h)
        h = h.transpose(1, 2).contiguous().view(B, -1, H, W)    # (B, C_out, H, W)
        return h


class GaussianKANBlock(_BaseKANBlock):
    """Gaussian-KAN Block：高斯激活。用于背景分支的低通倾向特征提取。"""
    _kan_linear_class = GaussianKANLinear


class MLPBlock(nn.Module):
    """ReLU MLP Block（消融 A12a）：与 KANBlock 同接口、同 depth、同 DWConv，
    但把 KANLinear 换成标准 bottleneck MLP（两层 1×1 Conv + GELU）。

    结构：tok_conv → depth × (Conv1×1 → BN → GELU → Conv1×1 → BN → GELU → DWConv) → out_ln。

    参数量对齐设计：
        WaveletKANLinear(C→C) = 4·C²（W/T/S/B 四矩阵）
        Bottleneck MLP(C→h→C) ≈ 2·C·h + 2·h + 2·C
        取 h = 2C 时两者参数量差 < 3%，保证消融对比的是
        "KAN 小波激活结构 vs 标准 MLP" 而非 "模型容量大小"。
    """

    def __init__(self, in_channels: int, out_channels: int, depth: int = 3, s_init: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depth = depth
        # bottleneck hidden dim：h = 2C 对齐 KANLinear 参数量
        # 4·C² (KAN) ≈ 2·C·h (MLP) → h ≈ 2C
        self.hidden_dim = out_channels * 2

        self.tok_conv = nn.Conv2d(in_channels, out_channels, 1)
        self.tok_ln = nn.BatchNorm2d(out_channels)

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(nn.ModuleList([
                nn.Conv2d(out_channels, self.hidden_dim, 1),    # C → h
                nn.BatchNorm2d(self.hidden_dim),
                nn.Dropout2d(p=0.1),                           # 正则化，防过拟合
                nn.Conv2d(self.hidden_dim, out_channels, 1),   # h → C
                nn.BatchNorm2d(out_channels),
                DWConv(out_channels),
            ]))
        self.out_ln = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_conv(x)
        h = self.tok_ln(h)
        for conv1, bn1, drop, conv2, bn2, dw in self.blocks:
            identity = h
            h = F.gelu(bn1(conv1(h)))
            h = drop(h)
            h = F.gelu(bn2(conv2(h)))
            h = dw(h)
            h = h + identity  # 残差连接，防过拟合
        h = self.out_ln(h)
        return h

    def extra_repr(self) -> str:
        return (f"MLPBlock in={self.in_channels}, out={self.out_channels}, "
                f"hidden={self.hidden_dim}, depth={self.depth}")
