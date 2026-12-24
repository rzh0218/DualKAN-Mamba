"""损失函数模块。

M3：四项加权损失 + TV正则 + 三阶段组合。
"""
from .bce_dice import BCEDiceLoss
from .seg_loss import SegLoss
from .recon_loss import ReconLoss
from .sparse_loss import SparseLoss
from .decouple_loss import DecoupleLoss
from .tv_loss import TVLoss
from .residual_loss import ResidualLoss
from .combined import CombinedLoss

__all__ = [
    "BCEDiceLoss",
    "SegLoss",
    "ReconLoss",
    "SparseLoss",
    "DecoupleLoss",
    "TVLoss",
    "ResidualLoss",
    "CombinedLoss",
]
