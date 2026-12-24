"""损失函数构建入口。

M0: DummyLoss（BCE only）占位
M1: BCEDiceLoss（复用自 IRKAN）
M3: CombinedLoss（四项加权损失 + TV + 三阶段组合）
"""
import torch
import torch.nn as nn

from .bce_dice import BCEDiceLoss
from .combined import CombinedLoss


class DummyLoss(nn.Module):
    """占位损失（M0）：仅 BCE，用于 pipeline 验证。"""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, outputs: dict, batch: dict) -> dict:
        pred = outputs["pred"]
        mask = batch["mask"]
        loss_bce = self.bce(pred, mask)
        return {"loss": loss_bce, "loss_bce": loss_bce}


def build_loss(cfg: dict) -> nn.Module:
    """根据配置构建损失函数。

    M3 及之后使用 CombinedLoss（四项加权损失 + 三阶段组合）。

    Args:
        cfg: 配置 dict（需包含 loss 字段）

    Returns:
        nn.Module 损失函数实例
    """
    # M3：使用 CombinedLoss
    print("[INFO] M3: using CombinedLoss (four-term weighted + three-stage).")
    return CombinedLoss(cfg)
