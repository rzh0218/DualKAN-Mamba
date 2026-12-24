"""分割监督损失 L_seg = 0.25·BCE(P, M_gt) + 0.25·Dice(P, M_gt) + 0.5·IoU(P, M_gt)。

在概率图 P ∈ [0,1] 上计算（本课题 P=D/(D+τ) 已是概率）。
BCE 保证像素级梯度稳定；Dice 对红外小目标严重类别不平衡不敏感；
IoU（tune3 新增）直接优化评测指标，专治目标像素覆盖率不足/弱目标漏检。

复用 BCEDiceLoss（from_logits=False）。
"""
import torch
import torch.nn as nn

from .bce_dice import BCEDiceLoss


class SegLoss(nn.Module):
    """分割监督损失。

    Args:
        bce_weight: BCE 权重（默认0.25）
        dice_weight: Dice 权重（默认0.25）
        iou_weight: IoU 权重（默认0.5）
        smooth: Dice/IoU 平滑常数（默认1.0）
    """

    def __init__(self, bce_weight: float = 0.25, dice_weight: float = 0.25,
                 iou_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        # P 已是 [0,1] 概率，故 from_logits=False（用 BCELoss）
        self.criterion = BCEDiceLoss(
            bce_weight=bce_weight,
            dice_weight=dice_weight,
            iou_weight=iou_weight,
            smooth=smooth,
            from_logits=False,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算分割损失。

        Args:
            pred: 概率图 P (B,1,H,W) ∈ [0,1]
            target: 真值 mask (B,1,H,W) ∈ {0,1}

        Returns:
            标量损失
        """
        return self.criterion(pred, target)
