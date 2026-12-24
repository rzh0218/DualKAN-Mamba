"""BCE + Dice + IoU 混合损失（复用自 IRKAN，增加 from_logits/iou_weight 参数）。

L = bce_weight · L_BCE + dice_weight · L_Dice + iou_weight · L_IoU

- BCE 保证像素级梯度下降稳定；
- Dice 对红外小目标场景的严重类别不平衡（目标像素 <0.1%）不敏感，
  迫使网络关注前景目标重叠区域；
- IoU（soft-IoU）直接优化评测指标（像素级 IoU），对"目标像素覆盖率不足、
  弱目标/目标边缘 P 低于阈值被漏检"（实测 tune2-ep185：29% GT 像素 P<0.5）
  有最强的矫正梯度，是本课题 tune3 分割监督主项。

本课题中 P = D/(D+τ) 已是 [0,1] 概率，使用 from_logits=False（BCELoss）；
IRKAN 原始版本输出 logits，使用 from_logits=True（BCEWithLogitsLoss）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """BCE + Dice + IoU 混合损失。

    Args:
        bce_weight: BCE 损失权重（默认0.5）
        dice_weight: Dice 损失权重（默认0.5）
        iou_weight: soft-IoU 损失权重（默认0.0，不启用）
        smooth: Dice/IoU 平滑常数（默认1.0）
        from_logits: 输入是否为未归一化 logits（True→BCEWithLogitsLoss，
                     False→BCELoss，输入需已在 [0,1]）
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5,
                 iou_weight: float = 0.0, smooth: float = 1.0, from_logits: bool = True):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.iou_weight = iou_weight
        self.smooth = smooth
        self.from_logits = from_logits
        if from_logits:
            self.bce = nn.BCEWithLogitsLoss()
        else:
            self.bce = nn.BCELoss()

    def forward(self, pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """计算损失。

        Args:
            pred: 预测图 (B,1,H,W)。from_logits=True 时为 logits，
                  from_logits=False 时为 [0,1] 概率
            targets: 真值 mask (B,1,H,W) ∈ {0,1}

        Returns:
            标量损失
        """
        # 全部在 fp32 下计算：Dice/IoU 在训练侧 AMP autocast 内会被降到 fp16，
        # probs.sum 达 65536（全1图）时 fp16 溢出 Inf → 损失 NaN；
        # pred clamp 兜底（P 数学上 ∈[0,1]，防御上游 NaN/越界传播）。
        with torch.cuda.amp.autocast(enabled=False):
            pred32 = torch.clamp(pred, 0.0, 1.0).float()
            targets32 = targets.float()
            bce_loss = self.bce(pred32, targets32)

            if self.from_logits:
                probs = torch.sigmoid(pred32)
            else:
                probs = pred32

            intersection = (probs * targets32).sum(dim=(2, 3))
            sum_ = probs.sum(dim=(2, 3)) + targets32.sum(dim=(2, 3))
            dice = (2.0 * intersection + self.smooth) / (sum_ + self.smooth)
            dice_loss = 1.0 - dice.mean()

            iou = (intersection + self.smooth) / (sum_ - intersection + self.smooth)
            iou_loss = 1.0 - iou.mean()

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
            + self.iou_weight * iou_loss
        )
