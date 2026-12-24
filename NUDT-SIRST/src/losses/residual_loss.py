"""残差监督损失 L_res = ||T − (I − B)||₁。

Stage2 中使用：约束目标分支学习"背景解释不了的部分"（即 I−B 残差），
结合分割真值判断"哪些高亮区域是真目标"，避免单纯学习所有高亮区域。

仅 Stage2 使用（背景分支冻结时）。
"""
import torch
import torch.nn as nn


class ResidualLoss(nn.Module):
    """L1 残差监督损失。

    Args:
        reduction: 缩减方式（默认 'mean'）
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, image: torch.Tensor, T: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """计算残差损失。

        Args:
            image: 输入原图 I (B,1,H,W)
            T: 目标强度场 (B,1,H,W) ≥ 0
            B: 背景强度场 (B,1,H,W) ≥ 0（Stage2 中冻结）

        Returns:
            标量损失 ||T − (I − B)||₁
        """
        residual = image - B  # 背景解释不了的部分
        loss = torch.abs(T - residual)
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
