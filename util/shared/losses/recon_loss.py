"""自监督重建损失 L_rec = ||I − (T + B)||₁。

以原图自身为监督，T+B 应逼近 I。非负强度场可直接相加，物理意义自洽。
噪声 n 期望为零，由背景分支平滑吸收；L1 对离群值稳健，可容忍小幅度噪声残差。

Stage1 中 T=0（目标分支冻结），退化为 L_rec = ||I − B||₁。
"""
import torch
import torch.nn as nn


class ReconLoss(nn.Module):
    """L1 重建损失。

    Args:
        reduction: 缩减方式（'mean' / 'sum'），默认 'mean'
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, image: torch.Tensor, T: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """计算重建损失。

        Args:
            image: 输入原图 I (B,1,H,W)，归一化 [0,1]
            T: 目标强度场 (B,1,H,W) ≥ 0
            B: 背景强度场 (B,1,H,W) ≥ 0

        Returns:
            标量损失 ||I − (T+B)||₁
        """
        recon = T + B
        loss = torch.abs(image - recon)
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
