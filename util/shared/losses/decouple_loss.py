"""解耦损失 L_dis = mean(T̃ · B̃)，T̃=T/(T+B+ε)，B̃=B/(T+B+ε)。

物理含义：每个像素的能量分配不应模棱两可。若 T̃ 和 B̃ 同时接近 1
（即能量分配模糊，T≈B），乘积增大受惩罚，从而防止双分支坍缩（同质化）。
该形式消除了强度尺度差异带来的不公平惩罚。

边界：
- T=0 → T̃=0 → L_dis=0
- B=0 → B̃=0 → L_dis=0
- T=B → T̃=B̃=0.5 → L_dis=0.25（最大值）
"""
import torch
import torch.nn as nn


class DecoupleLoss(nn.Module):
    """归一化能量域解耦损失。

    Args:
        eps: 防除零小常数（默认1e-6）
        reduction: 缩减方式（默认 'mean'）
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, T: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """计算解耦损失。

        Args:
            T: 目标强度场 (B,1,H,W) ≥ 0
            B: 背景强度场 (B,1,H,W) ≥ 0

        Returns:
            标量损失 mean(T̃·B̃) ∈ [0, 0.25]
        """
        denom = T + B + self.eps
        T_tilde = T / denom
        B_tilde = B / denom
        product = T_tilde * B_tilde
        if self.reduction == "mean":
            return product.mean()
        elif self.reduction == "sum":
            return product.sum()
        return product
