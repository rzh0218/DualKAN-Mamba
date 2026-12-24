"""归一化能量稀疏损失 L_sparse = mean(T̃)，T̃ = T / (T + B + ε)。

避免直接对 T 施加 L1 会最小化目标场总能量、把弱目标压没的问题。
在归一化能量域约束稀疏而非压缩绝对强度：目标像素 T̃→1，背景像素 T̃→0。

备选形式（仅对背景区域 Ω_bg 惩罚）将作为消融对照。
"""
import torch
import torch.nn as nn


class SparseLoss(nn.Module):
    """归一化能量稀疏损失。

    Args:
        eps: 防除零小常数（默认1e-6）
        reduction: 缩减方式（默认 'mean'）
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, T: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """计算稀疏损失。

        Args:
            T: 目标强度场 (B,1,H,W) ≥ 0
            B: 背景强度场 (B,1,H,W) ≥ 0

        Returns:
            标量损失 mean(T̃) ∈ [0,1]
        """
        T_tilde = T / (T + B + self.eps)
        if self.reduction == "mean":
            return T_tilde.mean()
        elif self.reduction == "sum":
            return T_tilde.sum()
        return T_tilde
