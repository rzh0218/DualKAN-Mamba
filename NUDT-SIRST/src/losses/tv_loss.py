"""全变分正则 TV(X) = (1/HW) · Σ(|X(x+1,y)−X(x,y)| + |X(x,y+1)−X(x,y)|)。

- TV(T)：抑制目标分支吸收噪声与高频纹理（Stage3 使用）
- TV(B)：促进背景分支平滑（Stage1 预训练使用）
"""
import torch
import torch.nn as nn


class TVLoss(nn.Module):
    """全变分正则损失。

    Args:
        reduction: 缩减方式（默认 'mean'）
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """计算全变分正则。

        Args:
            x: 输入场 (B,C,H,W)

        Returns:
            标量 TV 损失 ≥ 0
        """
        # 水平方向差分：|X(x+1,y) - X(x,y)|
        diff_h = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        # 垂直方向差分：|X(x,y+1) - X(x,y)|
        diff_v = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])

        tv = diff_h.mean() + diff_v.mean()

        if self.reduction == "mean":
            return tv
        elif self.reduction == "sum":
            return tv * x.shape[0] * x.shape[2] * x.shape[3]
        return tv
