"""AMR Loss：Adaptive Margin Ranking Loss。

核心思想：将分割任务转化为像素级排序问题——
约束「目标像素预测值 > 背景像素预测值」，且间隔 margin 随当前 IoU 自适应调整。
- IoU 高（简单样本）：margin 大，拉大类别间隔，巩固学习效果；
- IoU 低（难样本）：margin 小，降低学习难度，避免训练震荡。

为控制显存，只筛选「难分背景像素」（预测值高的背景像素）参与排序计算，
不做全图两两配对。

论文 Algorithm 1 关键点：
    1. margin τ 必须 detach()，不参与反向传播；
    2. 只取相关背景像素 B_rel（top-k 难分背景）参与 rank；
    3. 排序损失：max(0, τ - (p_t - p_b)) 的平均。
"""
import torch
import torch.nn as nn


class AdaptiveMarginRankingLoss(nn.Module):
    """自适应间隔排序损失。

    Args:
        tau0: 基础 margin（默认 0.5）
        delta: 平滑参数（默认 0.1，用于 soft-IoU 计算）
        top_k_ratio: 难分背景像素筛选比例（默认 0.1，取预测值最高的 10% 背景像素）
        eps: 防除零常数
    """

    def __init__(
        self,
        tau0: float = 0.5,
        delta: float = 0.1,
        top_k_ratio: float = 0.1,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.tau0 = tau0
        self.delta = delta
        self.top_k_ratio = top_k_ratio
        self.eps = eps

    def forward(self, pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """计算 AMR 损失。

        Args:
            pred: 概率图 P (B,1,H,W) ∈ [0,1]（sigmoid 后）
            targets: 真值 mask (B,1,H,W) ∈ {0,1}

        Returns:
            标量损失
        """
        with torch.cuda.amp.autocast(enabled=False):
            pred32 = torch.clamp(pred, 0.0, 1.0).float()
            tgt32 = targets.float()
            B, _, H, W = pred32.shape

            # ---- Step 1: 逐样本 soft-IoU ----
            inter = (pred32 * tgt32).sum(dim=(2, 3))
            union = pred32.sum(dim=(2, 3)) + tgt32.sum(dim=(2, 3)) - inter
            iou = (inter + self.delta) / (union + self.delta)  # (B,1)
            iou = iou.squeeze(1)  # (B,)

            # ---- Step 2: 自适应 margin（detach，不参与反向传播）----
            tau = self.tau0 + 0.5 * iou.detach()  # (B,)，IoU 越高 margin 越大

            # ---- Step 3: 逐样本筛选目标像素 + 难分背景像素 ----
            total_loss = 0.0
            valid_count = 0

            for b in range(B):
                p = pred32[b].reshape(-1)  # (HW,)
                g = tgt32[b].reshape(-1)   # (HW,)

                t_mask = g > 0.5   # 目标像素 mask
                b_mask = g < 0.5   # 背景像素 mask

                p_t = p[t_mask]    # 目标像素预测值 (N_t,)
                p_b_all = p[b_mask]  # 所有背景像素预测值 (N_b,)

                n_t = p_t.shape[0]
                n_b = p_b_all.shape[0]

                if n_t == 0 or n_b == 0:
                    # 无目标图或无背景图，跳过（或加 0 损失）
                    continue

                # ---- 筛选难分背景：取预测值最高的 top_k_ratio 个背景像素 ----
                k = max(1, int(n_b * self.top_k_ratio))
                # topk 返回值从大到小排序
                p_b_hard = torch.topk(p_b_all, k=k).values  # (k,)

                # ---- Step 4: 排序损失 max(0, τ - (p_t - p_b_hard)) ----
                # 广播：p_t (N_t, 1) - p_b_hard (1, k) → (N_t, k)
                diff = p_t.unsqueeze(1) - p_b_hard.unsqueeze(0)  # (N_t, k)
                hinge = torch.clamp(tau[b] - diff, min=0.0)  # (N_t, k)

                loss_b = hinge.mean()
                total_loss = total_loss + loss_b
                valid_count += 1

            if valid_count == 0:
                return pred32.sum() * 0.0  # 全空图，返回 0 梯度

            return total_loss / valid_count
