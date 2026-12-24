"""显著性掩蔽模块（saliency_mask，SPEC §3.4.2）。

M(x) = 1 / (1 + α·S(x))，其中 S(x) 为目标强度场 T 的 min-max 归一化显著性图
（detach 停止梯度，避免掩膜梯度干扰目标分支），空间对齐到特征分辨率。

α warmup：前 warmup_epochs 个 epoch 从 0 线性增至 alpha_max（默认 2.0）。
Stage1/2 目标分支冻结时外部应置 α=0（掩蔽关闭），Stage3 生效。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SaliencyMask(nn.Module):
    """显著性掩蔽：F_masked = F_gk · M(T_detach)。

    Args:
        alpha_max: 掩蔽强度上限（默认 2.0）
        warmup_epochs: α warmup 周期（默认 10）
        eps: min-max 归一化防除零
    """

    def __init__(self, alpha_max: float = 2.0, warmup_epochs: int = 10, eps: float = 1e-8):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.warmup_epochs = int(warmup_epochs)
        self.eps = eps
        self.alpha = 0.0  # 当前掩蔽强度，外部通过 set_alpha / warmup_alpha 更新

    def set_alpha(self, alpha: float) -> None:
        """直接设置 α（外部训练器控制，如 Stage3 前固定 0）。"""
        self.alpha = float(max(0.0, alpha))

    def warmup_alpha(self, epoch: int) -> None:
        """按 warmup 调度设置 α：epoch 0→warmup_epochs 内线性 0→alpha_max。"""
        if self.warmup_epochs <= 0:
            self.alpha = self.alpha_max
            return
        frac = min(1.0, max(0.0, epoch / self.warmup_epochs))
        self.alpha = frac * self.alpha_max

    def forward(self, f_gk: torch.Tensor, T: torch.Tensor):
        """前向传播。

        Args:
            f_gk: 背景分支 Gaussian-KAN 特征 (B, C, H', W')
            T: 目标强度场 (B, 1, H, W)（内部 detach）

        Returns:
            f_masked: (B, C, H', W')
            M: 掩膜 (B, 1, H', W') ∈ (0, 1]
        """
        B, C, Hp, Wp = f_gk.shape
        # S(x) = min-max 归一化 T（逐图），detach 阻止梯度回传目标分支
        S = T.detach()
        s_min = S.amin(dim=(2, 3), keepdim=True)
        s_max = S.amax(dim=(2, 3), keepdim=True)
        S = (S - s_min) / (s_max - s_min + self.eps)      # (B, 1, H, W) ∈ [0,1]
        # 空间对齐到特征分辨率
        if (S.shape[2], S.shape[3]) != (Hp, Wp):
            S = F.interpolate(S, size=(Hp, Wp), mode="bilinear", align_corners=False)
        M = 1.0 / (1.0 + self.alpha * S)                  # ∈ (0, 1]
        f_masked = f_gk * M
        return f_masked, M

    def extra_repr(self) -> str:
        return f"alpha={self.alpha:.3f} (max={self.alpha_max}, warmup={self.warmup_epochs})"
