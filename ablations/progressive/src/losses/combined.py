"""总损失加权组合，支持三阶段训练策略。

三阶段损失组合（对应 SPEC §5）：
- Stage1（背景重建预训练）：冻结目标分支（T=0）
    L = λ_rec · L_rec(I, T=0, B) + λ_tv · TV(B)
- Stage2（目标分支监督训练）：冻结背景分支（或低LR）
    L = L_seg + λ_sparse · L_sparse + λ_res · L_res
- Stage3（联合微调）：全解冻
    L = λ_seg·L_seg + λ_rec·L_rec + λ_sparse·L_sparse + λ_dis·L_dis + λ_tv·TV(T)

总损失 L = 加权和，返回 dict 包含各分项便于日志记录。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .seg_loss import SegLoss
from .recon_loss import ReconLoss
from .sparse_loss import SparseLoss
from .decouple_loss import DecoupleLoss
from .tv_loss import TVLoss
from .residual_loss import ResidualLoss
from .sls_loss import ScaleLocationSensitiveLoss
from .amr_loss import AdaptiveMarginRankingLoss


class CombinedLoss(nn.Module):
    """三阶段总损失加权组合。

    Args:
        cfg: 配置 dict，需包含 loss 字段（各 λ 权重）
    """

    def __init__(self, cfg: dict):
        super().__init__()
        loss_cfg = cfg.get("loss", {})
        head_cfg = cfg.get("model", {}).get("head", {})
        eps = head_cfg.get("eps", 1e-6)

        # 各损失项
        self.seg_loss = SegLoss(
            bce_weight=loss_cfg.get("bce_weight", 0.25),
            dice_weight=loss_cfg.get("dice_weight", 0.25),
            iou_weight=loss_cfg.get("iou_weight", 0.5),
        )
        self.recon_loss = ReconLoss()
        self.sparse_loss = SparseLoss(eps=eps)
        self.decouple_loss = DecoupleLoss(eps=eps)
        self.tv_loss = TVLoss()
        self.residual_loss = ResidualLoss()

        # SLS 损失（CVPR 2024）：loss.sls_weight > 0 时启用，作为 L_seg 的补充项
        self.sls_weight = loss_cfg.get("sls_weight", 0.0)
        self.sls_loss = ScaleLocationSensitiveLoss() if self.sls_weight > 0 else None

        # AMR Loss（Adaptive Margin Ranking Loss）：loss.amr_weight > 0 时启用
        self.amr_weight = loss_cfg.get("amr_weight", 0.0)
        self.amr_loss = AdaptiveMarginRankingLoss(
            tau0=loss_cfg.get("amr_tau0", 0.5),
            delta=loss_cfg.get("amr_delta", 0.1),
            top_k_ratio=loss_cfg.get("amr_top_k_ratio", 0.1),
        ) if self.amr_weight > 0 else None

        # 权重
        self.lambda_seg = loss_cfg.get("lambda_seg", 1.0)
        self.lambda_rec = loss_cfg.get("lambda_rec", 1.0)
        self.lambda_sparse = loss_cfg.get("lambda_sparse", 1e-3)
        self.lambda_decouple = loss_cfg.get("lambda_decouple", 0.1)
        self.lambda_tv = loss_cfg.get("lambda_tv", 1e-3)
        self.lambda_res = loss_cfg.get("lambda_res", 0.5)

        # R4b：T_coarse 位置监督（loss.lambda_pos > 0 时启用，stage2/3 生效）
        # 乘性注入下 T = T_coarse·(1+clamp(softplus(T_detail),2))，但 R3 归因显示
        # T_coarse 目标处绝对值仅 ~1e-4（B 塌陷假满足 → 无学习压力），detail 梯度
        # ∝ T_coarse 被缩放 1e4 倍而学不动 → 目标处 P 不饱和 → 漏检 43。
        # 本项直接监督 T_coarse 与 GT（上采样对齐），逼 T_coarse 在目标处给出
        # 强响应：乘性注入后 T 自动饱和；背景处 T_coarse 由 BCE 负信号压制保持≈0
        # → 虚警不回升；T_coarse 涨大后 detail 梯度死锁自动解开。
        # 实现用 MSE 回归（v2，multpos 实验证伪 soft-Dice：T_coarse≈0 → sigmoid 全图
        # 0.5，Dice 梯度被 1/N 稀释、loss 卡死 0.9988 无效；MSE 每像素梯度独立无稀释）。
        self.lambda_pos = loss_cfg.get("lambda_pos", 0.0)

        # A2 辅助监督：H/2 和全分辨率解码特征上接 1×1 logits 头，BCE+Dice 直接监督
        # 权重：0.2*L_aux_half + 0.4*L_aux_full（全分辨率权重更高）
        # Stage1 关闭（T=0），Stage2/3 启用
        self.lambda_aux_half = loss_cfg.get("lambda_aux_half", 0.0)
        self.lambda_aux_full = loss_cfg.get("lambda_aux_full", 0.0)

    def _position_loss(self, Tc: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """MSE 位置监督：T_coarse（32²）上采样到 mask 分辨率后直接回归 GT。

        目标处 Tc≈1e-4 → 每像素梯度 ≈2，直接把 T_coarse 拉到 ~1（乘性注入后 T 饱和）；
        背景处 Tc≈0 → 梯度≈0，配合 BCE 负信号保持虚警低位。小目标像素少但梯度
        不随全图稀释（对比 v1 soft-Dice 的 1/N² 稀释）。
        """
        m = (mask > 0.5).float()
        Tc_up = F.interpolate(Tc, size=m.shape[-2:], mode="bilinear", align_corners=False)
        return F.mse_loss(Tc_up, m)

    def _aux_loss(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """辅助监督损失：BCE + Dice（logits 口径，无需提前 sigmoid）。

        Args:
            logits: 辅助头输出 (B,1,H',W')，未 sigmoid
            mask: GT (B,1,H,W) ∈ {0,1}
        """
        m = (mask > 0.5).float()
        if logits.shape[-2:] != m.shape[-2:]:
            logits = F.interpolate(logits, size=m.shape[-2:], mode="bilinear",
                                   align_corners=False)
        # 数值防御：aux 头权重爆炸输出 ±inf 时，
        # bce_with_logits(inf) 会产生 nan（0×inf 情形）污染整段训练。
        # clamp 到 sigmoid 饱和区外即可（正常 logits 远小于该界，不影响数值）。
        logits = logits.clamp(-50.0, 50.0)
        bce = F.binary_cross_entropy_with_logits(logits, m)
        prob = torch.sigmoid(logits)
        inter = (prob * m).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + m.sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
        return bce + dice.mean()

    def forward(self, outputs: dict, batch: dict, stage: int = 3) -> dict:
        """计算总损失。

        Args:
            outputs: 模型输出 dict，含 pred(P), T, B, D
            batch: 数据 batch dict，含 image(I), mask(M_gt)
            stage: 训练阶段（1/2/3）

        Returns:
            dict: {
                "loss": 总损失（标量，可 backward）,
                "loss_seg": L_seg,
                "loss_rec": L_rec,
                "loss_sparse": L_sparse,
                "loss_decouple": L_dis,
                "loss_tv": TV,
                "loss_res": L_res,
            }
            未启用的损失项值为 0.0（detach 的零张量）。
        """
        image = batch["image"]
        mask = batch["mask"]
        P = outputs["pred"]
        T = outputs["T"]
        B = outputs["B"]

        # 初始化各分项为零
        zero = torch.tensor(0.0, device=image.device)
        loss_seg = zero
        loss_rec = zero
        loss_sparse = zero
        loss_decouple = zero
        loss_tv = zero
        loss_res = zero
        loss_sls = zero
        loss_amr = zero
        loss_pos = zero
        loss_aux = zero

        if stage == 1:
            # Stage1：背景重建预训练，L = λ_rec·L_rec + λ_tv·TV(B)
            # 目标分支已冻结（T=0），L_rec 退化为 ||I−B||
            loss_rec = self.recon_loss(image, T, B)
            loss_tv = self.tv_loss(B)
            total = self.lambda_rec * loss_rec + self.lambda_tv * loss_tv

        elif stage == 2:
            # Stage2：目标分支监督训练
            # L = L_seg + λ_sparse·L_sparse + λ_res·L_res (+ λ_pos·L_pos)
            loss_seg = self.seg_loss(P, mask)
            loss_sparse = self.sparse_loss(T, B)
            loss_res = self.residual_loss(image, T, B)
            total = (
                self.lambda_seg * loss_seg
                + self.lambda_sparse * loss_sparse
                + self.lambda_res * loss_res
            )
            if self.lambda_pos > 0 and outputs.get("T_coarse") is not None:
                loss_pos = self._position_loss(outputs["T_coarse"], mask)
                total = total + self.lambda_pos * loss_pos
            if self.sls_loss is not None:
                loss_sls = self.sls_loss(P, mask)
                total = total + self.sls_weight * loss_sls
            if self.amr_loss is not None:
                loss_amr = self.amr_loss(P, mask)
                total = total + self.amr_weight * loss_amr
            if self.lambda_aux_half > 0 and outputs.get("aux_half") is not None:
                loss_aux = loss_aux + self.lambda_aux_half * self._aux_loss(outputs["aux_half"], mask)
            if self.lambda_aux_full > 0 and outputs.get("aux_full") is not None:
                loss_aux = loss_aux + self.lambda_aux_full * self._aux_loss(outputs["aux_full"], mask)
            total = total + loss_aux

        elif stage == 3:
            # Stage3：联合微调，全损失
            # L = λ_seg·L_seg + λ_rec·L_rec + λ_sparse·L_sparse + λ_dis·L_dis + λ_tv·TV(T)
            loss_seg = self.seg_loss(P, mask)
            if B is None:
                if self.lambda_rec or self.lambda_sparse or self.lambda_decouple:
                    raise ValueError("Single-target training requires all T/B losses off")
            else:
                loss_rec = self.recon_loss(image, T, B)
                loss_sparse = self.sparse_loss(T, B)
            if self.lambda_decouple != 0:
                loss_decouple = self.decouple_loss(T, B)
            loss_tv = self.tv_loss(T)
            total = (
                self.lambda_seg * loss_seg
                + self.lambda_rec * loss_rec
                + self.lambda_sparse * loss_sparse
                + self.lambda_decouple * loss_decouple
                + self.lambda_tv * loss_tv
            )
            if self.lambda_pos > 0 and outputs.get("T_coarse") is not None:
                loss_pos = self._position_loss(outputs["T_coarse"], mask)
                total = total + self.lambda_pos * loss_pos
            if self.sls_loss is not None:
                loss_sls = self.sls_loss(P, mask)
                total = total + self.sls_weight * loss_sls
            if self.amr_loss is not None:
                loss_amr = self.amr_loss(P, mask)
                total = total + self.amr_weight * loss_amr
            if self.lambda_aux_half > 0 and outputs.get("aux_half") is not None:
                loss_aux = loss_aux + self.lambda_aux_half * self._aux_loss(outputs["aux_half"], mask)
            if self.lambda_aux_full > 0 and outputs.get("aux_full") is not None:
                loss_aux = loss_aux + self.lambda_aux_full * self._aux_loss(outputs["aux_full"], mask)
            total = total + loss_aux

        else:
            raise ValueError(f"Invalid stage: {stage}. Must be 1, 2, or 3.")

        return {
            "loss": total,
            "loss_seg": loss_seg.detach(),
            "loss_rec": loss_rec.detach(),
            "loss_sparse": loss_sparse.detach(),
            "loss_decouple": loss_decouple.detach(),
            "loss_tv": loss_tv.detach(),
            "loss_res": loss_res.detach(),
            "loss_sls": loss_sls.detach(),
            "loss_amr": loss_amr.detach(),
            "loss_pos": loss_pos.detach(),
            "loss_aux": loss_aux.detach(),
        }
