"""评估指标构建入口。

M6：实现完整评估指标（IoU、nIoU、Pd、Fa、参数量、FLOPs、FPS）。
"""
import torch
import torch.nn as nn

from .iou import compute_iou_batch
from .pd_fa import compute_pd_fa_batch
from .complexity import compute_complexity


class MetricsCalculator:
    """指标计算器，累积 batch 级别的统计量，最后输出完整指标报告。

    用法：
        calculator = MetricsCalculator(cfg)
        for batch in val_loader:
            outputs = model(batch["image"])
            calculator.update(outputs["pred"], batch["mask"])
        results = calculator.compute()
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        eval_cfg = cfg.get("eval", {})
        self.threshold = eval_cfg.get("threshold", 0.5)
        self.iou_threshold = eval_cfg.get("iou_threshold_for_pd", 0.3)
        self.fa_unit = eval_cfg.get("fa_unit", "per_frame")
        # 虚警后处理过滤参数（面积/形状过滤）
        filt = eval_cfg.get("filter", {}) or {}
        self.area_min = int(filt.get("area_min", 1))
        self.area_max = filt.get("area_max")  # None 或 int
        self.max_aspect = filt.get("max_aspect")  # None 或 float
        if self.area_max is not None:
            self.area_max = int(self.area_max)
        if self.max_aspect is not None:
            self.max_aspect = float(self.max_aspect)

        # 累积统计量
        self.total_iou_intersection = 0.0
        self.total_iou_union = 0.0
        self.per_image_ious = []
        self.total_tp = 0
        self.total_fn = 0
        self.total_fp = 0
        self.total_gt = 0
        self.num_images = 0
        self.total_pixels = 0
        self.total_fp_pixels = 0  # 像素级 FP 像素数（pred=1 & gt=0）

    def reset(self):
        """重置累积统计量。"""
        self.total_iou_intersection = 0.0
        self.total_iou_union = 0.0
        self.per_image_ious = []
        self.total_tp = 0
        self.total_fn = 0
        self.total_fp = 0
        self.total_gt = 0
        self.num_images = 0
        self.total_pixels = 0
        self.total_fp_pixels = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """更新累积统计量。

        Args:
            pred: 预测概率图 (B,1,H,W) ∈ [0,1]
            target: 真值二值mask (B,1,H,W) ∈ {0,1}
        """
        pred_bin = (pred > self.threshold).float()
        target_bin = (target > 0.5).float()

        # 虚警后处理：按面积/形状过滤预测连通域（IoU 与 Pd/Fa 用同一过滤后掩码）
        if self.area_min > 1 or self.area_max is not None or self.max_aspect is not None:
            from .pd_fa import filter_components
            pred_np_filtered = pred_bin.cpu().numpy()
            for i in range(pred_np_filtered.shape[0]):
                pred_np_filtered[i, 0] = filter_components(
                    pred_np_filtered[i, 0], self.area_min, self.area_max, self.max_aspect
                )
            pred_bin = torch.from_numpy(pred_np_filtered)

        B = pred_bin.shape[0]
        self.num_images += B
        self.total_pixels += pred_bin[0, 0].numel() * B

        # 全局 IoU 累积
        intersection = (pred_bin * target_bin).sum().item()
        union = (pred_bin.sum() + target_bin.sum() - intersection).item()
        self.total_iou_intersection += intersection
        self.total_iou_union += union

        # 像素级 FP 累积（pred=1 & gt=0 的像素数）
        self.total_fp_pixels += (pred_bin * (1 - target_bin)).sum().item()

        # 图像级 IoU
        for i in range(B):
            p = pred_bin[i]
            t = target_bin[i]
            inter = (p * t).sum().item()
            uni = (p.sum() + t.sum() - inter).item()
            if uni == 0:
                self.per_image_ious.append(1.0)
            else:
                self.per_image_ious.append(inter / uni)

        # Pd/Fa 累积（用 numpy 连通域分析）
        from .pd_fa import compute_pd_fa_single
        pred_np = pred_bin.cpu().numpy()
        target_np = target_bin.cpu().numpy()

        for i in range(B):
            result = compute_pd_fa_single(
                pred_np[i, 0], target_np[i, 0], self.iou_threshold
            )
            self.total_tp += result["tp"]
            self.total_fn += result["fn"]
            self.total_fp += result["fp"]
            self.total_gt += result["num_gt"]

    def compute(self) -> dict:
        """计算最终指标。

        Returns:
            dict: 完整指标报告
        """
        # IoU
        if self.total_iou_union == 0:
            iou = 1.0
        else:
            iou = self.total_iou_intersection / self.total_iou_union

        # nIoU（图像级平均）
        niou = sum(self.per_image_ious) / max(len(self.per_image_ious), 1)

        # Pd
        pd = self.total_tp / max(self.total_gt, 1)

        # Fa（目标级口径）
        if self.fa_unit == "per_frame":
            fa = self.total_fp / max(self.num_images, 1)
        elif self.fa_unit == "per_million_pixels":
            fa = self.total_fp / max(self.total_pixels, 1) * 1e6
        else:
            fa = -1.0

        # Fa_pixel（像素级虚警率，×10⁻⁶）：FP 像素数 / 总像素数 × 10⁶
        fa_pixel = self.total_fp_pixels / max(self.total_pixels, 1) * 1e6

        # Precision / F1（目标级，连通域匹配 IoU≥iou_threshold）
        precision = self.total_tp / max(self.total_tp + self.total_fp, 1)
        f1 = 2 * precision * pd / max(precision + pd, 1e-8)

        return {
            "iou": iou,
            "niou": niou,
            "pd": pd,
            "precision": precision,
            "f1": f1,
            "fa": fa,
            "fa_unit": self.fa_unit,
            "fa_pixel": fa_pixel,
            "fa_pixel_unit": "per_million_pixels",
            "fp_pixels": self.total_fp_pixels,
            "tp": self.total_tp,
            "fn": self.total_fn,
            "fp": self.total_fp,
            "num_gt": self.total_gt,
            "num_images": self.num_images,
            "threshold": self.threshold,
            "iou_threshold": self.iou_threshold,
        }


def build_metrics_calculator(cfg: dict) -> MetricsCalculator:
    """构建指标计算器。

    Args:
        cfg: 配置 dict

    Returns:
        MetricsCalculator 实例
    """
    return MetricsCalculator(cfg)
