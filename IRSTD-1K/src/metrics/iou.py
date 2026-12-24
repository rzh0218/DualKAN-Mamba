"""IoU 与 nIoU 指标。

- IoU (Intersection over Union)：像素级交并比，全局统计
- nIoU (normalized IoU)：图像级平均 IoU，每张图像单独计算后取平均
    红外小目标检测标准指标（DNANet、AGPCNet 等论文使用）

二值化阈值默认 0.5，可配置。
"""
import torch
import numpy as np


def compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """计算全局像素级 IoU。

    Args:
        pred: 预测概率图 (B,1,H,W) ∈ [0,1]
        target: 真值二值mask (B,1,H,W) ∈ {0,1}
        threshold: 二值化阈值

    Returns:
        IoU 值 ∈ [0,1]，若无目标且无预测则返回 1.0
    """
    pred_bin = (pred > threshold).float()
    target_bin = (target > 0.5).float()

    intersection = (pred_bin * target_bin).sum()
    union = pred_bin.sum() + target_bin.sum() - intersection

    if union.item() == 0:
        return 1.0  # 无目标且无预测，完美
    return (intersection / union).item()


def compute_niou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """计算图像级平均 nIoU（normalized IoU）。

    每张图像单独计算 IoU，然后取平均。对小目标更公平，
    避免大目标图像主导全局统计。

    Args:
        pred: 预测概率图 (B,1,H,W) ∈ [0,1]
        target: 真值二值mask (B,1,H,W) ∈ {0,1}
        threshold: 二值化阈值

    Returns:
        nIoU 值 ∈ [0,1]
    """
    pred_bin = (pred > threshold).float()
    target_bin = (target > 0.5).float()

    B = pred_bin.shape[0]
    ious = []

    for i in range(B):
        p = pred_bin[i]
        t = target_bin[i]
        intersection = (p * t).sum()
        union = p.sum() + t.sum() - intersection
        if union.item() == 0:
            ious.append(1.0)
        else:
            ious.append((intersection / union).item())

    return float(np.mean(ious))


def compute_iou_batch(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict:
    """计算 batch 级别的 IoU 指标。

    Args:
        pred: 预测概率图 (B,1,H,W)
        target: 真值二值mask (B,1,H,W)
        threshold: 二值化阈值

    Returns:
        dict: {"iou": 全局IoU, "niou": 图像级平均IoU}
    """
    return {
        "iou": compute_iou(pred, target, threshold),
        "niou": compute_niou(pred, target, threshold),
    }
