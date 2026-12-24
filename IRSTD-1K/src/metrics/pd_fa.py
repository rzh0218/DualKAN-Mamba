"""Pd (检测率) 与 Fa (虚警率) 指标。

红外小目标检测标准指标，基于连通域分析：
- Pd (Probability of Detection)：正确检测目标数 / 真值目标总数
- Fa (False Alarm Rate)：误报数，支持 per_frame 和 per_million_pixels 两种口径

连通域匹配规则：
- 预测连通域与真值连通域的 IoU > 阈值（默认0.3）则认为匹配成功
- 每个真值目标最多匹配一个预测连通域（贪心匹配，按 IoU 降序）
"""
import torch
import numpy as np
from scipy import ndimage


def _get_connected_components(mask: np.ndarray) -> list:
    """提取二值mask中的连通域（8连通）。

    Args:
        mask: 二值mask (H,W) ∈ {0,1}

    Returns:
        list of dict: 每个连通域 {"label": int, "pixels": (N,2) array, "area": int}
    """
    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3)))
    components = []
    for label in range(1, num_features + 1):
        pixels = np.argwhere(labeled == label)
        components.append({
            "label": label,
            "pixels": pixels,
            "area": len(pixels),
        })
    return components


def _component_aspect(pixels: np.ndarray) -> float:
    """连通域 bbox 长宽比（max/min）。"""
    rows = pixels[:, 0]
    cols = pixels[:, 1]
    h = rows.max() - rows.min() + 1
    w = cols.max() - cols.min() + 1
    return max(h, w) / max(min(h, w), 1)


def filter_components(mask: np.ndarray,
                      area_min: int = 1,
                      area_max: int = None,
                      max_aspect: float = None) -> np.ndarray:
    """按面积/形状过滤二值掩码中的连通域，返回过滤后的掩码。

    虚警后处理：红外小目标面积通常 4~200px；过小的连通域多为孤立噪点，
    过大或条状的连通域多为背景误检。

    Args:
        mask: 二值mask (H,W) ∈ {0,1}
        area_min: 保留连通域的最小面积（滤小噪点）
        area_max: 保留连通域的最大面积（滤大块误检）
        max_aspect: 保留连通域的 bbox 长宽比上限（滤条状误检）

    Returns:
        np.ndarray: 过滤后的二值mask（去掉被滤组件的像素）
    """
    if area_min <= 1 and area_max is None and max_aspect is None:
        return mask
    out = np.zeros_like(mask)
    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3)))
    for label in range(1, num_features + 1):
        pixels = np.argwhere(labeled == label)
        area = len(pixels)
        if area < area_min:
            continue
        if area_max is not None and area > area_max:
            continue
        if max_aspect is not None and _component_aspect(pixels) > max_aspect:
            continue
        out[pixels[:, 0], pixels[:, 1]] = 1
    return out


def _component_iou(comp1: dict, comp2: dict, H: int, W: int) -> float:
    """计算两个连通域的 IoU。

    Args:
        comp1: 连通域1
        comp2: 连通域2
        H: 图像高度
        W: 图像宽度

    Returns:
        IoU 值 ∈ [0,1]
    """
    # 转为 set 加速
    set1 = set(map(tuple, comp1["pixels"]))
    set2 = set(map(tuple, comp2["pixels"]))
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    if union == 0:
        return 0.0
    return intersection / union


def compute_pd_fa_single(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    iou_threshold: float = 0.3,
) -> dict:
    """计算单张图像的 Pd 和 Fa 统计量。

    Args:
        pred_mask: 预测二值mask (H,W) ∈ {0,1}
        gt_mask: 真值二值mask (H,W) ∈ {0,1}
        iou_threshold: 连通域匹配 IoU 阈值

    Returns:
        dict: {
            "tp": 正确检测目标数,
            "fn": 漏检目标数,
            "fp": 误报数,
            "num_gt": 真值目标总数,
            "num_pred": 预测连通域总数,
        }
    """
    H, W = pred_mask.shape
    gt_components = _get_connected_components(gt_mask)
    pred_components = _get_connected_components(pred_mask)

    num_gt = len(gt_components)
    num_pred = len(pred_components)

    # 计算所有预测-真值对的 IoU
    iou_pairs = []
    for i, pred_comp in enumerate(pred_components):
        for j, gt_comp in enumerate(gt_components):
            iou = _component_iou(pred_comp, gt_comp, H, W)
            if iou > iou_threshold:
                iou_pairs.append((iou, i, j))

    # 贪心匹配（按 IoU 降序）
    iou_pairs.sort(key=lambda x: x[0], reverse=True)
    matched_pred = set()
    matched_gt = set()
    tp = 0

    for iou, pred_idx, gt_idx in iou_pairs:
        if pred_idx not in matched_pred and gt_idx not in matched_gt:
            matched_pred.add(pred_idx)
            matched_gt.add(gt_idx)
            tp += 1

    fn = num_gt - tp
    fp = num_pred - tp

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "num_gt": num_gt,
        "num_pred": num_pred,
    }


def compute_pd_fa_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    iou_threshold: float = 0.3,
    fa_unit: str = "per_frame",
) -> dict:
    """计算 batch 级别的 Pd 和 Fa。

    Args:
        pred: 预测概率图 (B,1,H,W) ∈ [0,1]
        target: 真值二值mask (B,1,H,W) ∈ {0,1}
        threshold: 二值化阈值
        iou_threshold: 连通域匹配 IoU 阈值
        fa_unit: Fa 口径，"per_frame" 或 "per_million_pixels"

    Returns:
        dict: {"pd": 检测率, "fa": 虚警率, "tp": ..., "fn": ..., "fp": ...}
    """
    pred_bin = (pred > threshold).cpu().numpy()
    target_bin = (target > 0.5).cpu().numpy()

    B = pred_bin.shape[0]
    total_tp = 0
    total_fn = 0
    total_fp = 0
    total_gt = 0
    total_pixels = 0

    for i in range(B):
        result = compute_pd_fa_single(
            pred_bin[i, 0], target_bin[i, 0], iou_threshold
        )
        total_tp += result["tp"]
        total_fn += result["fn"]
        total_fp += result["fp"]
        total_gt += result["num_gt"]
        total_pixels += pred_bin[i, 0].size

    # Pd = TP / (TP + FN) = 正确检测目标数 / 真值目标总数
    pd = total_tp / max(total_gt, 1)

    # Precision = TP / (TP + FP)
    precision = total_tp / max(total_tp + total_fp, 1)

    # F1 = 2 * (P * R) / (P + R)
    f1 = 2 * precision * pd / max(precision + pd, 1e-8)

    # Fa
    if fa_unit == "per_frame":
        fa = total_fp / max(B, 1)  # 每帧虚警数
    elif fa_unit == "per_million_pixels":
        fa = total_fp / max(total_pixels, 1) * 1e6  # 每百万像素虚警数
    else:
        raise ValueError(f"Unknown fa_unit: {fa_unit}")

    return {
        "pd": pd,
        "fa": fa,
        "f1": f1,
        "precision": precision,
        "tp": total_tp,
        "fn": total_fn,
        "fp": total_fp,
        "num_gt": total_gt,
    }
