"""SIRST metrics with reusable CPU ground-truth connected components.

This module deliberately leaves the reference evaluator untouched.  Pixel
reductions follow ``src.metrics.build.MetricsCalculator`` operation for operation
so changing the component matcher cannot change floating-point accumulation.
Only the no-component-filter evaluation protocol is supported.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import ndimage
import torch


_CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)


@dataclass(frozen=True)
class TargetComponents:
    binary: np.ndarray
    labels: np.ndarray
    areas: np.ndarray
    num_components: int


@dataclass(frozen=True)
class TargetCache:
    """Ordered, read-only CPU GT masks/labels, shared by heads and epochs."""

    images: Tuple[TargetComponents, ...]
    shape: Tuple[int, ...]

    def __len__(self):
        return len(self.images)


def _check_tensor(value, name, allow_cuda=False):
    if not isinstance(value, torch.Tensor):
        raise TypeError("%s must be a torch.Tensor" % name)
    if value.device.type != "cpu" and not (allow_cuda and value.is_cuda):
        raise ValueError("%s must already be on CPU" % name)
    if value.ndim != 4 or value.shape[1] != 1:
        raise ValueError("%s must have shape (N, 1, H, W)" % name)
    if value.shape[2] == 0 or value.shape[3] == 0:
        raise ValueError("%s must have nonempty spatial dimensions" % name)


def _target_components(binary):
    binary = np.array(binary, dtype=np.bool_, copy=True, order="C")
    labels, count = ndimage.label(binary, structure=_CONNECTIVITY)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    for array in (binary, labels, areas):
        array.setflags(write=False)
    return TargetComponents(binary, labels, areas, int(count))


@torch.no_grad()
def build_target_cache(target):
    """Precompute GT labels without consuming any RNG or invoking CUDA.

    The cache owns its masks, so later modification of ``target`` cannot silently
    mutate cached labels.  Every calculator still verifies the supplied targets.
    """
    _check_tensor(target, "target")
    binary = (target > 0.5).numpy()
    return TargetCache(tuple(_target_components(image[0]) for image in binary),
                       tuple(target.shape))


def _component_centers(labels, areas):
    y, x = np.nonzero(labels)
    indices = labels[y, x]
    return np.column_stack([np.bincount(indices, weights=axis, minlength=len(areas))[1:]
                            / areas[1:] for axis in (y, x)])


def centroid_false_areas(labels, gt):
    """Paper Eq. 22 and the SP-KAN area-value variant, in pixels."""
    areas = np.bincount(labels.ravel())
    pred = _component_centers(labels, areas)
    remaining = np.ones(len(pred), dtype=bool)
    for center in _component_centers(gt.labels, gt.areas):
        candidates = np.flatnonzero(remaining & (np.sum((pred - center) ** 2, axis=1) < 9))
        if candidates.size:
            remaining[candidates[0]] = False
    sizes = areas[1:]
    # Equal-area components can be distinct objects. Keep both counts for audit.
    return (int(sizes[remaining].sum()),
            int(sizes[~np.isin(sizes, sizes[~remaining])].sum()))


def compute_pd_fa_cached(pred_mask, gt_components, iou_threshold=0.3, *, paper_fa=False):
    """Reference-compatible greedy object matching using sparse label overlaps.

    Pair creation order is prediction label first, then GT label.  Python's
    stable sort therefore resolves equal IoUs exactly as the reference's nested
    component loops.  The comparison is deliberately strict ``>``.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("Fast matching requires an IoU threshold in [0, 1]")
    pred_mask = np.asarray(pred_mask)
    if pred_mask.shape != gt_components.binary.shape:
        raise ValueError("Prediction and cached GT spatial shapes differ")
    labels, num_pred = ndimage.label(pred_mask, structure=_CONNECTIVITY)
    num_pred = int(num_pred)
    num_gt = gt_components.num_components
    pairs = []
    if num_pred and num_gt:
        pred_areas = np.bincount(labels.ravel(), minlength=num_pred + 1)
        overlap = (labels != 0) & (gt_components.labels != 0)
        # Sparse counts avoid allocating num_pred * num_gt for fragmented masks.
        # np.unique sorts these codes in the reference nested-loop order.
        stride = num_gt + 1
        encoded = (labels[overlap].astype(np.int64) * stride
                   + gt_components.labels[overlap])
        codes, intersections = np.unique(encoded, return_counts=True)
        for code, intersection in zip(codes.tolist(), intersections.tolist()):
            pred_label, gt_label = divmod(code, stride)
            union = (int(pred_areas[pred_label])
                     + int(gt_components.areas[gt_label]) - intersection)
            iou = intersection / union
            if iou > iou_threshold:
                pairs.append((iou, pred_label, gt_label))
        pairs.sort(key=lambda pair: pair[0], reverse=True)

    matched_pred, matched_gt = set(), set()
    tp = 0
    for _, pred_label, gt_label in pairs:
        if pred_label not in matched_pred and gt_label not in matched_gt:
            matched_pred.add(pred_label)
            matched_gt.add(gt_label)
            tp += 1
    result = dict(tp=tp, fn=num_gt - tp, fp=num_pred - tp,
                  num_gt=num_gt, num_pred=num_pred)
    if paper_fa:
        result["unmatched_area"], result["spkan_area"] = centroid_false_areas(labels, gt_components)
    return result


class FastMetricsCalculator:
    """Drop-in CPU accumulator returning reusable per-image rows from update.

    Each instance consumes a target cache in fixed image order, beginning at
    zero.  Construct a fresh calculator per head/evaluation or call ``reset``;
    the reusable ``target_cache`` itself is never modified.
    """

    def __init__(self, cfg, target_cache=None):
        self.cfg = cfg
        eval_cfg = cfg.get("eval", {})
        self.threshold = eval_cfg.get("threshold", 0.5)
        self.iou_threshold = eval_cfg.get("iou_threshold_for_pd", 0.3)
        self.fa_unit = eval_cfg.get("fa_unit", "per_frame")
        self.paper_fa = eval_cfg.get("paper_fa", False)
        filt = eval_cfg.get("filter", {}) or {}
        self.area_min = int(filt.get("area_min", 1))
        self.area_max = filt.get("area_max")
        self.max_aspect = filt.get("max_aspect")
        if self.area_min > 1 or self.area_max is not None or self.max_aspect is not None:
            raise ValueError("Fast metrics only supports the unfiltered component protocol")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("Fast matching requires an IoU threshold in [0, 1]")
        if target_cache is not None and not isinstance(target_cache, TargetCache):
            raise TypeError("target_cache must come from build_target_cache")
        self.target_cache = target_cache
        self.reset()

    def reset(self):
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
        self.offset = 0
        self.unmatched_area = self.spkan_area = 0

    @torch.no_grad()
    def update(self, pred, target):
        _check_tensor(pred, "pred", allow_cuda=True)
        _check_tensor(target, "target")
        if pred.shape != target.shape:
            raise ValueError("pred and target must have the same shape")
        if pred.shape[0] == 0:
            raise ValueError("Empty batches are not supported by reference metrics")
        pred_mask = pred > self.threshold
        target_bin = (target > 0.5).float()
        if pred.is_cuda:
            gt = target_bin.to(pred.device).bool()
            dims = (1, 2, 3)
            intersections = (pred_mask & gt).sum(dims)
            unions = (pred_mask | gt).sum(dims)
            false_positives = (pred_mask & ~gt).sum(dims)
            counts = torch.stack((intersections, unions, false_positives), dim=1).cpu().tolist()
        pred_np, target_np = pred_mask.cpu().numpy(), target_bin.numpy()
        pred_bin = pred_mask.float() if not pred.is_cuda else None
        batch_size = pred.shape[0]

        if self.target_cache is None:
            components = tuple(_target_components(image[0]) for image in target_np)
        else:
            end = self.offset + batch_size
            if end > len(self.target_cache):
                raise ValueError("Evaluation consumed more images than the target cache")
            if tuple(target.shape[1:]) != self.target_cache.shape[1:]:
                raise ValueError("Target cache spatial shape differs from the current batch")
            components = self.target_cache.images[self.offset:end]
            for index, component in enumerate(components):
                if not np.array_equal(target_np[index, 0], component.binary):
                    raise ValueError("Target cache order or mask differs at image %d"
                                     % (self.offset + index))

        self.num_images += batch_size
        self.total_pixels += target.numel()
        # Keep the reference float32 reductions AND their original batch grouping.
        if pred.is_cuda:
            intersection, union, fp_pixels = map(sum, zip(*counts))
        else:
            intersection = (pred_bin * target_bin).sum().item()
            union = (pred_bin.sum() + target_bin.sum() - intersection).item()
            fp_pixels = (pred_bin * (1 - target_bin)).sum().item()
        self.total_iou_intersection += intersection
        self.total_iou_union += union
        self.total_fp_pixels += fp_pixels

        rows = []
        for index, component in enumerate(components):
            if pred.is_cuda:
                inter, uni, _ = counts[index]
            else:
                p, t = pred_bin[index], target_bin[index]
                inter = (p * t).sum().item()
                uni = (p.sum() + t.sum() - inter).item()
            image_iou = 1.0 if uni == 0 else inter / uni
            self.per_image_ious.append(image_iou)
            result = compute_pd_fa_cached(pred_np[index, 0], component,
                                          self.iou_threshold, paper_fa=self.paper_fa)
            if self.paper_fa:
                self.unmatched_area += result["unmatched_area"]
                self.spkan_area += result["spkan_area"]
            self.total_tp += result["tp"]
            self.total_fn += result["fn"]
            self.total_fp += result["fp"]
            self.total_gt += result["num_gt"]
            # Integer pixel rows match the reference evaluator's NumPy counts.
            pred_bool = pred_np[index, 0] != 0
            gt_bool = component.binary
            if pred.is_cuda:
                tp_pixels, union_pixels, fp_pixels = counts[index]
                fn_pixels = union_pixels - tp_pixels - fp_pixels
            else:
                tp_pixels = int(np.count_nonzero(pred_bool & gt_bool))
                fp_pixels = int(np.count_nonzero(pred_bool & ~gt_bool))
                fn_pixels = int(np.count_nonzero(~pred_bool & gt_bool))
            denominator = tp_pixels + fp_pixels + fn_pixels
            row_iou = tp_pixels / denominator if denominator else 1.0
            rows.append(dict(tp_pixels=tp_pixels, fp_pixels=fp_pixels,
                             fn_pixels=fn_pixels, iou=row_iou, **result))
        self.offset += batch_size
        return rows

    def compute(self):
        iou = (1.0 if self.total_iou_union == 0 else
               self.total_iou_intersection / self.total_iou_union)
        niou = sum(self.per_image_ious) / max(len(self.per_image_ious), 1)
        pd = self.total_tp / max(self.total_gt, 1)
        if self.fa_unit == "per_frame":
            fa = self.total_fp / max(self.num_images, 1)
        elif self.fa_unit == "per_million_pixels":
            fa = self.total_fp / max(self.total_pixels, 1) * 1e6
        else:
            fa = -1.0
        fa_pixel = self.total_fp_pixels / max(self.total_pixels, 1) * 1e6
        precision = self.total_tp / max(self.total_tp + self.total_fp, 1)
        f1 = 2 * precision * pd / max(precision + pd, 1e-8)
        return {
            **({"fa_centroid": self.unmatched_area * 1e6 / max(self.total_pixels, 1),
                "fa_spkan": self.spkan_area * 1e6 / max(self.total_pixels, 1)}
               if self.paper_fa else {}),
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
