"""FP32 probability-input adapter for the official CVPR2024 MSHNet SLS.

Reference: ying-fu/MSHNet, commit 46cdfd46802629da51f70124662af7335be74b56,
model/loss.py. L = mean(1 - alpha * soft_IoU + location).
alpha uses the population variance ((P-G)/2)^2; it is NOT detached.
Location follows the author's *image-mean first moments*, not mass-normalized
centroids. All components in an image share these moments (no object matching).
This intentionally follows the released code where it differs from the prose.

For empty GT only, the undefined official objective is replaced by mean(P),
with location=0: finite, zero at P=0, and a useful false-positive gradient.
The original segmentation/auxiliary losses remain active in CombinedLoss.
SLS is active immediately in a C200 joint fine-tune; no extra loss warmup.
"""
import math
import torch
from torch import nn


class ScaleLocationSensitiveLoss(nn.Module):
    """Official post-warmup SLS for (B,1,H,W) probabilities; FP32 reductions."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        if eps <= 0:
            raise ValueError('eps must be positive')
        self.eps = eps

    def components(self, pred, targets):
        if pred.shape != targets.shape or pred.ndim != 4 or pred.shape[1] != 1:
            raise ValueError('pred/targets must have identical (B,1,H,W) shapes')
        if not all(pred.shape):
            raise ValueError('Empty tensor dimensions are unsupported')
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p, g = pred.float(), targets.float()
            dims = (1, 2, 3)
            ps, gs = p.sum(dims), g.sum(dims)
            intersection = (p*g).sum(dims)
            variance = ((ps-gs)/2).square()
            alpha = (torch.minimum(ps, gs)+variance) / (torch.maximum(ps, gs)+variance).clamp_min(self.eps)
            iou = intersection / (ps+gs-intersection).clamp_min(self.eps)
            scale = 1-alpha*iou
            h, w = p.shape[-2:]
            x = torch.arange(w, device=p.device, dtype=torch.float32).view(1,1,1,w)/w
            y = torch.arange(h, device=p.device, dtype=torch.float32).view(1,1,h,1)/h
            px, py, gx, gy = (p*x).mean(dims), (p*y).mean(dims), (g*x).mean(dims), (g*y).mean(dims)
            angle = (4/math.pi**2)*(torch.atan(py/(px+self.eps))-torch.atan(gy/(gx+self.eps))).square()
            pl, gl = (px.square()+py.square()+self.eps).sqrt(), (gx.square()+gy.square()+self.eps).sqrt()
            location = 1-torch.minimum(pl,gl)/(torch.maximum(pl,gl)+self.eps)+angle
            has_gt = gs > 0
            scale = torch.where(has_gt, scale, p.mean(dims))
            location = torch.where(has_gt, location, torch.zeros_like(location))
            return dict(scale=scale, location=location, alpha=alpha, iou=iou)

    def forward(self, pred, targets):
        parts = self.components(pred, targets)
        return (parts['scale']+parts['location']).mean()
