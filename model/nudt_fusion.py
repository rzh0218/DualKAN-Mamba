"""NUDT-SIRST inference with a boundary refiner and eight-view dense fusion."""
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from .independent_refine import IndependentRefinementHead


CONNECTIVITY = np.ones((3, 3), dtype=bool)


class RimRefiner(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.features = None
        last_conv = base.target_branch.out_conv
        last_conv.register_forward_pre_hook(self.capture_features)
        self.head = nn.Sequential(nn.Linear(last_conv.in_channels + 1, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def capture_features(self, module, inputs):
        self.features = inputs[0]

    def forward(self, image):
        with torch.no_grad():
            p = self.base(image)["pred"][:, 0]
            features = self.features
            self.features = None
            assert features.shape[-2:] == p.shape[-2:] and p.isfinite().all()
            hard = (p > 0.5).float().unsqueeze(1)
            padded = F.pad(hard, (2, 2, 2, 2))
            band = (F.max_pool2d(padded, 5, 1) != -F.max_pool2d(-padded, 5, 1))[:, 0]
            sites = band.nonzero(as_tuple=True)
            coarse = torch.logit(p[sites], eps=1e-6)
            detail = features.permute(0, 2, 3, 1)[sites]
        delta = self.head(torch.cat((detail, coarse[:, None]), dim=1))[:, 0]
        return p, sites, coarse + delta


class DenseFusion(nn.Module):
    def __init__(self, rim_model):
        super().__init__()
        self.rim = rim_model.eval().requires_grad_(False)
        encoder = self.rim.base.encoder
        self.features = []
        for stage in encoder.stages[:3]:
            stage.register_forward_hook(self.capture_features)
        self.dense = IndependentRefinementHead(encoder.stage_channels[:3])
        self.fusion = nn.Conv2d(3, 1, 1)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def capture_features(self, module, inputs, output):
        self.features.append(output)

    def forward(self, image):
        with torch.no_grad():
            coarse, sites, logits = self.rim(image)
            prior = coarse.clone()
            prior[sites] = logits.sigmoid()
            prior = prior[:, None]
            features = self.features
            self.features = []
        candidate, dense_logits = self.dense(features, image, prior)
        gate = self.fusion(torch.cat((prior, candidate, image), dim=1)).tanh()
        fused = (prior + gate * (candidate - prior)).clamp(0, 1)
        return fused, prior, candidate, dense_logits


def transform(x, k, mirrored):
    y = torch.rot90(x, k, (-2, -1))
    return (y.flip((-1,)) if mirrored else y).contiguous()


def undo(y, k, mirrored):
    return torch.rot90(y.flip((-1,)) if mirrored else y, -k, (-2, -1))


def binary_prediction(raw, native):
    masks = raw.copy()
    if native:
        blocks = masks.reshape(len(masks), 1, 256, 2, 256, 2)
        counts = blocks.sum(axis=(3, 5), keepdims=True)
        masks = np.where(counts == 2, blocks, counts > 2).reshape(raw.shape)
    for mask in masks[:, 0]:
        labels, count = ndimage.label(mask, structure=CONNECTIVITY)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        mask[:] = (labels != 0) & (sizes[labels] >= 3)
    return masks


@torch.inference_mode()
def predict_mask(model, image):
    """Fuse the four rotations and their mirrors on the original 512 × 512 grid."""
    views = [undo(model(transform(image, k, flip))[0], k, flip)
             for k in range(4) for flip in (False, True)]
    probabilities = torch.stack(views)
    if not torch.isfinite(probabilities).all():
        raise ValueError("Non-finite NUDT prediction")
    votes = (probabilities > 0.3).sum(0)
    consensus = (probabilities.mean(0) > 0.3) & (votes >= 5)
    return torch.from_numpy(binary_prediction(consensus.cpu().numpy(), native=True)).float()
