"""Independent logits from multiscale spatial features; coarse P is only an input."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class IndependentRefinementHead(nn.Module):
    def __init__(self, feature_channels, image_channels=1, hidden_channels=32,
                 projection_channels=8, initial_probability=.01):
        super().__init__()
        if hidden_channels < 4 or hidden_channels % 4 or projection_channels < 1:
            raise ValueError('Expected positive projection width and hidden width divisible by 4')
        if not 0 < initial_probability < 1:
            raise ValueError('initial_probability must lie in (0,1)')
        self.projections = nn.ModuleList(nn.Conv2d(c, projection_channels, 1)
                                         for c in feature_channels)
        channels = len(feature_channels)*projection_channels + image_channels + 2
        self.features = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(4, hidden_channels), nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, groups=hidden_channels),
            nn.GroupNorm(4, hidden_channels), nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 1), nn.SiLU())
        self.out = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, math.log(initial_probability/(1-initial_probability)))

    def forward(self, features, image, coarse):
        if len(features) != len(self.projections):
            raise ValueError('Feature pyramid depth mismatch')
        size = image.shape[-2:]
        projected = [F.interpolate(layer(value), size=size, mode='bilinear', align_corners=False)
                     for layer, value in zip(self.projections, features)]
        p = coarse.detach().float()
        prior_logit = torch.logit(p.clamp(1e-6, 1-1e-6)).clamp(-12, 12)/12
        dtype = projected[0].dtype
        z = torch.cat(projected + [image.to(dtype), p.to(dtype), prior_logit.to(dtype)], dim=1)
        logits = self.out(self.features(z)).float()
        # Do not inherit coarse probability saturation or compute sigmoid in FP16.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            probability = logits.sigmoid()
        return probability, logits
