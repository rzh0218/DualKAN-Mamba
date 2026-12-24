"""Identity-initialized, signed probability refinement at input resolution."""
import torch
from torch import nn


class ResidualRefinementHead(nn.Module):
    """Learn a bounded log-odds residual from shallow features, image and P.

    The odds update is evaluated as a correction to P, so a zero residual
    preserves even exactly-zero/one probabilities without a logit clamp.
    """

    def __init__(self, feature_channels, image_channels=1, hidden_channels=16,
                 max_logit_residual=2.0):
        super().__init__()
        if hidden_channels < 1 or not 0 < max_logit_residual <= 8:
            raise ValueError("Invalid residual head width or log-odds bound")
        self.max_logit_residual = float(max_logit_residual)
        self.features = nn.Sequential(
            nn.Conv2d(feature_channels + image_channels + 1, hidden_channels, 1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1,
                      groups=hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1,
                      groups=hidden_channels),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, shallow, image, probability):
        z = torch.cat((shallow, image.to(shallow.dtype),
                       probability.detach().to(shallow.dtype)), dim=1)
        raw = self.out(self.features(z))
        # Keep the odds arithmetic in FP32 under mixed-precision training.
        with torch.autocast(device_type=probability.device.type, enabled=False):
            bound = self.max_logit_residual
            delta = bound * torch.tanh(raw.float() / bound)
            p = probability.float()
            em1 = torch.expm1(delta)
            corrected = p + p * (1 - p) * em1 / (1 + p * em1)
        return corrected.clamp(0, 1), delta
