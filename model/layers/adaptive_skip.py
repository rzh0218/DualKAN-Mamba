"""Identity-initialized, decoder-conditioned modulation of U-Net skip features."""
import torch
from torch import nn


class AdaptiveSkipFusion(nn.Module):
    """Bounded channel/spatial modulation without extra normalization layers.

    output = skip * (1 + strength * tanh(gate([skip, decoder])))
    A zero output projection makes the initial operation exactly the identity.
    """
    def __init__(self, skip_channels, decoder_channels, hidden_channels=16, strength=.5):
        super().__init__()
        if hidden_channels < 1 or not 0. < strength < 1.:
            raise ValueError('Require hidden_channels >= 1 and 0 < strength < 1')
        self.strength = float(strength)
        self.in_proj = nn.Conv2d(skip_channels+decoder_channels, hidden_channels, 1)
        self.depthwise = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1,
                                   groups=hidden_channels)
        self.activation = nn.SiLU()
        self.out_proj = nn.Conv2d(hidden_channels, skip_channels, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, skip, decoder):
        if skip.shape[0] != decoder.shape[0] or skip.shape[-2:] != decoder.shape[-2:]:
            raise ValueError('Skip and decoder must have matching batch and spatial sizes')
        context = torch.cat([skip, decoder], dim=1)
        hidden = self.activation(self.in_proj(context))
        hidden = self.activation(self.depthwise(hidden))
        modulation = 1.+self.strength*torch.tanh(self.out_proj(hidden))
        return skip*modulation
