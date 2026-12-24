"""Space-to-depth followed by a stride-one convolution.

Only the rearrangement is lossless. Projecting 4C channels back to C is learned
compression, so this block does not promise lossless downsampling end to end.
"""
import torch
import torch.nn as nn


class SPDConv(nn.Module):
    """Halve even spatial dimensions while keeping the stage's channel count.

    (B, C, H, W) -> (B, 4C, H/2, W/2) -> (B, C, H/2, W/2).
    Each encoder stage needs its own instance because channel counts differ.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.rearrange = nn.PixelUnshuffle(2)
        self.project = nn.Sequential(
            nn.Conv2d(4 * channels, channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("SPDConv requires even H and W; use input dimensions "
                             "divisible by 2**num_stages (320 and 512 support five stages)")
        return self.project(self.rearrange(x))
