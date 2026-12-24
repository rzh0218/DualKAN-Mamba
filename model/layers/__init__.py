"""KAN 层与块 + Mamba-3 SISO 背景模块层（M7）。"""

from .wavelet import mexican_hat, gaussian_rbf, MEXICAN_HAT_NORM
from .kan_linear import WaveletKANLinear, GaussianKANLinear, _BaseKANLinear
from .kan_block import KANBlock, GaussianKANBlock, ResKANBlock, MLPBlock, DWConv, _BaseKANBlock
from .mamba3_siso_ref import Mamba3SISOReference, heavy_tail_activation
from .mamba_scan import FourDirectionalMamba3Scan, flatten_direction, unflatten_direction, _DIRECTIONS
from .saliency_mask import SaliencyMask
from .sigma_map import SpatialSigmaMap
from .gaussian_smooth import GaussianSmooth2d
from .conv_kan import KANActivation2d, ConvKANBlock

__all__ = [
    "mexican_hat", "gaussian_rbf", "MEXICAN_HAT_NORM",
    "WaveletKANLinear", "GaussianKANLinear", "_BaseKANLinear",
    "KANBlock", "GaussianKANBlock", "ResKANBlock", "MLPBlock", "DWConv", "_BaseKANBlock",
    "Mamba3SISOReference", "heavy_tail_activation",
    "FourDirectionalMamba3Scan", "flatten_direction", "unflatten_direction", "_DIRECTIONS",
    "SaliencyMask", "SpatialSigmaMap", "GaussianSmooth2d",
    "KANActivation2d", "ConvKANBlock",
]
