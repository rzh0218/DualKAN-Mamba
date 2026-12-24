"""墨西哥帽母小波（复用自 IRKAN）。

ψ(x) = 2 / (√3 · σ · π^¼) · (1 − x²/σ²) · e^(−x²/(2σ²))

在 Wav-KAN 中 σ 由可学习尺度 s 承担（输入已归一化 (x−t)/s），
所以这里 σ=1，只保留归一化常数和波形。
"""
import math

import torch

# 归一化常数 2 / (√3 · π^¼)
MEXICAN_HAT_NORM = 2.0 / (math.sqrt(3.0) * math.pi ** 0.25)


def mexican_hat(z: torch.Tensor) -> torch.Tensor:
    """墨西哥帽小波，z 为任意 shape 的 tensor。

    ψ(z) = norm · (1 − z²) · exp(−z² / 2)
    """
    z2 = z * z
    return MEXICAN_HAT_NORM * (1.0 - z2) * torch.exp(-z2 / 2.0)


def gaussian_rbf(z: torch.Tensor) -> torch.Tensor:
    """高斯径向基函数（用于 Gaussian-KAN）。

    g(z) = exp(−z² / 2)

    与 mexican_hat 对应：输入已归一化 (x−t)/s，σ 由可学习尺度 s 承担。
    """
    z2 = z * z
    return torch.exp(-z2 / 2.0)
