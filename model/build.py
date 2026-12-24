"""模型构建入口。

M0: DummyModel 占位
M1: KAN 层/块、共享编码器
M2: 完整 DualKANDetector（双KAN无Mamba）
M8: DualKANMambaDetector（双KAN+Mamba）
"""
import torch
import torch.nn as nn

from .encoder import SharedEncoder, ConvBlock
from .layers import (
    WaveletKANLinear, GaussianKANLinear,
    KANBlock, GaussianKANBlock, DWConv,
)


class DummyModel(nn.Module):
    """占位模型（M0）：输入图像，输出与输入同形状的概率图。

    仅用于 M0 骨架阶段验证 pipeline 连通性，M2 替换为 DualKANDetector。
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict:
        B, C, H, W = x.shape
        pred = torch.sigmoid(self.conv(x))
        return {
            "pred": pred,
            "T": torch.zeros_like(x),
            "B": torch.zeros_like(x),
            "D": torch.zeros_like(x),
        }


def build_model(cfg: dict) -> nn.Module:
    """根据配置构建模型。

    Args:
        cfg: 配置 dict（需包含 model 字段）

    Returns:
        nn.Module 模型实例
    """
    model_cfg = cfg["model"]
    model_type = model_cfg.get("type", "dual_kan_no_mamba")

    if model_type in ["dual_kan_no_mamba", "dual_kan_mamba"]:
        # M1/M2 阶段：M2 之前仍用 DummyModel，M2 替换为真实模型
        # 这里检测是否已实现 DualKANDetector
        try:
            from .dual_kan import DualKANDetector
            print(f"[INFO] Building DualKANDetector (type={model_type})")
            return DualKANDetector(cfg)
        except ImportError:
            print(f"[INFO] M1 stage: DummyModel placeholder (type={model_type}). "
                  f"Will be replaced in M2 milestone.")
            return DummyModel(
                in_channels=model_cfg.get("in_channels", 1),
                num_classes=model_cfg.get("num_classes", 1),
            )
    elif model_type == "single_kan":
        # 消融 A7：单分支共享（一个 KANBlock 同时输出 T 和 B）
        from .dual_kan import SingleBranchDetector
        print(f"[INFO] Building SingleBranchDetector (type={model_type})")
        return SingleBranchDetector(cfg)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def build_encoder(cfg: dict) -> SharedEncoder:
    """构建共享编码器。

    Args:
        cfg: 配置 dict（需包含 model.encoder 字段）

    Returns:
        SharedEncoder 实例
    """
    enc_cfg = cfg["model"]["encoder"]
    return SharedEncoder(
        in_channels=cfg["model"].get("in_channels", 1),
        base_channels=enc_cfg.get("hidden_dim", 32),
        num_stages=enc_cfg.get("num_stages", 2),
        block_type=enc_cfg.get("block_type", "conv"),
        downsample=enc_cfg.get("downsample", "maxpool"),
        max_channels=enc_cfg.get("max_channels"),
    )
