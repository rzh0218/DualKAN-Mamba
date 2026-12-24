"""Mamba 背景分支完整流水线（mamba_bg，M7 里程碑）。

流水线（SPEC §3.4）：
    F_enc → Gaussian-KAN 局部低通 → 显著性掩蔽 → Mamba-3 SISO 四方向扫描
         → 空间σ图 → 显式高斯空间平滑 → 1×1conv → Softplus → 上采样 → B

与 M2 的 BackgroundBranchNoMamba 接口对齐（输入 F_enc + T，输出 B），
M8 里程碑将作为 `model.bg_type: mamba` 接入 DualKANDetector。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .layers import GaussianKANBlock, KANBlock
from .layers.kan_block import TokenMLPBlock
from .layers.saliency_mask import SaliencyMask
from .layers.mamba_scan import FourDirectionalMamba3Scan, _DIRECTIONS
from .layers.sigma_map import SpatialSigmaMap
from .layers.gaussian_smooth import GaussianSmooth2d

# 分支层级配置键（不传给 FourDirectionalMamba3Scan）
_BRANCH_LEVEL_KEYS = {
    "enabled", "mid_channels", "scan_directions", "checkpoint",
    "saliency_alpha_max", "saliency_warmup_epochs",
    "sigma_min", "sigma_max", "smooth_buckets", "omit_smoothing",
}


class SpatialSelfAttention(nn.Module):
    """Multi-head self-attention over spatial tokens at the encoder bottleneck."""

    def __init__(self, channels: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(channels, num_heads=4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.flatten(2).transpose(1, 2)
        result, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return result.transpose(1, 2).reshape_as(x)


class MambaBackgroundBranch(nn.Module):
    """Gaussian-KAN + Mamba-3 SISO 背景分支。

    Args:
        in_channels: 编码器特征通道数（默认64）
        mid_channels: Gaussian-KAN 输出通道数 = Mamba d_model（默认64）
        depth: Gaussian-KAN Block 级数（默认3）
        s_init: KAN 尺度初始化（默认1.0）
        upsample_scale: 输出上采样倍率（编码器2级下采样→4）
        mamba_cfg: 四方向扫描配置 dict（backend/d_state/expand/headdim/...）
        saliency_cfg: 显著性掩蔽配置 dict（alpha_max/warmup_epochs）
        sigma_cfg: σ 图配置 dict（sigma_min/sigma_max/upsample_factor）
        smooth_cfg: 高斯平滑配置 dict（n_buckets）
    """

    def __init__(
        self,
        in_channels: int = 64,
        mid_channels: int = 64,
        depth: int = 3,
        s_init: float = 1.0,
        upsample_scale: int = 4,
        mamba_cfg: dict = None,
        saliency_cfg: dict = None,
        sigma_cfg: dict = None,
        smooth_cfg: dict = None,
        block_type: str = "gaussian_kan",
        mixer: str = "mamba",
    ):
        super().__init__()
        mamba_cfg = dict(mamba_cfg or {})
        saliency_cfg = dict(saliency_cfg or {})
        sigma_cfg = dict(sigma_cfg or {})
        smooth_cfg = dict(smooth_cfg or {})

        self.mid_channels = mid_channels

        # 梯度检查点（Stage3 全解冻后 OOM 根因修复）：解冻背景分支意味着
        # backward 需要保存 KAN/Mamba 的中间激活，512² 输入下四方向 Mamba-3
        # SSM 状态 + KAN 激活可达数十 GB。用 checkpoint 以少量重算换取激活
        # 内存释放（默认开启；Stage1/2 背景分支冻结时无 backward，零开销）。
        self.use_checkpoint = bool(mamba_cfg.get("checkpoint", True))

        # 消融 A13：是否启用显式高斯空间平滑（False 时跳过 σ 图 + 高斯卷积，
        # Mamba 输出直接接 out_conv）
        self.smooth_enabled = bool(mamba_cfg.get("smooth_enabled", True))

        block = {
            "gaussian_kan": GaussianKANBlock,
            "wav_kan": KANBlock,
            "token_mlp": TokenMLPBlock,
        }[block_type]
        self.kan = block(in_channels, mid_channels, depth=depth, s_init=s_init)

        # 显著性掩蔽（α 由训练器按 epoch warmup；Stage1/2 冻结目标分支时置 0）
        self.saliency = SaliencyMask(**saliency_cfg)

        # Mamba-3 SISO 四方向扫描（d_model = mid_channels）
        # scan_directions 控制方向子集（4=全部，2=上下两方向，1=单方向）
        n_dir = mamba_cfg.pop("scan_directions", 4)
        scan_kwargs = {k: v for k, v in mamba_cfg.items() if k not in _BRANCH_LEVEL_KEYS}
        if mixer == "mamba":
            self.mamba = FourDirectionalMamba3Scan(
                d_model=mid_channels, directions=_DIRECTIONS[:n_dir], **scan_kwargs
            )
        else:
            self.mamba = None
            if mixer == "identity":
                self.mixer = nn.Identity()
            elif mixer == "conv3x3":
                self.mixer = nn.Sequential(
                    nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU()
                )
            elif mixer == "self_attention":
                self.mixer = SpatialSelfAttention(mid_channels)
            else:
                raise ValueError(f"Unknown background mixer: {mixer}")

        # 空间σ图 + 显式高斯空间平滑
        self.sigma_map = SpatialSigmaMap(
            in_channels=mid_channels,
            sigma_min=sigma_cfg.get("sigma_min", 0.5),
            sigma_max=sigma_cfg.get("sigma_max", 4.0),
            upsample_factor=sigma_cfg.get("upsample_factor", 1),
        )
        self.smooth = GaussianSmooth2d(
            channels=mid_channels,
            sigma_min=sigma_cfg.get("sigma_min", 0.5),
            sigma_max=sigma_cfg.get("sigma_max", 4.0),
            n_buckets=smooth_cfg.get("n_buckets", 8),
        )

        # 输出头：1×1 conv → Softplus → 上采样到输入分辨率
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=1)
        if mamba_cfg.get("omit_smoothing", False):
            # Preserve output head initialization and omit inactive parameters.
            self.smooth_enabled = False
            self.sigma_map = self.smooth = None
        self.upsample = nn.Upsample(
            scale_factor=upsample_scale, mode="bilinear", align_corners=False
        )

    def set_saliency_alpha(self, epoch: int) -> None:
        """按 warmup 调度设置显著性掩蔽 α（训练器在每 epoch 调用）。"""
        self.saliency.warmup_alpha(epoch)

    def set_saliency_alpha_value(self, alpha: float) -> None:
        """直接设置 α（如 Stage1/2 强制 0）。"""
        self.saliency.set_alpha(alpha)

    def forward(self, feat: torch.Tensor, T: torch.Tensor) -> dict:
        """前向传播。

        Args:
            feat: 编码器特征 (B, C_enc, H', W')
            T: 目标强度场 (B, 1, H, W)，用于显著性掩蔽（内部 detach）

        Returns:
            dict: {
                "B": 背景强度场 (B, 1, H, W)，非负,
                "F_gk": Gaussian-KAN 特征 (B, C, H', W'),
                "F_masked": 掩蔽后特征 (B, C, H', W'),
                "F_ssm": Mamba 扫描输出 (B, C, H', W'),
                "sigma": 空间核宽图 (B, 1, H', W'),
                "M": 显著性掩膜 (B, 1, H', W'),
            }
        """
        mixer = self.mamba if self.mamba is not None else self.mixer
        if self.use_checkpoint and torch.is_grad_enabled():
            # 梯度检查点：backward 时重算前向，避免保存全量中间激活（OOM 修复）。
            # Stage1/2 背景分支冻结时梯度不流经此处，无重算开销。
            f_gk = checkpoint(self.kan, feat, use_reentrant=False)
            f_masked, M = checkpoint(self.saliency, f_gk, T, use_reentrant=False)
            if self.mamba is not None:
                f_ssm = checkpoint(mixer, f_masked, use_reentrant=True)
            else:
                f_ssm = mixer(f_masked)
        else:
            f_gk = self.kan(feat)                       # (B, C, H', W')
            f_masked, M = self.saliency(f_gk, T)        # 显著性掩蔽
            f_ssm = mixer(f_masked)
        sigma = self.sigma_map(f_ssm) if self.sigma_map is not None else None
        if self.smooth_enabled:
            f_smooth = self.smooth(f_ssm, sigma)    # 显式高斯空间平滑
        else:
            f_smooth = f_ssm                        # 消融 A13：跳过高斯平滑
        b_low = F.softplus(self.out_conv(f_smooth))  # (B, 1, H', W') 非负
        B = self.upsample(b_low)                    # (B, 1, H, W)
        return {
            "B": B,
            "F_gk": f_gk,
            "F_masked": f_masked,
            "F_ssm": f_ssm,
            "sigma": sigma,
            "M": M,
        }

    def get_kan_params(self):
        """Gaussian-KAN 参数（背景分支基础参数）。"""
        return self.kan.parameters()

    def get_mamba_params(self):
        """Mamba-3 SISO 参数（M8 分组学习率/warmup 用）。"""
        if self.mamba is None:
            return
        if isinstance(self.mamba.mamba3, nn.ModuleList):
            for m in self.mamba.mamba3:
                yield from m.parameters()
        else:
            yield from self.mamba.mamba3.parameters()

    def get_sigma_smooth_params(self):
        """σ图与平滑相关可学习参数（σ图 conv 等）。"""
        return self.sigma_map.parameters() if self.sigma_map is not None else iter(())

    def get_out_head_params(self):
        """输出头参数。"""
        return self.out_conv.parameters()

    def get_backend(self) -> str:
        """当前 Mamba 后端（kernel/reference），用于日志与验收。"""
        return self.mamba.backend if self.mamba is not None else "none"


class DilatedConvBackgroundBranch(nn.Module):
    """消融 A1b：Gaussian-KAN + 深度可分离膨胀卷积全局建模（替代 Mamba-3 的诚实对照）。

    与 MambaBackgroundBranch 的结构差异仅一处：将"四方向 Mamba-3 SISO 扫描"
    替换为同等量级参数的 3×3 depthwise dilated conv 链（dilation=1/2/4/8，
    约 0.1M 参数）→ 1×1 pointwise 融合。保留 Gaussian-KAN 局部低通、
    显著性掩蔽、空间 σ 图与显式高斯平滑，确保消融只改变"全局建模器"本身。

    回答审稿人"Mamba 是不是噱头"：全局低通建模是否必须 SSM，还是 CNN 也够。

    接口与 MambaBackgroundBranch 完全对齐（forward(feat, T) → dict），
    经 model.bg_branch.type: "dilated_conv" 接入 DualKANDetector。
    """

    def __init__(
        self,
        in_channels: int = 64,
        mid_channels: int = 64,
        depth: int = 3,
        s_init: float = 1.0,
        upsample_scale: int = 4,
        mamba_cfg: dict = None,
        saliency_cfg: dict = None,
        sigma_cfg: dict = None,
        smooth_cfg: dict = None,
    ):
        super().__init__()
        mamba_cfg = dict(mamba_cfg or {})
        saliency_cfg = dict(saliency_cfg or {})
        sigma_cfg = dict(sigma_cfg or {})
        smooth_cfg = dict(smooth_cfg or {})

        self.mid_channels = mid_channels
        self.smooth_enabled = bool(mamba_cfg.get("smooth_enabled", True))

        # 局部低通 + 显著性掩蔽（与 Mamba 版同构，保证消融公平）
        self.kan = GaussianKANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
        self.saliency = SaliencyMask(**saliency_cfg)

        # 全局建模器：depthwise dilated conv 链（替代 Mamba-3）
        dilations = mamba_cfg.get("dilations", (1, 2, 4, 8))
        self.global_convs = nn.ModuleList()
        for d in dilations:
            self.global_convs.append(
                nn.Sequential(
                    nn.Conv2d(
                        mid_channels, mid_channels, kernel_size=3,
                        padding=d, dilation=d, groups=mid_channels,  # depthwise
                        bias=False,
                    ),
                    nn.GELU(),
                )
            )
        # 1×1 pointwise 融合：聚合多尺度感受野 → 输出通道恢复
        self.fusion = nn.Conv2d(mid_channels * len(dilations), mid_channels, kernel_size=1)

        # 空间σ图 + 显式高斯空间平滑（与 Mamba 版同构）
        self.sigma_map = SpatialSigmaMap(
            in_channels=mid_channels,
            sigma_min=sigma_cfg.get("sigma_min", 0.5),
            sigma_max=sigma_cfg.get("sigma_max", 4.0),
            upsample_factor=sigma_cfg.get("upsample_factor", 1),
        )
        self.smooth = GaussianSmooth2d(
            channels=mid_channels,
            sigma_min=sigma_cfg.get("sigma_min", 0.5),
            sigma_max=sigma_cfg.get("sigma_max", 4.0),
            n_buckets=smooth_cfg.get("n_buckets", 8),
        )

        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.upsample = nn.Upsample(
            scale_factor=upsample_scale, mode="bilinear", align_corners=False
        )

    def set_saliency_alpha(self, epoch: int) -> None:
        self.saliency.warmup_alpha(epoch)

    def set_saliency_alpha_value(self, alpha: float) -> None:
        self.saliency.set_alpha(alpha)

    def forward(self, feat: torch.Tensor, T: torch.Tensor) -> dict:
        """前向传播（接口与 MambaBackgroundBranch 对齐）。

        Args:
            feat: 编码器特征 (B, C_enc, H', W')
            T: 目标强度场 (B, 1, H, W)，用于显著性掩蔽（内部 detach）

        Returns:
            dict: {"B", "F_gk", "F_masked", "F_ssm"(=融合后特征), "sigma", "M"}
        """
        f_gk = self.kan(feat)                           # (B, C, H', W')
        f_masked, M = self.saliency(f_gk, T)            # 显著性掩蔽
        branches = [conv(f_masked) for conv in self.global_convs]
        f_ssm = self.fusion(torch.cat(branches, dim=1))  # (B, C, H', W')
        sigma = self.sigma_map(f_ssm)
        if self.smooth_enabled:
            f_smooth = self.smooth(f_ssm, sigma)
        else:
            f_smooth = f_ssm
        b_low = F.softplus(self.out_conv(f_smooth))     # (B, 1, H', W')
        B = self.upsample(b_low)                         # (B, 1, H, W)
        return {
            "B": B,
            "F_gk": f_gk,
            "F_masked": f_masked,
            "F_ssm": f_ssm,
            "sigma": sigma,
            "M": M,
        }
