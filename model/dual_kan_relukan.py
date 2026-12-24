"""双KAN + Mamba 红外小目标检测：卷积 KAN（ReLU-KAN）接入版探测器。

与 `dual_kan.DualKANDetector` 完全同构（forward 输出 dict 一致，trainer/loss/evaluate
无需改动），仅替换三处构造（对应接入方案 P0 / P1 / P2）：

    P0  encoder.block_type: "relu_kan_conv"     编码器第一级核参数化（ReLUKANConv2d）
    P1  target_branch.block_type: "wav_kan_rk"  KANBlock 内 DWConv → KANDepthwiseConv2d
    P2  target_branch.type: "u_decoder" + kan_conv_stages  U型解码器高分辨率路径 KAN 化

物理模型与数据流不变：I = B + T + n；D = T/(B+ε)；P = D/(D+τ)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import KANBlock, GaussianKANBlock, ResKANBlock, MLPBlock
from .layers.relu_kan_block import ReLUSharedEncoder, KANBlockRK, UTargetDecoderRK
from .mamba_bg import MambaBackgroundBranch, DilatedConvBackgroundBranch
from .dual_kan import BackgroundBranchNoMamba


def _build_target_block_rk(block_type: str, in_channels: int, mid_channels: int,
                           depth: int, s_init: float, n_basis: int) -> nn.Module:
    """目标分支主干 Block（含 P1 的 wav_kan_rk）。"""
    if block_type == "wav_kan":
        return KANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "wav_kan_rk":
        # P1：token KAN + KAN 化深度可分离卷积（空间聚合）
        return KANBlockRK(in_channels, mid_channels, depth=depth,
                          s_init=s_init, n_basis=n_basis)
    if block_type == "gaussian_kan":
        return GaussianKANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "relu_mlp":
        return MLPBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "res_kan":
        return ResKANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    raise ValueError(f"Unknown target block_type: {block_type}")


class TargetBranchRK(nn.Module):
    """目标分支（P1 版）：Wav-KAN(RK) → 非负目标强度场 T。接口与 TargetBranch 一致。"""

    def __init__(self, in_channels: int = 64, mid_channels: int = 64, depth: int = 3,
                 s_init: float = 1.0, upsample_scale: int = 4,
                 block_type: str = "wav_kan", n_basis: int = 8):
        super().__init__()
        self.kan = _build_target_block_rk(block_type, in_channels, mid_channels,
                                          depth=depth, s_init=s_init, n_basis=n_basis)
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.upsample = nn.Upsample(
            scale_factor=upsample_scale, mode="bilinear", align_corners=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.kan(x)
        t_low = F.softplus(self.out_conv(feat))
        return self.upsample(t_low)


class DualKANReluDetector(nn.Module):
    """卷积 KAN 接入版双KAN检测器（复制 DualKANDetector，仅改构造）。

    cfg 新增字段：
        model.encoder.block_type: "relu_kan_conv"（P0，默认 "conv"）
        model.encoder.n_basis: int（P0 基函数数，默认 8）
        model.target_branch.block_type: "wav_kan_rk"（P1，默认 "wav_kan"）
        model.target_branch.n_basis: int（P1 基函数数，默认 8）
        model.target_branch.kan_conv_stages: list（P2，u_decoder 时生效，默认 [2]）
        model.target_branch.n_basis: int（P2 轻量基函数数，默认 5）
    """

    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg["model"]
        enc_cfg = model_cfg["encoder"]
        kan_cfg = model_cfg.get("kan", {})
        head_cfg = model_cfg.get("head", {})

        # 共享编码器（P0：block_type="relu_kan_conv" 时第一级 KAN 化）
        self.encoder = ReLUSharedEncoder(
            in_channels=model_cfg.get("in_channels", 1),
            base_channels=enc_cfg.get("hidden_dim", 32),
            num_stages=enc_cfg.get("num_stages", 2),
            block_type=enc_cfg.get("block_type", "conv"),
            n_basis=enc_cfg.get("n_basis", 8),
        )
        enc_out_channels = self.encoder.out_channels  # 64

        upsample_scale = 2 ** enc_cfg.get("num_stages", 2)

        depth = kan_cfg.get("depth", 3)
        s_init = kan_cfg.get("s_init", 1.0)
        mid_channels = kan_cfg.get("mid_channels", 64)

        # 目标分支（P1 / P2）
        target_cfg = model_cfg.get("target_branch", {})
        target_block_type = target_cfg.get("block_type", "wav_kan")
        rk_n_basis = target_cfg.get("n_basis", 8)
        self.target_use_h4 = target_cfg.get("use_h4", False)
        target_upsample = (2 ** (enc_cfg.get("num_stages", 2) - 1)
                           if self.target_use_h4 else upsample_scale)
        self.use_u_decoder = target_cfg.get("type", "wav_kan") == "u_decoder"
        if self.use_u_decoder:
            # P2：U 型解码器，高分辨率路径（dec1/dec2）可选 KAN 化
            self.target_branch = UTargetDecoderRK(
                in_channels=enc_out_channels,
                f2_channels=self.encoder.out_channels,
                f1_channels=self.encoder.base_channels,
                mid_channels=target_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                kan_conv_stages=target_cfg.get("kan_conv_stages", (2,)),
                n_basis=target_cfg.get("n_basis", 5),
            )
        else:
            # P1：wav_kan_rk = KANBlockRK（token KAN + KANDepthwiseConv2d）
            self.target_branch = TargetBranchRK(
                in_channels=enc_out_channels,
                mid_channels=target_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                upsample_scale=target_upsample,
                block_type=target_block_type,
                n_basis=rk_n_basis,
            )

        # 背景分支（与 DualKANDetector 完全相同：Mamba / dilated_conv / 无Mamba）
        bg_cfg = model_cfg.get("bg_branch", {})
        bg_type = bg_cfg.get("type", "gaussian_kan_no_mamba")
        if bg_type == "mamba":
            mamba_cfg = dict(bg_cfg.get("mamba", {}))
            mamba_cfg.setdefault("enabled", True)
            self.bg_branch = MambaBackgroundBranch(
                in_channels=enc_out_channels,
                mid_channels=bg_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                upsample_scale=upsample_scale,
                mamba_cfg=mamba_cfg,
                saliency_cfg=dict(
                    alpha_max=mamba_cfg.get("saliency_alpha_max", 2.0),
                    warmup_epochs=mamba_cfg.get("saliency_warmup_epochs", 10),
                ),
                sigma_cfg=dict(
                    sigma_min=mamba_cfg.get("sigma_min", 0.5),
                    sigma_max=mamba_cfg.get("sigma_max", 4.0),
                ),
                smooth_cfg=dict(n_buckets=mamba_cfg.get("smooth_buckets", 8)),
            )
        elif bg_type == "dilated_conv":
            mamba_cfg = dict(bg_cfg.get("mamba", {}))
            mamba_cfg.setdefault("enabled", True)
            self.bg_branch = DilatedConvBackgroundBranch(
                in_channels=enc_out_channels,
                mid_channels=bg_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                upsample_scale=upsample_scale,
                mamba_cfg=mamba_cfg,
                saliency_cfg=dict(
                    alpha_max=mamba_cfg.get("saliency_alpha_max", 2.0),
                    warmup_epochs=mamba_cfg.get("saliency_warmup_epochs", 10),
                ),
                sigma_cfg=dict(
                    sigma_min=mamba_cfg.get("sigma_min", 0.5),
                    sigma_max=mamba_cfg.get("sigma_max", 4.0),
                ),
                smooth_cfg=dict(n_buckets=mamba_cfg.get("smooth_buckets", 8)),
            )
        else:
            self.bg_branch = BackgroundBranchNoMamba(
                in_channels=enc_out_channels,
                mid_channels=bg_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                upsample_scale=upsample_scale,
                block_type=bg_cfg.get("block_type", "gaussian_kan"),
            )
        self.bg_type = bg_type

        # 高分辨率细节注入头（与 DualKANDetector 相同）
        detail_cfg = model_cfg.get("detail_head", {})
        self.detail_head = None
        if detail_cfg.get("enabled", False):
            self.detail_head = nn.Sequential(
                nn.Conv2d(self.encoder.base_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
            )
        self.detail_gate = None
        if self.detail_head is not None and detail_cfg.get("gated", False):
            gate_in = self.encoder.base_channels + enc_out_channels
            self.detail_gate = nn.Sequential(
                nn.Conv2d(gate_in, 16, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid(),
            )
            nn.init.constant_(self.detail_gate[-2].bias, 0.0)
        self.detail_mult = bool(detail_cfg.get("mult", False))

        # 差分检测参数
        self.eps = head_cfg.get("eps", 1e-6)
        self.b_floor = head_cfg.get("b_floor", 0.0)
        self.tau = nn.Parameter(torch.tensor(head_cfg.get("tau_init", 1.0)))
        self.diff_mode = head_cfg.get("diff_mode", "ratio")
        self.prob_mode = head_cfg.get("prob_mode", "div_tau")

        # 轻量细化解码头
        refine_cfg = model_cfg.get("refine_head", {})
        self.refine_enabled = refine_cfg.get("enabled", False)
        if self.refine_enabled:
            self.refine_head = RefineHeadRK(
                enc_channels=enc_out_channels,
                stage1_channels=self.encoder.base_channels,
                mid_channels=refine_cfg.get("mid_channels", 64),
                fusion_init=refine_cfg.get("fusion_init", 0.5),
            )

        self.force_T_zero = False

    def set_force_T_zero(self, flag: bool) -> None:
        """训练阶段控制：Stage1 时强制 T≡0（重建任务全部交给 B）。"""
        self.force_T_zero = bool(flag)

    def forward(self, x: torch.Tensor) -> dict:
        """前向传播，输出 dict 与 DualKANDetector 完全一致。

        Returns:
            dict: pred / T / B / D / P_diff / T_coarse / T_detail
                  （bg_type=mamba 时另含 F_ssm / sigma / M）
        """
        feats = self.encoder.forward_features(x)   # [f1(全分辨率), f2(H/2), feat(H/4)]
        f1 = feats[0]
        feat = feats[-1]

        T_coarse = None
        T_detail = None
        if self.use_u_decoder:
            T = self.target_branch(feat, feats[1], f1)
        elif self.target_use_h4:
            T = self.target_branch(feats[-2])
        else:
            T = self.target_branch(feat)
        T_coarse = T.detach().clone()
        if self.detail_head is not None and not self.force_T_zero:
            if self.detail_gate is not None:
                f_deep = feats[-2] if self.target_use_h4 else feat
                f_deep_up = F.interpolate(f_deep, size=f1.shape[-2:],
                                          mode="bilinear", align_corners=False)
                g = self.detail_gate(
                    torch.cat([f1.detach(), f_deep_up.detach()], dim=1)
                )
                T = T + g * torch.clamp(F.softplus(self.detail_head(f1)), max=2.0)
            elif self.detail_mult:
                T = T * (1.0 + torch.clamp(F.softplus(self.detail_head(f1)), max=2.0))
            else:
                T = T + F.softplus(self.detail_head(f1))
        if self.force_T_zero:
            T = torch.zeros_like(T)
        if T_detail is not None or T_coarse is not None:
            T_detail = (T - T_coarse) if self.detail_head is not None and not self.force_T_zero else None

        if self.bg_type in ("mamba", "dilated_conv"):
            bg_out = self.bg_branch(feat, T)
            B = bg_out["B"]
        else:
            B = self.bg_branch(feat)

        tau = self.tau.clamp(min=1e-6)
        if self.diff_mode == "ratio":
            D = T.float() / (B.float() + self.eps + self.b_floor)
            D = torch.clamp(D, max=1e4)
            T = torch.nan_to_num(T)
            B = torch.nan_to_num(B)
        elif self.diff_mode == "subtract":
            D = (T.float() - B.float())
        elif self.diff_mode == "iminusb":
            D = (x.float() - B.float())
        else:
            raise ValueError(f"Unknown diff_mode: {self.diff_mode}")

        if self.prob_mode == "div_tau":
            P_diff = D / (D + tau)
            P_diff = torch.clamp(P_diff, 0.0, 1.0)
            P_diff = torch.nan_to_num(P_diff, nan=0.5, posinf=1.0, neginf=0.0)
        elif self.prob_mode == "sigmoid":
            P_diff = torch.sigmoid(D)
        else:
            raise ValueError(f"Unknown prob_mode: {self.prob_mode}")

        if self.refine_enabled:
            g = self.refine_head(f1, feat, T, P_diff.detach())
            P = torch.clamp(P_diff * (0.5 + 0.5 * g), 0.0, 1.0)
            outputs = {
                "pred": P, "T": T, "B": B, "D": D,
                "P_diff": P_diff, "P_refine": g,
                "T_coarse": T_coarse, "T_detail": T_detail,
            }
        else:
            P = P_diff
            outputs = {
                "pred": P, "T": T, "B": B, "D": D,
                "T_coarse": T_coarse, "T_detail": T_detail,
            }
        if self.bg_type in ("mamba", "dilated_conv"):
            outputs["F_ssm"] = bg_out["F_ssm"]
            outputs["sigma"] = bg_out["sigma"]
            outputs["M"] = bg_out["M"]
        return outputs

    def set_saliency_alpha(self, epoch: int) -> None:
        """按 warmup 调度设置显著性掩蔽 α（Mamba 背景分支；无 Mamba 时为空操作）。"""
        if hasattr(self.bg_branch, "set_saliency_alpha"):
            self.bg_branch.set_saliency_alpha(epoch)

    def set_saliency_alpha_value(self, alpha: float) -> None:
        """直接设置显著性掩蔽 α（Stage1/2 目标分支冻结时置 0）。"""
        if hasattr(self.bg_branch, "set_saliency_alpha_value"):
            self.bg_branch.set_saliency_alpha_value(alpha)

    def get_target_branch_params(self):
        return self.target_branch.parameters()

    def get_bg_branch_params(self):
        return self.bg_branch.parameters()

    def get_encoder_params(self):
        return self.encoder.parameters()


class RefineHeadRK(nn.Module):
    """轻量细化解码头（复制 dual_kan.RefineHead，接口/行为一致）。

    仅因原 RefineHead 未从 dual_kan 导出而在此复制；forward 与 P 融合逻辑同原版。
    """

    def __init__(self, enc_channels: int = 96, stage1_channels: int = 48,
                 mid_channels: int = 64, fusion_init: float = 0.5):
        super().__init__()
        self.mid_channels = mid_channels
        in_ch = enc_channels + stage1_channels + 2   # F2 + F1 + (T, P_diff)
        self.conv1 = nn.Conv2d(in_ch, mid_channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channels, 1, kernel_size=3, padding=1)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor,
                T: torch.Tensor, P_diff: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            f1_half = F.avg_pool2d(f1, kernel_size=2)
            f2_up = F.interpolate(f2, size=f1_half.shape[-2:],
                                  mode="bilinear", align_corners=False)
            tp = torch.cat([T, P_diff], dim=1)
            tp_half = F.avg_pool2d(tp, kernel_size=2)
            feat = torch.cat([f1_half, f2_up, tp_half], dim=1)
            h = self.act(self.conv1(feat))
            refine_half = self.conv2(h)
            refine = F.interpolate(refine_half, scale_factor=2,
                                   mode="bilinear", align_corners=False)
        return torch.sigmoid(refine)


def build_relukan_model(cfg: dict) -> nn.Module:
    """卷积 KAN 接入版模型构建入口（配合 train_relukan.py 使用）。

    cfg["model"]["type"] 支持 "dual_kan_relukan"（默认）/ "dual_kan_mamba_rk"。
    """
    model_cfg = cfg["model"]
    model_type = model_cfg.get("type", "dual_kan_relukan")
    if model_type in ("dual_kan_relukan", "dual_kan_mamba_rk"):
        print(f"[INFO] Building DualKANReluDetector (type={model_type})")
        return DualKANReluDetector(cfg)
    raise ValueError(f"Unknown relu-kan model type: {model_type}")
