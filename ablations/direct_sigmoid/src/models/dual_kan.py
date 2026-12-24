"""双KAN物理场估计框架（背景分支由配置选择）。

基于红外退化物理模型 I = B + T + n：
- 目标分支：Wav-KAN（墨西哥帽激活，带通微分倾向）→ 非负目标强度场 T
- 背景分支：Gaussian-KAN（高斯激活，低通平滑倾向）→ 非负背景强度场 B
- 差分检测：D = T / (B + ε)，P = D / (D + τ)

论文模型使用 Mamba 背景估计模块。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import SharedEncoder, ConvBlock
from .layers import KANBlock, GaussianKANBlock, ResKANBlock, MLPBlock
from .mamba_bg import MambaBackgroundBranch, DilatedConvBackgroundBranch
from .residual_refine import ResidualRefinementHead
from .independent_refine import IndependentRefinementHead
from .layers.adaptive_skip import AdaptiveSkipFusion
from .layers.kan_block import TokenMLPBlock


def _build_target_block(block_type: str, in_channels: int, mid_channels: int,
                        depth: int, s_init: float) -> nn.Module:
    """按类型构建目标分支的主干 Block（消融 A8a/A12a/A12b）。

    Args:
        block_type: "wav_kan"（默认，墨西哥帽）/ "gaussian_kan"（A8a/A12b，高斯 RBF）
                    / "relu_mlp"（A12a，标准 MLP 对照）
    """
    if block_type == "wav_kan":
        return KANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "gaussian_kan":
        return GaussianKANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "relu_mlp":
        return MLPBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "token_mlp":
        return TokenMLPBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    if block_type == "res_kan":
        return ResKANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
    raise ValueError(f"Unknown target block_type: {block_type}")


class TargetBranch(nn.Module):
    """目标分支：Wav-KAN → 非负目标强度场 T。

    纯局部卷积级操作，不接全局扫描，保护亚像素目标不被稀释。

    结构：
        KANBlock(Wav-KAN, depth=3) → 1×1 Conv(→1通道) → Softplus → 上采样×4

    Args:
        in_channels: 输入特征通道数（编码器输出，默认64）
        mid_channels: KANBlock 中间/输出通道数（默认64）
        depth: KANBlock 内 Block 级数（默认3）
        s_init: KAN 尺度矩阵 S 初始化值（默认1.0）
        upsample_scale: 上采样倍率（编码器2级下采样→4，默认4）
    """

    def __init__(
        self,
        in_channels: int = 64,
        mid_channels: int = 64,
        depth: int = 3,
        s_init: float = 1.0,
        upsample_scale: int = 4,
        block_type: str = "wav_kan",
    ):
        super().__init__()
        self.kan = _build_target_block(block_type, in_channels, mid_channels,
                                       depth=depth, s_init=s_init)
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.upsample = nn.Upsample(
            scale_factor=upsample_scale, mode="bilinear", align_corners=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 编码器特征 (B, in_channels, H/4, W/4)

        Returns:
            T: 非负目标强度场 (B, 1, H, W)
        """
        feat = self.kan(x)                              # (B, mid_channels, H/4, W/4)
        t_low = F.softplus(self.out_conv(feat))         # (B, 1, H/4, W/4), 非负
        t = self.upsample(t_low)                         # (B, 1, H, W)
        return t


class UTargetDecoder(nn.Module):
    """U 型目标解码器：支持两到五级编码器，保留原两/三级参数名和执行路径。

    四/五级模式先通过额外 H/16、H/8 跳跃连接逐级恢复，再接原 H/4、H/2、H 路径。

    诊断（RESULTS §9.7）：T 分支在 64² KAN 后对 2~8px 小目标响应仅 ~0.001，5-9px
    目标漏检率 50% vs >64px 8%；detail_head（f1 单级注入 T）验证 +12.5pt IoU
    （0.584→0.709，超已发表 DNANet 0.708）。本模块为正式 U 型解码路径：

        feat(64²) --KANBlock--> dec3 --↑2--> 128² + f2(48ch) --ConvBlock--> dec2
        --↑2--> 256² + f1(48ch) --ConvBlock--> dec1 --1×1 Conv--> Softplus--> T(256²)

    - KAN 仅保留在 64²（提取目标线索，显存可控——KAN 激活随 token² 增长，128² 会 OOM）
    - 高分辨率路径用标准卷积（细节融合稳定，256² 显存开销小）
    - f1/f2 跳跃连接等价 detail_head 的正式化（f1 注入并入 dec1），Stage1 时 T≡0 不受影响
    """

    def __init__(self, in_channels: int = 96, f2_channels: int = 48,
                 f1_channels: int = 48, mid_channels: int = 64,
                 depth: int = 3, s_init: float = 1.0,
                 aux_heads: bool = False, f3_channels: int = None,
                 skip_fusion_cfg: dict = None, deep_skip_channels=None,
                 deep_dropout_p: float = 0.0, block_type: str = "wav_kan"):
        super().__init__()
        self.kan = _build_target_block(block_type, in_channels, mid_channels, depth, s_init)
        self.dec3 = ConvBlock(mid_channels, mid_channels)              # 64²
        self.dec2 = ConvBlock(mid_channels + f2_channels, mid_channels)  # 128²
        self.dec1 = ConvBlock(mid_channels + f1_channels, 32)          # 256²
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)
        # A2 辅助监督头：在 H/2 (128²) 和全分辨率 (256²) 特征上接 1×1 logits
        self.aux_heads = aux_heads
        if aux_heads:
            self.aux_half_head = nn.Conv2d(mid_channels, 1, kernel_size=1)
            self.aux_full_head = nn.Conv2d(32, 1, kernel_size=1)
        # Three encoder stages add an H/4 skip between H/8 and H/2 decoding.
        # None adds no parameters and preserves the original two-stage keys.
        self.dec_quarter = (ConvBlock(mid_channels + f3_channels, mid_channels)
                            if f3_channels is not None else None)
        skip_cfg = skip_fusion_cfg or {}
        self.skip_half = self.skip_full = None
        if skip_cfg.get("enabled", False):
            hidden = skip_cfg.get("hidden_channels", 16)
            strength = skip_cfg.get("strength", .5)
            self.skip_half = AdaptiveSkipFusion(f2_channels, mid_channels, hidden, strength)
            self.skip_full = AdaptiveSkipFusion(f1_channels, mid_channels, hidden, strength)
        # For four/five encoder stages: decode H/16 and H/8 before the old H/4 path.
        # Empty for legacy models, so both their keys and initialization stay intact.
        self.deep_decoders = nn.ModuleList(
            ConvBlock(mid_channels + c, mid_channels) for c in (deep_skip_channels or ())
        )
        if not 0.0 <= deep_dropout_p < 1.0:
            raise ValueError("deep_dropout_p must be in [0, 1)")
        # Optional channel dropout only on coarse target features, before H/4 decoding.
        # Identity adds no state or RNG consumption to the default legacy path.
        self.deep_dropout = (nn.Dropout2d(deep_dropout_p) if deep_dropout_p else nn.Identity())

    def forward(self, feat: torch.Tensor, f2: torch.Tensor,
                f1: torch.Tensor, f3: torch.Tensor = None, deep_skips=None,
                *, return_logits=False):
        """返回 T（非负）和可选辅助 logits。

        Returns:
            dict if aux_heads else Tensor:
                aux_heads=True: {"T":(B,1,H,W)非负, "aux_half":(B,1,H/2,W/2)logits,
                                 "aux_full":(B,1,H,W)logits}
                aux_heads=False: T tensor (B,1,H,W) 非负
        """
        d = self.kan(feat)                                             # 64²
        d = self.deep_dropout(self.dec3(d))
        deep_skips = () if deep_skips is None else deep_skips
        if len(deep_skips) != len(self.deep_decoders):
            raise ValueError("U decoder requires one skip for each extra encoder stage")
        for decoder, skip in zip(self.deep_decoders, deep_skips):
            d = F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            d = self.deep_dropout(decoder(torch.cat([d, skip], dim=1)))
        if self.dec_quarter is not None:
            if f3 is None:
                raise ValueError("U decoder with three or more stages requires its H/4 skip feature")
            d = F.interpolate(d, size=f3.shape[-2:], mode="bilinear", align_corners=False)
            d = self.dec_quarter(torch.cat([d, f3], dim=1))
        d = F.interpolate(d, scale_factor=2, mode="bilinear",
                          align_corners=False)                         # 128²
        half_skip = self.skip_half(f2, d) if self.skip_half is not None else f2
        d = self.dec2(torch.cat([d, half_skip], dim=1))
        aux_half = self.aux_half_head(d) if self.aux_heads else None
        d = F.interpolate(d, scale_factor=2, mode="bilinear",
                          align_corners=False)                         # 256²
        full_skip = self.skip_full(f1, d) if self.skip_full is not None else f1
        d = self.dec1(torch.cat([d, full_skip], dim=1))
        aux_full = self.aux_full_head(d) if self.aux_heads else None
        logits = self.out_conv(d)
        T = F.softplus(logits)
        if return_logits:
            return {"T": T, "logits": logits, "aux_half": aux_half, "aux_full": aux_full}
        if self.aux_heads:
            return {"T": T, "aux_half": aux_half, "aux_full": aux_full}
        return T


class BackgroundBranchNoMamba(nn.Module):
    """背景分支（无Mamba版）：Gaussian-KAN → 非负背景强度场 B。

    MVP 阶段仅用 Gaussian-KAN 做局部低通倾向特征提取。
    M7/M8 将增加显著性掩蔽 + Mamba 全局扫描 + 空间σ图 + 显式高斯空间平滑。

    结构：
        GaussianKANBlock(depth=3) → 1×1 Conv(→1通道) → Softplus → 上采样×4

    Args:
        in_channels: 输入特征通道数（默认64）
        mid_channels: KANBlock 中间/输出通道数（默认64）
        depth: KANBlock 内 Block 级数（默认3）
        s_init: KAN 尺度矩阵 S 初始化值（默认1.0）
        upsample_scale: 上采样倍率（默认4）
    """

    def __init__(
        self,
        in_channels: int = 64,
        mid_channels: int = 64,
        depth: int = 3,
        s_init: float = 1.0,
        upsample_scale: int = 4,
        block_type: str = "gaussian_kan",   # A8b: "wav_kan" 用 Wav-KAN（墨西哥帽）
    ):
        super().__init__()
        if block_type == "gaussian_kan":
            self.kan = GaussianKANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
        elif block_type == "wav_kan":
            self.kan = KANBlock(in_channels, mid_channels, depth=depth, s_init=s_init)
        else:
            raise ValueError(f"Unknown bg block_type: {block_type}")
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.upsample = nn.Upsample(
            scale_factor=upsample_scale, mode="bilinear", align_corners=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 编码器特征 (B, in_channels, H/4, W/4)

        Returns:
            B: 非负背景强度场 (B, 1, H, W)
        """
        feat = self.kan(x)                              # (B, mid_channels, H/4, W/4)
        b_low = F.softplus(self.out_conv(feat))         # (B, 1, H/4, W/4), 非负
        b = self.upsample(b_low)                         # (B, 1, H, W)
        return b


class RefineHead(nn.Module):
    """轻量细化解码头（tune4 第二轮结构性改进，v4 门控调制）。

    动机：差分比值场 P_diff = D/(D+τ) 对低对比度目标/边缘无法饱和覆盖
    （tune3 实测仍有 ~29% GT 像素 P<0.5 被漏检），这是结构性限制。
    解码头在 H/2 分辨率融合多尺度编码器特征与概率场，学习像素级细节补全：

        concat(F1↓@H/2, F2↑@H/2, T↓, P_diff↓) → 2×3×3 Conv → sigmoid → g ∈ [0,1]

    最终概率 P = P_diff · (0.5 + 0.5·g)（门控调制式）。

    **v4 修复（v1/v2/v3 三轮失败最终归因）**：
    1. v1 失败：head 输入含原始差分 D（B 被压灭后 D~1e6 尺度失衡）→ conv 权重死亡。
    2. v2 失败：融合路径 w·P_diff 的 seg 梯度仍经 P_diff→D→B 反向压灭背景场，
       head 被背景梯度压成恒 0 → pred 恒 0.2 全灭。
    3. v3 失败（B.detach() 弄巧成拙）：切断 seg→B 梯度的同时，也切断了 tune3 中
       "背景像素压 P 必须抬 B"的自然平衡；且残差式 P = P_diff + Δ 里 Δ∈[-0.5,0.5]
       提供了独立于 B 的背景压制通道 → B 失去抬升保护被 sparse/decouple 压灭
       → P_diff 恒 1、Δ 被压到 -0.5 下限 → pred 恒 0.5 全灭。
    4. v4 门控调制：P = P_diff · (0.5 + 0.5·g)，g = sigmoid(head)。
       a. 背景像素 P ∝ P_diff → seg 压背景必须压 P_diff → 恢复 tune3 的 B 平衡保护
          （B 偏小 → 背景 P_diff 抬升 → BCE 惩罚 → 抬 B），B 不再被压灭；
       b. head 的 seg 梯度乘 P_diff（∂P/∂g = 0.5·P_diff）→ 只在目标区域生效，
          背景不再训练 head，杜绝背景梯度压死 head；
       c. 保底：head 不学时 g=0.5 → P = 0.75·P_diff，行为贴近 tune3（0.561 底线）。

    Args:
        enc_channels: 编码器末级（最终池化后）通道数（默认96）
        stage1_channels: 编码器 stage1（全分辨率）通道数（默认48）
        mid_channels: 卷积中间通道数（默认64）
        fusion_init: 保留参数（兼容配置，不再使用）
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
        """前向传播，返回门控调制因子 g∈[0,1]（sigmoid）。

        Args:
            f1: stage1 特征（全分辨率）(B, C1, H, W)（编码器 ConvBlock 保分辨率）
            f2: 最终编码特征 (B, C2, H/4, W/4)
            T: 目标强度场 (B, 1, H, W)
            P_diff: 差分概率场（已 detach）(B, 1, H, W) ∈ [0,1]

        Returns:
            g: 门控调制因子 (B, 1, H, W) ∈ [0,1]，P = P_diff · (0.5 + 0.5·g)
        """
        # 强制 fp32 计算，避免 AMP fp16 溢出/精度损失
        with torch.cuda.amp.autocast(enabled=False):
            f1_half = F.avg_pool2d(f1, kernel_size=2)                          # (B,C1,H/2,W/2)
            f2_up = F.interpolate(f2, size=f1_half.shape[-2:],
                                  mode="bilinear", align_corners=False)        # 对齐 H/2（自适应 num_stages）
            tp = torch.cat([T, P_diff], dim=1)                                 # (B,2,H,W)
            tp_half = F.avg_pool2d(tp, kernel_size=2)                          # (B,2,H/2,W/2)
            feat = torch.cat([f1_half, f2_up, tp_half], dim=1)                 # (B, C1+C2+2, H/2, W/2)
            h = self.act(self.conv1(feat))                                     # (B, mid, H/2, W/2)
            refine_half = self.conv2(h)                                        # (B, 1, H/2, W/2) logits
            refine = F.interpolate(refine_half, scale_factor=2,
                                   mode="bilinear", align_corners=False)       # (B, 1, H, W)
        # 门控调制因子：g∈[0,1]，P = P_diff·(0.5 + 0.5·g)——背景压制回到 P_diff（保 B），
        # head 梯度乘 P_diff 只在目标区生效
        return torch.sigmoid(refine)


class DualKANDetector(nn.Module):
    """双KAN物理场估计检测器（无Mamba版，MVP）。

    总体数据流：
        I → SharedEncoder → F_enc
            → TargetBranch(Wav-KAN) → T (非负目标强度场)
            → BackgroundBranchNoMamba(Gaussian-KAN) → B (非负背景强度场)
        D = T / (B + ε)          # 对比度差分图
        P = D / (D + τ)          # 概率图，τ可学习初始1.0

    Args:
        cfg: 配置 dict，需包含 model 字段
    """

    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg["model"]
        enc_cfg = model_cfg["encoder"]
        kan_cfg = model_cfg.get("kan", {})
        head_cfg = model_cfg.get("head", {})

        # 共享编码器
        self.encoder = SharedEncoder(
            in_channels=model_cfg.get("in_channels", 1),
            base_channels=enc_cfg.get("hidden_dim", 32),
            num_stages=enc_cfg.get("num_stages", 2),
            block_type=enc_cfg.get("block_type", "conv"),
            downsample=enc_cfg.get("downsample", "maxpool"),
            max_channels=enc_cfg.get("max_channels"),
        )
        enc_out_channels = self.encoder.out_channels  # 64

        # 上采样倍率 = 2^num_stages
        upsample_scale = 2 ** enc_cfg.get("num_stages", 2)

        # KAN 公共参数
        depth = kan_cfg.get("depth", 3)
        s_init = kan_cfg.get("s_init", 1.0)
        mid_channels = kan_cfg.get("mid_channels", 64)

        # 目标分支（Wav-KAN）
        target_cfg = model_cfg.get("target_branch", {})
        target_block_type = target_cfg.get("block_type", "wav_kan")  # 消融 A8a/A12a/A12b
        # 目标保定位（use_h4=True）：目标分支吃 stage3 池化前特征（H/4，如 64²），
        # 上采样 ×2^(n-1) 回原分辨率；背景分支仍用 H/8 全局特征。默认 False 保持旧行为。
        self.target_use_h4 = target_cfg.get("use_h4", False)
        target_upsample = (2 ** (enc_cfg.get("num_stages", 2) - 1)
                           if self.target_use_h4 else upsample_scale)
        # U 型目标解码器（type="u_decoder"）：3 级上采样 + 跳跃连接（f1/f2）输出 256² T。
        # detail_head 验证（§9.7）+12.5pt IoU 后正式化——f1 注入并入解码器，无需再单设。
        self.use_u_decoder = target_cfg.get("type", "wav_kan") == "u_decoder"
        self.use_aux_heads = target_cfg.get("aux_heads", False)
        if not self.use_u_decoder and "input_stride" in target_cfg:
            raise ValueError("target_branch.input_stride requires type=u_decoder")
        if self.use_u_decoder:
            if self.encoder.num_stages not in (2, 3, 4, 5):
                raise ValueError("U decoder supports two to five encoder stages")
            # Select the target entry independently of the deep background entry.
            # The omitted/default stride retains the original modules and RNG path.
            self.target_input_stride = target_cfg.get("input_stride", upsample_scale)
            stride = self.target_input_stride
            if (type(stride) is not int or stride < 4 or stride > upsample_scale
                    or stride & (stride - 1)):
                raise ValueError("target input_stride must be a power of two between 4 and encoder stride")
            self.target_feature_index = stride.bit_length() - 1
            target_channels = self.encoder.stage_channels[
                min(self.target_feature_index, self.encoder.num_stages - 1)]
            self.target_branch = UTargetDecoder(
                in_channels=target_channels,
                f2_channels=self.encoder.stage_channels[1],
                f1_channels=self.encoder.stage_channels[0],
                mid_channels=target_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                aux_heads=self.use_aux_heads,
                f3_channels=(self.encoder.stage_channels[2]
                             if self.target_feature_index >= 3 else None),
                skip_fusion_cfg=target_cfg.get("skip_fusion"),
                deep_skip_channels=list(reversed(
                    self.encoder.stage_channels[3:self.target_feature_index])),
                deep_dropout_p=target_cfg.get("deep_dropout_p", 0.0),
                block_type=target_block_type,
            )
        else:
            self.target_branch = TargetBranch(
                in_channels=enc_out_channels,
                mid_channels=target_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                upsample_scale=target_upsample,
                block_type=target_block_type,
            )

        # 背景分支（Gaussian-KAN；M8：type=mamba 时用 MambaBackgroundBranch；
        # A1b：type=dilated_conv 时用 DilatedConvBackgroundBranch（CNN 全局建模对照））
        bg_cfg = model_cfg.get("bg_branch", {})
        bg_type = bg_cfg.get("type", "gaussian_kan_no_mamba")
        if bg_type == "none":
            if head_cfg.get("diff_mode") != "target_only":
                raise ValueError("A missing background branch requires target_only readout")
            self.bg_branch = None
        elif bg_type == "mamba":
            mamba_cfg = dict(bg_cfg.get("mamba", {}))
            mamba_cfg.setdefault("enabled", True)
            self.bg_branch = MambaBackgroundBranch(
                in_channels=enc_out_channels,
                mid_channels=bg_cfg.get("out_channels", mid_channels),
                depth=depth,
                s_init=s_init,
                upsample_scale=upsample_scale,
                mamba_cfg=mamba_cfg,
                block_type=bg_cfg.get("block_type", "gaussian_kan"),
                mixer=bg_cfg.get("mixer", "mamba"),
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

        # 高分辨率细节注入头（tune4 分辨率验证，可选）：
        # 诊断：T 分支在 64² 上 KAN 后对 2~8px 小目标响应仅 ~0.001（上采样弥散前已丢失），
        # 小目标（5-9px）漏检率 50% vs 大目标 8%。f1 是 256² 全分辨率浅层特征，
        # 用 2 层 conv 提取细节残差加到 T（softplus 只增不减、保 T 非负）——
        # 等价于 U 型跳跃连接的第一级注入，验证"高分辨率细节能否补上小目标"。
        detail_cfg = model_cfg.get("detail_head", {})
        self.detail_head = None
        if detail_cfg.get("enabled", False):
            self.detail_head = nn.Sequential(
                nn.Conv2d(self.encoder.base_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
            )
        # 深层语义门控（用户设计假设）：T = T_coarse + g(f1, Up(F_deep))·Softplus(h(f1))
        # 现状 detail_head 只增不减、无上下文筛选——既能补小目标也能放大背景亮点。
        # g∈[0,1] 由浅层细节 f1 + 深层上下文（与 T_coarse 同源：use_h4→feats[-2]，否则 feat）
        # 轻量判定哪些细节值得增强，补召回的同时控制虚警。bias 初始 2.0 → g≈0.88（接近无门控），
        # 训练中学门控，避免引入瞬时回归。参数量 ≈3.9K，可忽略。
        self.detail_gate = None
        if self.detail_head is not None and detail_cfg.get("gated", False):
            gate_in = self.encoder.base_channels + enc_out_channels
            self.detail_gate = nn.Sequential(
                nn.Conv2d(gate_in, 16, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid(),  # g ∈ [0,1]（必须：无界 logits 会在训练中被推大，
                               # g·clamp(softplus,2) 在 AMP fp16 下溢出 Inf → T=Inf
                               # → D=Inf → P=NaN → BCE assert 崩溃，§11.2 已定位）
            )
            # g 初始 0.5（sigmoid(0)=0.5，中间值，渐进学习开关）
            nn.init.constant_(self.detail_gate[-2].bias, 0.0)
        # 乘性注入开关（R3：detail_head.mult=true 时 T = T_coarse·(1+clamp(softplus(detail),2))）
        # 证据链：虚警 T 响应 100% 来自 detail_head（T_coarse 死）；R1 加性推大 T → 背景亮点
        # 同步放大 → FP 爆炸；R2 去掉 detail → T_coarse 独立撑不起检测（IoU 0.43）。
        # 乘性：coarse 管空间（目标在哪里）、detail 管强度（多强）——背景处 T_coarse≈0，
        # detail 的背景响应被清零，从机制上消除"detail 增强背景亮点"的虚警。
        self.detail_mult = bool(detail_cfg.get("mult", False))

        # 差分检测参数
        self.eps = head_cfg.get("eps", 1e-6)
        # B 下界软化除法（b_floor>0 时 D=T/(B+ε+b_floor)）：
        # 错误归因证据——当前模型 T 分支输出过弱（目标处 T 中位数~1e-3），
        # 判决完全押在 B 塌陷（B→0 除爆）上，虚警（B 在背景噪声处塌陷）与
        # 真目标在 P 上同饱和到 1、不可区分。b_floor 强制 D 在非饱和区计算，
        # 迫使 T 分支恢复真实目标强度判别力（消融路线 R1）。
        self.b_floor = head_cfg.get("b_floor", 0.0)
        # τ 可学习参数，初始 1.0，clamp 保证正数
        self.tau = nn.Parameter(torch.tensor(head_cfg.get("tau_init", 1.0)))
        # 消融 A9：差分形式（"ratio"=T/(B+ε) 默认 / "subtract"=T-B / "iminusb"=I-B）
        self.diff_mode = head_cfg.get("diff_mode", "ratio")
        # 消融 A10：概率映射（"div_tau"=D/(D+τ) 默认 / "sigmoid"=σ(D)）
        self.prob_mode = head_cfg.get("prob_mode", "div_tau")
        self.direct_sigmoid = self.diff_mode == "target_logit"
        if self.direct_sigmoid and (
            self.prob_mode != "sigmoid" or not self.use_u_decoder or self.detail_head is not None
        ):
            raise ValueError("target_logit requires sigmoid and a U decoder without detail injection")

        # 轻量细化解码头（tune4 起可选；默认关闭保持与旧版行为一致）
        refine_cfg = model_cfg.get("refine_head", {})
        self.refine_enabled = refine_cfg.get("enabled", False)
        if self.refine_enabled:
            self.refine_head = RefineHead(
                enc_channels=enc_out_channels,
                stage1_channels=self.encoder.base_channels,
                mid_channels=refine_cfg.get("mid_channels", 64),
                fusion_init=refine_cfg.get("fusion_init", 0.5),
            )

        residual_cfg = model_cfg.get("residual_refine", {})
        self.residual_refine = None
        if residual_cfg.get("enabled", False):
            if self.refine_enabled:
                raise ValueError("Use either residual_refine or the legacy refine_head")
            self.residual_refine = ResidualRefinementHead(
                feature_channels=self.encoder.base_channels,
                image_channels=model_cfg.get("in_channels", 1),
                hidden_channels=residual_cfg.get("hidden_channels", 16),
                max_logit_residual=residual_cfg.get("max_logit_residual", 2.0),
            )

        independent_cfg = model_cfg.get("independent_refine", {})
        self.independent_refine = None
        if independent_cfg.get("enabled", False):
            if self.refine_enabled or self.residual_refine is not None:
                raise ValueError("Enable only one refinement head")
            self.independent_refine = IndependentRefinementHead(
                feature_channels=self.encoder.stage_channels[:3],
                image_channels=model_cfg.get("in_channels", 1),
                hidden_channels=independent_cfg.get("hidden_channels", 32),
                projection_channels=independent_cfg.get("projection_channels", 8),
                initial_probability=independent_cfg.get("initial_probability", .01),
            )

        # Stage1 强制 T=0 开关（tune4 根因修复）：
        # 目标分支冻结 ≠ T 输出为 0——冻结只停梯度，前向输出仍是随机初始化的
        # 全图非零场（mean≈0.45），L_rec = ||I − (T+B)|| 会被随机 T 部分满足，
        # B 失去重建压力被挤死（checkpoint 推理 B mean≈1e-7）。
        # 按 recon_loss 文档设计意图（"Stage1 中 T=0，退化为 L_rec = ||I − B||₁"），
        # Stage1 由 trainer 置 True，令 T≡0，重建任务完全由 B 承担。
        self.force_T_zero = False

    def set_force_T_zero(self, flag: bool) -> None:
        """训练阶段控制：Stage1 时强制 T≡0（重建任务全部交给 B）。"""
        self.force_T_zero = bool(flag)

    def forward(self, x: torch.Tensor) -> dict:
        """前向传播。

        Args:
            x: 输入红外图像 (B, 1, H, W)，归一化 [0,1]

        Returns:
            dict: {
                "pred": 概率图 P (B, 1, H, W) ∈ [0,1],
                "T": 目标强度场 (B, 1, H, W) ≥ 0,
                "B": 背景强度场 (B, 1, H, W) ≥ 0,
                "D": 差分图 (B, 1, H, W) ≥ 0,
            }
        """
        # 共享编码：各级下采样前 skip，以及最终 H/2**num_stages 的编码特征。
        feats = self.encoder.forward_features(x)
        f1 = feats[0]                              # (B, C1, H, W)
        feat = feats[-1]

        # 双分支估计
        # T_coarse 保留计算图（不 detach）：位置损失 lambda_pos>0 时需要把梯度反传
        # 到 target_branch。T_detail 的计算用 T_coarse.detach()，使 detail_head 的
        # 梯度不反向流回 target_branch。可视化时下游自行 .detach()。
        T_coarse = None
        T_detail = None
        aux_half = None
        aux_full = None
        if self.use_u_decoder:
            readout_options = {"return_logits": True} if self.direct_sigmoid else {}
            u_out = self.target_branch(feats[self.target_feature_index], feats[1], f1,
                                       feats[2] if self.target_feature_index >= 3 else None,
                                       deep_skips=list(reversed(feats[3:self.target_feature_index])),
                                       **readout_options)
            if isinstance(u_out, dict):
                T = u_out["T"]
                aux_half = u_out.get("aux_half")
                aux_full = u_out.get("aux_full")
            else:
                T = u_out
        elif self.target_use_h4:
            # 目标保定位：吃 stage3 池化前特征（H/4，如 64²），×2^(n-1) 回原分辨率
            T = self.target_branch(feats[-2])  # (B, C2, H/4, W/4) → (B, 1, H, W)
        else:
            T = self.target_branch(feat)  # (B, 1, H, W), 非负
        T_coarse = T  # 保留计算图；位置损失反传 target_branch 的通道
        if self.detail_head is not None and not self.force_T_zero:
            # 高分辨率细节注入：f1(256²) → 细节残差（只增不减），补小目标强度
            if self.detail_gate is not None:
                # 门控版：深层上下文决定哪些细节值得增强（补召回、压虚警）
                # 稳定性三件套（§11.2 崩溃修复）：
                #  1) gate 输入 detach——切断 "h 增大→g 增大→注入更多" 的梯度正反馈；
                #  2) 注入限幅 clamp(softplus, max=2.0)——防 detail_head 输出在
                #     AMP fp16 下溢出 Inf → T 含 Inf → P=NaN → BCE assert；
                #  3) g 初始 0.5（见 __init__），渐进学习开关。
                f_deep = feats[-2] if self.target_use_h4 else feat
                f_deep_up = F.interpolate(f_deep, size=f1.shape[-2:],
                                          mode="bilinear", align_corners=False)
                g = self.detail_gate(
                    torch.cat([f1.detach(), f_deep_up.detach()], dim=1)
                )  # (B,1,H,W)∈[0,1]
                T = T + g * torch.clamp(F.softplus(self.detail_head(f1)), max=2.0)
            elif self.detail_mult:
                # 乘性注入：T = T_coarse·(1+clamp(softplus(detail),2))（R3，见 __init__ 注释）
                # softplus 上界 clamp 2.0：防 T_coarse·detail 在 fp16 下溢出（D clamp 已兜底）
                T = T * (1.0 + torch.clamp(F.softplus(self.detail_head(f1)), max=2.0))
            else:
                T = T + F.softplus(self.detail_head(f1))
        if self.force_T_zero:
            # Stage1：目标分支冻结 → T≡0（重建任务完全由 B 承担，见 set_force_T_zero 注释）
            T = torch.zeros_like(T)
        if T_detail is not None or T_coarse is not None:
            # T_detail = detail_head 注入量；T_coarse.detach() 切断梯度反传 target_branch，
            # 使 detail_head 的梯度只更新自身参数，不与位置损失梯度在 target_branch 上混合。
            T_detail = (T - T_coarse.detach()) if self.detail_head is not None and not self.force_T_zero else None
        if self.bg_type == "none":
            B = None
        elif self.bg_type in ("mamba", "dilated_conv"):
            # Mamba 背景分支：显著性掩蔽需要目标强度场 T（内部 detach）
            bg_out = self.bg_branch(feat, T)
            B = bg_out["B"]
        else:
            B = self.bg_branch(feat)  # (B, 1, H, W), 非负

        # 差分检测（v4：B 恢复梯度——tune3 实证 B 的稳定依赖 seg 经 P_diff 的
        # 双向梯度（目标像素压 B、背景像素抬 B）；v3 的 B.detach() 切断了这条
        # 平衡，B 被 sparse/decouple 压灭导致全灭，现恢复。
        # D 强制 fp32：B 极小（~1e-4）时 D 可达 1e6，AMP fp16 下会溢出为 Inf → NaN）
        tau = self.tau.clamp(min=1e-6)
        if self.diff_mode in ("ratio", "global_ratio"):
            denominator = B.float()
            if self.diff_mode == "global_ratio":
                denominator = denominator.mean(dim=(-2, -1), keepdim=True)
            D = T.float() / (denominator + self.eps + self.b_floor)
            # R2 数值防护：T 无界（无 detail_head 时 T_coarse 被 Stage2 推大），
            # fp16 下 T 可溢出 Inf → D=Inf → P=NaN → BCE assert（Loss.cu:89 崩溃）。
            # D clamp 上限 1e4：对 P 的影响是饱和（P≈1），不影响 BCE 训练目标，
            # 但阻断 Inf 梯度与 NaN 传播。
            D = torch.clamp(D, max=1e4)
            T = torch.nan_to_num(T)
            B = torch.nan_to_num(B)
        elif self.diff_mode == "subtract":
            # A9a：D = T − B（可负），与传统相减一致
            D = (T.float() - B.float())
        elif self.diff_mode == "iminusb":
            # A9b：D = I − B（传统背景减除，T 不参与差分）
            D = (x.float() - B.float())
        elif self.diff_mode == "target_only":
            D = T.float().clamp(max=1e4)
        elif self.direct_sigmoid:
            D = torch.zeros_like(T, dtype=torch.float32) if self.force_T_zero else u_out["logits"].float()
        elif self.diff_mode in ("positive_subtract", "positive_iminusb"):
            # Rectify before D/(D+tau); a signed denominator can turn negative
            # contrast into high probability.
            signal = T if self.diff_mode == "positive_subtract" else x
            D = (signal.float() - B.float()).clamp(min=0.0, max=1e4)
        else:
            raise ValueError(f"Unknown diff_mode: {self.diff_mode}")

        if self.prob_mode == "div_tau":
            P_diff = D / (D + tau)                            # (B, 1, H, W), ∈ [0,1], fp32
            # subtract/iminusb 模式下 D 可负，P_diff 可能 <0，clamp 到 [0,1]
            P_diff = torch.clamp(P_diff, 0.0, 1.0)
            # R2 数值防护兜底：防上游 D 仍含 NaN/Inf 时 P 传播 NaN → BCE assert
            P_diff = torch.nan_to_num(P_diff, nan=0.5, posinf=1.0, neginf=0.0)
        elif self.prob_mode == "sigmoid":
            # A10：P = σ(D)，对负 D 也合理
            P_diff = torch.sigmoid(D)
        else:
            raise ValueError(f"Unknown prob_mode: {self.prob_mode}")

        # 细化解码头（启用时）：P = P_diff · (0.5 + 0.5·g)（门控调制式，v4）
        # 1) 背景 P ∝ P_diff → seg 压背景必须压 P_diff → 恢复 B 的抬升保护；
        # 2) head 梯度乘 P_diff → 只在目标区生效，背景不训 head；
        # 3) 保底：head 不学（g=0.5）→ P = 0.75·P_diff ≈ tune3 行为。
        if self.refine_enabled:
            g = self.refine_head(f1, feat, T, P_diff.detach())  # g∈[0,1]
            P = torch.clamp(P_diff * (0.5 + 0.5 * g), 0.0, 1.0)
            outputs = {
                "pred": P,
                "T": T,
                "B": B,
                "D": D,
                "P_diff": P_diff,
                "P_refine": g,
                "T_coarse": T_coarse,
                "T_detail": T_detail,
                "aux_half": aux_half,
                "aux_full": aux_full,
            }
        else:
            P = P_diff
            outputs = {
                "pred": P,
                "T": T,
                "B": B,
                "D": D,
                "T_coarse": T_coarse,
                "T_detail": T_detail,
                "aux_half": aux_half,
                "aux_full": aux_full,
            }
        if self.residual_refine is not None and not self.force_T_zero:
            outputs["pred_base"] = outputs["pred"]
            outputs["pred"], outputs["refine_delta"] = self.residual_refine(
                f1, x, outputs["pred"])
        if self.independent_refine is not None and not self.force_T_zero:
            outputs["pred_base"] = outputs["pred"]
            outputs["pred"], outputs["independent_logits"] = self.independent_refine(
                feats[:3], x, outputs["pred_base"])
        if self.bg_type in ("mamba", "dilated_conv"):
            # 中间产物（可视化/可解释性用，不参与损失）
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
        """获取目标分支参数（用于三阶段训练的分组学习率/冻结）。"""
        return self.target_branch.parameters()

    def get_bg_branch_params(self):
        """获取背景分支参数（用于三阶段训练的分组学习率/冻结）。"""
        return self.bg_branch.parameters() if self.bg_branch is not None else iter(())

    def get_encoder_params(self):
        """获取编码器参数。"""
        return self.encoder.parameters()


class SingleBranchDetector(nn.Module):
    """单分支共享检测器（消融 A7）：一个共享 KANBlock 同时输出 T 和 B。

    与 DualKANDetector 的区别：
        - 双分支：独立 Wav-KAN 学 T + 独立 Gaussian-KAN/Mamba 学 B（物理解耦）
        - 单分支：共享 KANBlock → 两个 1×1conv 分别回归 T 和 B（无物理分工）

    用于验证"双分支物理解耦"相比"单分支共享特征"的增益。
    接口与 DualKANDetector 完全对齐（forward 返回 pred/T/B/D），loss/trainer 无需改动。
    """

    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg["model"]
        enc_cfg = model_cfg["encoder"]
        kan_cfg = model_cfg.get("kan", {})
        head_cfg = model_cfg.get("head", {})

        self.encoder = SharedEncoder(
            in_channels=model_cfg.get("in_channels", 1),
            base_channels=enc_cfg.get("hidden_dim", 32),
            num_stages=enc_cfg.get("num_stages", 2),
            block_type=enc_cfg.get("block_type", "conv"),
            downsample=enc_cfg.get("downsample", "maxpool"),
            max_channels=enc_cfg.get("max_channels"),
        )
        enc_out_channels = self.encoder.out_channels
        upsample_scale = 2 ** enc_cfg.get("num_stages", 2)

        depth = kan_cfg.get("depth", 3)
        s_init = kan_cfg.get("s_init", 1.0)
        mid_channels = kan_cfg.get("mid_channels", 64)

        # 共享 KANBlock（Wav-KAN），同时供 T/B 两个输出头
        self.shared_kan = KANBlock(enc_out_channels, mid_channels, depth=depth, s_init=s_init)
        self.out_t = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.out_b = nn.Conv2d(mid_channels, 1, kernel_size=1)
        self.upsample = nn.Upsample(
            scale_factor=upsample_scale, mode="bilinear", align_corners=False
        )

        self.eps = head_cfg.get("eps", 1e-6)
        self.tau = nn.Parameter(torch.tensor(head_cfg.get("tau_init", 1.0)))

        # 单分支模式下没有独立 bg_branch，set_saliency_alpha 为空操作
        self.force_T_zero = False

    def set_force_T_zero(self, flag: bool) -> None:
        self.force_T_zero = bool(flag)

    def forward(self, x: torch.Tensor) -> dict:
        feats = self.encoder.forward_features(x)
        feat = feats[-1]
        f_shared = self.shared_kan(feat)
        T_low = F.softplus(self.out_t(f_shared))
        B_low = F.softplus(self.out_b(f_shared))
        T = self.upsample(T_low)
        B = self.upsample(B_low)
        if self.force_T_zero:
            T = torch.zeros_like(T)

        tau = self.tau.clamp(min=1e-6)
        D = T.float() / (B.float() + self.eps)
        P = torch.clamp(D / (D + tau), 0.0, 1.0)
        return {"pred": P, "T": T, "B": B, "D": D}

    def set_saliency_alpha(self, epoch: int) -> None:
        pass

    def set_saliency_alpha_value(self, alpha: float) -> None:
        pass

    def get_target_branch_params(self):
        return list(self.shared_kan.parameters()) + list(self.out_t.parameters())

    def get_bg_branch_params(self):
        return list(self.out_b.parameters())

    def get_encoder_params(self):
        return self.encoder.parameters()
