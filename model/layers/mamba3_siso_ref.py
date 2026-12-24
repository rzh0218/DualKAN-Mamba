"""Mamba-3 SISO 纯 PyTorch 参考实现（mamba3_siso_ref）。

对齐 `mamba_ssm.modules.mamba3.Mamba3`（is_mimo=False）的模块级数学，
用于两类场景（SPEC v0.4 §10 R11）：
1. 本地无 CUDA / mamba_ssm 不可用时的 fallback（CPU 可跑）；
2. 单元测试与数值对照（验证 kernel 路径行为）。

复现要点（与官方 Triton `mamba3_siso_fwd` 内核一致）：
- 投影切分顺序 [z, x, B, C, dd_dt, dd_A, trap, angle]
- A = −heavy_tail(dd_A)，clamp ≤ −A_floor；DT = softplus(dd_dt + dt_bias)
- ADT = A·DT；trap = sigmoid(trap_proj)
- 旋转角相位：θ_t = cumsum(tanh(angle)·DT·π) mod 2π（SISO 路径无 rotary_dim_divisor）
- Q/K 加偏置（C_bias/B_bias，初始 1）→ K 旋转 → K 乘梯形混合尺度
  scale_t = DT_t·trap_t + DT_{t+1}·(1−trap_{t+1})（序列末尾 DT_{t+1}=0）
- SISO 逐 head 状态：h_t = e^{ADT_t} h_{t-1} + V_t ⊗ K̃_t；输出 y_t = Q̃_t·(e^{ADT_t} h_{t-1}) + (D + qk·γ_t)·V_t
  （与官方内核一致：输出用更新前状态，对角自贡献由 qk_dot 直连承担，不重复计入）
- z 分支 SiLU 门控；B/C 经 RMSNorm；out_proj 输出 d_inner → d_model

注意：参考实现保持 fp32 数学，不模拟 Triton 内核的 bf16 输入转换与分块
（chunk）数值路径，因此与 kernel 输出存在数值级差异（量级 ~1e-3），
二者差异由 mamba_ssm 可用环境下的数值对照测试给出（宽容差）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
    """Mamba-3 data-dependent A 激活：f(x)=1+x (x≥0)，f(x)=1/(1−x) (x<0)。"""
    neg = x.clamp_max(0)
    pos = x.clamp_min(0)
    return pos + torch.reciprocal(1 - neg)


def _angle_dt_cumsum(angles: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """旋转角相位累积：θ_t = cumsum(tanh(angle)·DT·π) mod 2π。

    Args:
        angles: (B, L, nheads, S) 原始角速率
        dt: (B, nheads, L) 时间步长

    Returns:
        (B, L, nheads, S) 累积相位，数值范围 [0, 2π)
    """
    phase_inc = torch.tanh(angles) * dt.transpose(1, 2).unsqueeze(-1) * math.pi
    theta = torch.cumsum(phase_inc, dim=1)
    theta = theta - 2 * math.pi * torch.floor(theta / (2 * math.pi))
    return theta


def _apply_rope(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """对最后一维的前 2S 个维度做 RoPE 式旋转（与官方内核一致）。

    Args:
        x: (B, L, nheads, N)，N=d_state
        theta: (B, L, nheads, S)，S=num_rope_angles，旋转前 S 对维度

    Returns:
        旋转后的 (B, L, nheads, N)，超过 2S 的维度不旋转
    """
    s = theta.shape[-1]
    x = x.to(theta.dtype)
    cos_t = torch.cos(theta)  # (B, L, nheads, S)
    sin_t = torch.sin(theta)
    x0 = x[..., 0:2 * s:2]
    x1 = x[..., 1:2 * s:2]
    out0 = x0 * cos_t - x1 * sin_t
    out1 = x0 * sin_t + x1 * cos_t
    rotated = torch.stack([out0, out1], dim=-1).flatten(-2)  # (B,L,nheads,2S)
    return torch.cat([rotated, x[..., 2 * s:]], dim=-1)


class _RMSNorm(nn.Module):
    """标准 RMSNorm（等价 mamba_ssm RMSNormGated 无门控情形）。"""

    def __init__(self, d: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class Mamba3SISOReference(nn.Module):
    """Mamba-3 SISO 纯 PyTorch 参考实现。

    参数名/形状与官方 `mamba_ssm.modules.mamba3.Mamba3`（is_mimo=False）
    一一对应，支持 state_dict 互换（配合 mamba_ssm 环境下对照）。

    Args:
        d_model: 模型通道数（序列维度）
        d_state: 每 head 状态维度（headdim_qk），必须为偶数
        expand: 扩展因子，d_inner = expand·d_model
        headdim: 每 head 的 V 维度（headdim_v），要求 d_inner % headdim == 0
        ngroups: B/C 分组数（nheads_qk），默认 1（Q/K 全 head 共享）
        rope_fraction: 旋转维度占比，∈ {0.5, 1.0}
        dt_min/dt_max/dt_init_floor/A_floor: 同官方默认
        is_outproj_norm: 是否启用输出投影前 RMSNorm（官方默认 False）
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        rope_fraction: float = 0.5,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        A_floor: float = 1e-4,
        is_outproj_norm: bool = False,
        chunk_size: int = 64,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.headdim = headdim
        self.ngroups = ngroups
        self.rope_fraction = rope_fraction
        self.A_floor = A_floor
        self.is_outproj_norm = is_outproj_norm
        # chunk_size 仅用于与官方 Mamba3 构造参数对齐；参考实现顺序扫描不使用分块
        self.chunk_size = int(chunk_size)

        assert rope_fraction in (0.5, 1.0), "rope_fraction ∈ {0.5, 1.0}"
        assert d_state % 2 == 0, "d_state 必须为偶数（旋转按对应用）"

        self.d_inner = int(self.expand * self.d_model)
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim
        self.num_bc_heads = ngroups

        # 旋转维度：split_tensor_size = d_state·rope_fraction 取偶，再 /2 得到旋转角个数
        split_tensor_size = int(d_state * rope_fraction)
        if split_tensor_size % 2 != 0:
            split_tensor_size -= 1
        self.num_rope_angles = split_tensor_size // 2
        assert self.num_rope_angles > 0

        # 投影：2·d_inner + 2·d_state·ngroups + 3·nheads + num_rope_angles
        d_in_proj = (
            2 * self.d_inner
            + 2 * self.d_state * self.num_bc_heads
            + 3 * self.nheads
            + self.num_rope_angles
        )
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False, **factory)

        # dt_bias 初始化（官方 log-uniform，softplus(0+dt_bias)=初始 DT）
        _dt = torch.exp(
            torch.rand(self.nheads, device=device, dtype=torch.float32)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        _dt = torch.clamp(_dt, min=dt_init_floor)
        _dt_bias = _dt + torch.log(-torch.expm1(-_dt))
        self.dt_bias = nn.Parameter(_dt_bias)
        self.dt_bias._no_weight_decay = True

        # B/C 偏置（初始 1）与 RMSNorm
        self.B_bias = nn.Parameter(
            torch.ones(self.nheads, 1, self.d_state, **factory)
        )
        self.C_bias = nn.Parameter(
            torch.ones(self.nheads, 1, self.d_state, **factory)
        )
        self.B_norm = _RMSNorm(self.d_state, device=device, dtype=dtype)
        self.C_norm = _RMSNorm(self.d_state, device=device, dtype=dtype)

        # D skip
        self.D = nn.Parameter(torch.ones(self.nheads, **factory))
        self.D._no_weight_decay = True

        if self.is_outproj_norm:
            self.norm = _RMSNorm(self.d_inner, device=device, dtype=dtype)

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, **factory)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            u: (B, L, d_model)

        Returns:
            (B, L, d_model)
        """
        batch, seqlen, _ = u.shape
        dtype = u.dtype
        # 计算精度：fp16/bf16 输入提升到 fp32（对齐官方 kernel 的稳定化处理）；
        # fp32/fp64 输入保持原精度（支持 float64 gradcheck）。
        compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

        zxBCdtAtrap = self.in_proj(u)
        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
            zxBCdtAtrap,
            [
                self.d_inner,
                self.d_inner,
                self.d_state * self.num_bc_heads,
                self.d_state * self.num_bc_heads,
                self.nheads,
                self.nheads,
                self.nheads,
                self.num_rope_angles,
            ],
            dim=-1,
        )
        z = z.view(batch, seqlen, self.nheads, self.headdim)
        x = x.view(batch, seqlen, self.nheads, self.headdim)
        B = B.view(batch, seqlen, self.num_bc_heads, self.d_state)
        C = C.view(batch, seqlen, self.num_bc_heads, self.d_state)

        # --- A / DT / ADT / trap / 角度（与官方前处理一致）---
        A = -heavy_tail_activation(dd_A.to(compute_dtype))
        A = torch.clamp(A, max=-self.A_floor)  # (B, L, nheads)
        DT = F.softplus(dd_dt + self.dt_bias.to(compute_dtype))  # (B, L, nheads)
        ADT = A * DT                           # (B, L, nheads)
        trap = torch.sigmoid(trap)             # (B, L, nheads)

        angles = angles.unsqueeze(-2).expand(
            -1, -1, self.nheads, -1
        ).to(compute_dtype)                    # (B, L, nheads, S)

        # --- B/C RMSNorm（共享 head），并广播为逐 head 形式 ---
        B = self.B_norm(B)                     # (B, L, ngroups, d_state)
        C = self.C_norm(C)

        # 梯形混合尺度：scale_t = DT_t·trap_t + DT_{t+1}·(1−trap_{t+1})
        dt_next = torch.zeros_like(DT)
        trap_next = torch.zeros_like(trap)
        if seqlen > 1:
            dt_next[:, :-1] = DT[:, 1:]
            trap_next[:, :-1] = trap[:, 1:]
        scale = DT * trap + dt_next * (1 - trap_next)  # (B, L, nheads)

        gamma = DT * trap                              # (B, L, nheads)

        # --- 旋转角相位 ---
        theta = _angle_dt_cumsum(angles, DT.transpose(1, 2))  # (B, L, nheads, S)

        # --- 逐 head：Q/K 加偏置 → 旋转 → K 缩放 ---
        # B/C 形状 (B, L, ngroups, N)；head h 使用组 g = h // (nheads/ngroups)
        # （与内核 head_idx_qk = pid_head // (nheads // nheads_qk) 一致）。
        heads_per_group = self.nheads // self.num_bc_heads
        group_idx = torch.arange(self.nheads, device=u.device) // heads_per_group
        C_g = C[:, :, group_idx]                    # (B, L, nheads, N)
        B_g = B[:, :, group_idx]
        c_bias = self.C_bias.squeeze(1).unsqueeze(0).unsqueeze(0).to(compute_dtype)
        b_bias = self.B_bias.squeeze(1).unsqueeze(0).unsqueeze(0).to(compute_dtype)
        Q = C_g + c_bias
        K = B_g + b_bias
        Q_rot = _apply_rope(Q, theta)
        K_rot = _apply_rope(K, theta)
        K_scaled = K_rot * scale.unsqueeze(-1)

        # qk_dot（未旋转 Q·K 沿 N 求和）× gamma —— 对应内核 D 路径修正
        qk_dot = (Q * K).sum(-1) * gamma       # (B, L, nheads)

        # --- SISO 顺序递归 ---
        h = torch.zeros(
            batch, self.nheads, self.headdim, self.d_state,
            device=u.device, dtype=compute_dtype,
        )
        decay = torch.exp(ADT.to(compute_dtype))      # (B, L, nheads)
        d_skip = self.D.to(compute_dtype)
        outs = []
        for t in range(seqlen):
            # 与官方内核一致：输出用「当前 token 之前的状态」h_{t-1}（因果和严格排除对角，
            # 对角自贡献由 (D + qk_dot)·V 直连承担，避免重复计入），再更新状态。
            decayed_h = h * decay[:, t].unsqueeze(-1).unsqueeze(-1)
            # y_t = Q̃_t·(e^{ADT_t}·h_{t-1}) + (D + qk_dot_t)·V_t
            y = torch.einsum("bhn,bhpn->bhp", Q_rot[:, t].to(compute_dtype), decayed_h)
            y = y + (d_skip + qk_dot[:, t]).unsqueeze(-1) * x[:, t].to(compute_dtype)
            # z 门控
            y = y * F.silu(z[:, t].to(compute_dtype))
            outs.append(y)
            # h_t = e^{ADT_t}·h_{t-1} + V_t ⊗ K̃_t
            h = decayed_h + torch.einsum(
                "bhp,bhn->bhpn",
                x[:, t].to(compute_dtype), K_scaled[:, t].to(compute_dtype),
            )

        y = torch.stack(outs, dim=1)                   # (B, L, nheads, headdim)
        y = y.reshape(batch, seqlen, self.d_inner).to(dtype)
        if self.is_outproj_norm:
            y = self.norm(y)
        return self.out_proj(y)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, d_state={self.d_state}, expand={self.expand}, "
            f"headdim={self.headdim}, nheads={self.nheads}, "
            f"ngroups={self.ngroups}, rope_fraction={self.rope_fraction}, "
            f"num_rope_angles={self.num_rope_angles}"
        )
