"""四方向 Mamba-3 SISO 扫描封装（mamba_scan）。

将 2D 特征图按四个方向展平为 1D 序列，送入 Mamba-3 SISO 扫描，
再还原为 (B, C, H, W) 并融合（SPEC §3.4.3，T6 闭合为 sum / concat+1×1conv）。

后端切换（SPEC §10 R11）：
- "kernel"：mamba_ssm.modules.mamba3.Mamba3（is_mimo=False，Triton SISO 内核，AutoDL）
- "reference"：本项目纯 PyTorch Mamba3SISOReference（CPU/MPS 可跑，效率较低）
- "auto"：优先 kernel，mamba_ssm 不可用时回退 reference

方向约定（H 行 × W 列，token 数 L=H·W）：
- top_to_bottom：行序 0→H−1，行内列序 0→W−1（raster）
- bottom_to_top：行序 H−1→0
- left_to_right：列序 0→W−1，列内行序 0→H−1（column-major）
- right_to_left：列序 W−1→0
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba3_siso_ref import Mamba3SISOReference

# 方向列表与 flatten/unflatten 统一实现
_DIRECTIONS = ("top_to_bottom", "bottom_to_top", "left_to_right", "right_to_left")

# 扫描层级配置键（不传给 Mamba-3 构造器）
_SCAN_ONLY_KEYS = {"backend", "share_weights", "fusion", "directions"}


def _mamba3_kwargs(mamba_cfg: dict) -> dict:
    """从扁平配置中提取 Mamba-3 构造器超参（过滤扫描层级键）。"""
    return {k: v for k, v in mamba_cfg.items() if k not in _SCAN_ONLY_KEYS}


def flatten_direction(x: torch.Tensor, direction: str) -> torch.Tensor:
    """按方向将 (B, C, H, W) 展平为 (B, L, C)。"""
    if direction == "top_to_bottom":
        return x.reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)
    if direction == "bottom_to_top":
        return x.flip(2).reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)
    if direction == "left_to_right":
        return x.transpose(2, 3).reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)
    if direction == "right_to_left":
        return x.transpose(2, 3).flip(2).reshape(x.shape[0], x.shape[1], -1).transpose(1, 2)
    raise ValueError(f"未知方向: {direction}")


def unflatten_direction(x_flat: torch.Tensor, direction: str, H: int, W: int) -> torch.Tensor:
    """将 (B, L, C) 按方向还原为 (B, C, H, W)。"""
    B, L, C = x_flat.shape
    assert L == H * W, f"L={L} != H*W={H * W}"
    if direction == "top_to_bottom":
        return x_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)
    if direction == "bottom_to_top":
        return x_flat.reshape(B, H, W, C).flip(1).permute(0, 3, 1, 2)
    if direction == "left_to_right":
        return x_flat.reshape(B, W, H, C).permute(0, 3, 2, 1)
    if direction == "right_to_left":
        return x_flat.reshape(B, W, H, C).flip(1).permute(0, 3, 2, 1)
    raise ValueError(f"未知方向: {direction}")


def _ensure_cuda_loaded() -> None:
    """强制加载 torch 的 CUDA 运行库（libtorch_cuda.so）。

    torch 默认惰性加载 CUDA 库；若在未初始化 CUDA 的情况下先导入
    mamba_ssm 的 CUDA 扩展，会报：
        undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_ib
    （即 c10_cuda_check_implementation 未定义）。先触发一次 CUDA 初始化即可消除。
    """
    if torch.cuda.is_available():
        torch.cuda.init()


def _resolve_backend(backend: str) -> str:
    """解析后端：kernel / reference / auto→kernel。"""
    if backend == "reference":
        return "reference"
    try:
        _ensure_cuda_loaded()
        import mamba_ssm.modules.mamba3  # noqa: F401
        return "kernel"
    except ImportError:
        if backend == "kernel":
            raise RuntimeError(
                "后端 'kernel' 需要 mamba_ssm（含 Mamba-3）。"
                "AutoDL 安装见 docs/mamba_setup.md；本机可用 'reference' 后端。"
            )
        return "reference"


def _make_kernel_mamba3(d_model: int, mamba_cfg: dict, device=None, dtype=None):
    """构造官方 Mamba3（is_mimo=False）实例。"""
    _ensure_cuda_loaded()
    from mamba_ssm.modules.mamba3 import Mamba3

    return Mamba3(
        d_model=d_model,
        d_state=mamba_cfg.get("d_state", 32),
        expand=mamba_cfg.get("expand", 2),
        headdim=mamba_cfg.get("headdim", 32),
        ngroups=mamba_cfg.get("ngroups", 1),
        rope_fraction=mamba_cfg.get("rope_fraction", 0.5),
        dt_min=mamba_cfg.get("dt_min", 0.001),
        dt_max=mamba_cfg.get("dt_max", 0.1),
        dt_init_floor=mamba_cfg.get("dt_init_floor", 1e-4),
        A_floor=mamba_cfg.get("A_floor", 1e-4),
        is_outproj_norm=mamba_cfg.get("is_outproj_norm", False),
        is_mimo=False,
        chunk_size=mamba_cfg.get("chunk_size", 64),
        device=device,
        dtype=dtype,
    )


class FourDirectionalMamba3Scan(nn.Module):
    """四方向 Mamba-3 SISO 扫描模块。

    Args:
        d_model: 序列通道数（= 特征图通道 C）
        backend: "auto" / "kernel" / "reference"
        share_weights: 四方向共享同一 Mamba 参数（默认 True，参数高效）
        fusion: "sum"（默认，相加）/ "mean"（平均）/ "concat_conv"（拼接+1×1卷积）
        directions: 使用的方向子集（默认全部四个）
        **mamba_cfg: Mamba-3 超参（d_state/expand/headdim/ngroups/rope_fraction/...）
    """

    def __init__(
        self,
        d_model: int,
        backend: str = "auto",
        share_weights: bool = True,
        fusion: str = "sum",
        directions=("top_to_bottom", "bottom_to_top", "left_to_right", "right_to_left"),
        device=None,
        dtype=None,
        **mamba_cfg,
    ):
        super().__init__()
        assert fusion in ("sum", "mean", "concat_conv"), "fusion ∈ {sum, mean, concat_conv}"
        self.d_model = d_model
        self.backend = _resolve_backend(backend)
        self.share_weights = share_weights
        self.fusion = fusion
        self.directions = tuple(directions)
        self.mamba_cfg = mamba_cfg

        if self.backend == "kernel":
            if self.share_weights:
                self.mamba3 = _make_kernel_mamba3(d_model, _mamba3_kwargs(mamba_cfg), device, dtype)
            else:
                self.mamba3 = nn.ModuleList(
                    [_make_kernel_mamba3(d_model, _mamba3_kwargs(mamba_cfg), device, dtype)
                     for _ in self.directions]
                )
        else:
            if self.share_weights:
                self.mamba3 = Mamba3SISOReference(d_model, device=device, dtype=dtype,
                                                  **_mamba3_kwargs(mamba_cfg))
            else:
                self.mamba3 = nn.ModuleList(
                    [Mamba3SISOReference(d_model, device=device, dtype=dtype,
                                         **_mamba3_kwargs(mamba_cfg))
                     for _ in self.directions]
                )

        if self.fusion == "concat_conv":
            self.fuse_conv = nn.Conv2d(
                d_model * len(self.directions), d_model, kernel_size=1
            )

    def _get_mamba(self, idx: int) -> nn.Module:
        return self.mamba3 if self.share_weights else self.mamba3[idx]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: (B, C, H, W) 掩蔽后的背景先验特征

        Returns:
            F_ssm: (B, C, H, W) 四方向扫描融合结果
        """
        B, C, H, W = x.shape
        assert C == self.d_model, f"输入通道 {C} != d_model {self.d_model}"
        outs = []
        for i, direction in enumerate(self.directions):
            seq = flatten_direction(x, direction)         # (B, L, C)
            out = self._get_mamba(i)(seq)                # (B, L, C)
            outs.append(unflatten_direction(out, direction, H, W))  # (B,C,H,W)

        if self.fusion == "sum":
            fused = torch.stack(outs, dim=0).sum(dim=0)
        elif self.fusion == "mean":
            fused = torch.stack(outs, dim=0).mean(dim=0)
        else:  # concat_conv
            fused = self.fuse_conv(torch.cat(outs, dim=1))
        return fused

    def extra_repr(self) -> str:
        return (
            f"backend={self.backend}, share_weights={self.share_weights}, "
            f"fusion={self.fusion}, directions={self.directions}"
        )
