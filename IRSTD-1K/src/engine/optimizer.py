"""优化器与学习率调度器构建。

分组学习率（对应 SPEC §5.5）：
- 共享编码器：1e-4
- 目标分支（Wav-KAN）：1e-4
- 背景分支（Gaussian-KAN）：5e-4
- Mamba 模块：5e-4（M7后启用，5epoch warmup + 余弦衰减）

学习率调度：
- 默认分组余弦衰减（GroupedCosineScheduler，每组可独立设置 lr 下限）
- Mamba 模块：5 epoch 线性 warmup 后余弦衰减（M7后启用）
"""
import math
from typing import List, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW


def build_param_groups(model: nn.Module, cfg: dict) -> List[Dict]:
    """构建分组参数列表。

    按模块名称分组：encoder / target_branch / bg_branch / mamba。

    Args:
        model: 模型
        cfg: 配置 dict

    Returns:
        param_groups: 优化器参数组列表
    """
    train_cfg = cfg["train"]
    lr_encoder = train_cfg["stage1"]["lr_encoder"]
    lr_target = train_cfg["stage1"]["lr_target"]
    lr_bg = train_cfg["stage1"]["lr_bg"]

    groups = {
        "encoder": {"params": [], "lr": lr_encoder, "name": "encoder"},
        "target": {"params": [], "lr": lr_target, "name": "target_branch"},
        "bg": {"params": [], "lr": lr_bg, "name": "bg_branch"},
        "mamba": {"params": [], "lr": lr_bg, "name": "mamba"},
        "other": {"params": [], "lr": lr_encoder, "name": "other"},
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "encoder" in name:
            groups["encoder"]["params"].append(param)
        elif "target_branch" in name:
            groups["target"]["params"].append(param)
        elif "mamba" in name.lower():
            groups["mamba"]["params"].append(param)
        elif "bg_branch" in name:
            groups["bg"]["params"].append(param)
        else:
            groups["other"]["params"].append(param)

    # 过滤空组
    param_groups = [g for g in groups.values() if len(g["params"]) > 0]
    return param_groups


def build_optimizer(model: nn.Module, cfg: dict) -> AdamW:
    """构建 AdamW 优化器（分组学习率）。

    Args:
        model: 模型
        cfg: 配置 dict

    Returns:
        optimizer: AdamW 优化器
    """
    param_groups = build_param_groups(model, cfg)
    weight_decay = cfg["train"].get("weight_decay", 0.01)

    optimizer = AdamW(param_groups, weight_decay=weight_decay)
    return optimizer


def build_scheduler(optimizer: AdamW, cfg: dict, total_epochs: int):
    """构建学习率调度器（分组余弦，支持每组独立 lr 下限）。

    默认全参数组余弦衰减到全局 `train.lr_min`；可为特定参数组单独设置下限
    （`train.lr_min_encoder` / `train.lr_min_target` / `train.lr_min_bg` /
    `train.lr_min_mamba`，缺省回退到全局 lr_min）。例如调高目标分支下限，
    避免 Stage3 末期目标分支 lr 衰减到 1e-6 后"学不动"、被背景分支压制。

    Args:
        optimizer: 优化器
        cfg: 配置 dict
        total_epochs: 总训练 epoch 数

    Returns:
        scheduler: 学习率调度器（或 None）
    """
    use_cosine = cfg["train"].get("cosine_schedule", True)
    if not use_cosine:
        return None

    lr_min = cfg["train"].get("lr_min", 1e-6)
    floor_map = {
        "encoder": cfg["train"].get("lr_min_encoder", lr_min),
        "target_branch": cfg["train"].get("lr_min_target", lr_min),
        "bg_branch": cfg["train"].get("lr_min_bg", lr_min),
        "mamba": cfg["train"].get("lr_min_mamba", lr_min),
        "other": lr_min,
    }
    scheduler = GroupedCosineScheduler(
        optimizer, total_epochs=total_epochs, floor_map=floor_map, default_min=lr_min
    )
    return scheduler


def get_lr_dict(optimizer) -> Dict[str, float]:
    """获取各参数组的当前学习率。

    Returns:
        dict: {group_name: lr}
    """
    lr_dict = {}
    for group in optimizer.param_groups:
        name = group.get("name", "unknown")
        lr_dict[name] = group["lr"]
    return lr_dict


class GroupedCosineScheduler:
    """分组余弦衰减调度器（M9 tune2 启用）。

    行为与 CosineAnnealingLR 一致（前 T_max 个 epoch 余弦衰减到下限），
    但每个参数组可独立设置 lr 下限（floor_map），用于解决
    "Stage3 末期目标分支 lr 衰减过低、学不动、被高 lr 背景分支压制"的问题。
    """

    def __init__(
        self,
        optimizer,
        total_epochs: int,
        floor_map: Optional[Dict[str, float]] = None,
        default_min: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.total_epochs = max(1, int(total_epochs))
        self.default_min = float(default_min)
        self.floor_map = dict(floor_map or {})
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.min_lrs = [
            float(self.floor_map.get(g.get("name"), self.default_min))
            for g in optimizer.param_groups
        ]
        self.last_epoch = 0

    def step(self):
        """每个 epoch 调用一次：按余弦曲线更新各参数组 lr。"""
        self.last_epoch += 1
        progress = min(1.0, self.last_epoch / self.total_epochs)
        cos_val = 0.5 * (1 + math.cos(math.pi * progress))
        for group, base_lr, min_lr in zip(
            self.optimizer.param_groups, self.base_lrs, self.min_lrs
        ):
            group["lr"] = min_lr + (base_lr - min_lr) * cos_val

    def get_last_lr(self) -> List[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "last_epoch": self.last_epoch,
            "base_lrs": self.base_lrs,
            "min_lrs": self.min_lrs,
            "default_min": self.default_min,
            "floor_map": self.floor_map,
            "total_epochs": self.total_epochs,
        }

    def load_state_dict(self, state: dict):
        self.last_epoch = state["last_epoch"]
        self.base_lrs = list(state["base_lrs"])
        self.min_lrs = list(state["min_lrs"])
        self.default_min = state["default_min"]
        self.floor_map = dict(state.get("floor_map", {}))
        self.total_epochs = state["total_epochs"]


class MambaWarmupScheduler:
    """Mamba 模块学习率 warmup 调度器（M7后启用）。

    前 warmup_epochs 个 epoch 线性 warmup，之后余弦衰减。
    MVP 阶段无 Mamba，此类预留接口。
    """

    def __init__(self, optimizer, mamba_group_name: str = "mamba",
                 warmup_epochs: int = 5, total_epochs: int = 120,
                 base_lr: float = 5e-4, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.mamba_group_name = mamba_group_name
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.last_epoch = 0

    def step(self, epoch: int = None):
        """更新学习率。"""
        if epoch is not None:
            self.last_epoch = epoch
        else:
            self.last_epoch += 1

        if self.last_epoch < self.warmup_epochs:
            # 线性 warmup
            lr = self.base_lr * (self.last_epoch + 1) / self.warmup_epochs
        else:
            # 余弦衰减
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

        for group in self.optimizer.param_groups:
            if group.get("name") == self.mamba_group_name:
                group["lr"] = lr

    def get_lr(self) -> float:
        for group in self.optimizer.param_groups:
            if group.get("name") == self.mamba_group_name:
                return group["lr"]
        return 0.0
