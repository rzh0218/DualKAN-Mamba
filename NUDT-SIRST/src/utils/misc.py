"""通用工具函数：随机种子、设备、checkpoint、配置加载等。"""

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "cuda") -> torch.device:
    """获取计算设备。"""
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_str)


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件。"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def save_config(cfg: dict, save_path: str) -> None:
    """保存配置到 YAML 文件。"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)


def save_checkpoint(state: dict, save_path: str, is_best: bool = False) -> None:
    """保存模型 checkpoint。

    Args:
        state: 包含 model_state_dict, optimizer_state_dict, epoch, stage 等
        save_path: 保存路径
        is_best: 是否为最佳模型，若是则额外复制为 best_model.pth
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(state, save_path)
    if is_best:
        best_path = os.path.join(os.path.dirname(save_path), "best_model.pth")
        shutil.copyfile(save_path, best_path)


def load_checkpoint(ckpt_path: str, device: torch.device = None) -> dict:
    """加载模型 checkpoint。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    return state


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_output_dirs(output_dir: str, exp_name: str = "default") -> dict:
    """创建实验输出目录结构。

    Returns:
        包含各子目录路径的 dict
    """
    exp_dir = os.path.join(output_dir, exp_name)
    dirs = {
        "exp": exp_dir,
        "checkpoints": os.path.join(exp_dir, "checkpoints"),
        "logs": os.path.join(exp_dir, "logs"),
        "visualizations": os.path.join(exp_dir, "visualizations"),
        "config": os.path.join(exp_dir, "config"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """将 tensor 转为 numpy（自动处理 device 和 detach）。"""
    return t.detach().cpu().numpy()
