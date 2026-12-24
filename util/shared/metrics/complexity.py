"""模型复杂度指标：参数量、FLOPs、FPS。

- 参数量：可训练参数总数（M）
- FLOPs：浮点运算量（G），用 thop 计算
- FPS：推理速度（帧/秒），batch=1，warmup 后平均
"""
import time
import torch
import torch.nn as nn

try:
    from thop import profile as thop_profile
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False


def count_parameters(model: nn.Module) -> dict:
    """统计模型参数量。

    Args:
        model: 模型

    Returns:
        dict: {"total": 总参数, "trainable": 可训练参数, "total_M": ..., "trainable_M": ...}
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "total_M": total / 1e6,
        "trainable_M": trainable / 1e6,
    }


def compute_flops(model: nn.Module, input_size: tuple = (1, 1, 256, 256), device: str = "cpu") -> dict:
    """计算模型 FLOPs。

    Args:
        model: 模型
        input_size: 输入尺寸 (B,C,H,W)
        device: 设备

    Returns:
        dict: {"flops": FLOPs, "flops_G": GFLOPs, "params": 参数数}
    """
    if not THOP_AVAILABLE:
        return {"flops": -1, "flops_G": -1, "params": -1, "note": "thop not installed"}

    model.eval()
    model.to(device)
    dummy_input = torch.randn(*input_size).to(device)

    try:
        flops, params = thop_profile(model, inputs=(dummy_input,), verbose=False)
        return {
            "flops": flops,
            "flops_G": flops / 1e9,
            "params": params,
            "params_M": params / 1e6,
        }
    except Exception as e:
        return {"flops": -1, "flops_G": -1, "params": -1, "error": str(e)}


def compute_fps(
    model: nn.Module,
    input_size: tuple = (1, 1, 256, 256),
    device: str = "cpu",
    warmup: int = 10,
    num_iters: int = 100,
) -> dict:
    """计算模型推理速度 FPS。

    Args:
        model: 模型
        input_size: 输入尺寸 (B,C,H,W)，batch=1
        device: 设备
        warmup: warmup 迭代数
        num_iters: 测试迭代数

    Returns:
        dict: {"fps": FPS, "latency_ms": 单帧延迟(ms), "device": ...}
    """
    model.eval()
    model.to(device)
    dummy_input = torch.randn(*input_size).to(device)

    # GPU 同步
    if device == "cuda":
        torch.cuda.synchronize()

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
        if device == "cuda":
            torch.cuda.synchronize()

        # 计时
        start_time = time.time()
        for _ in range(num_iters):
            _ = model(dummy_input)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - start_time

    fps = num_iters / elapsed
    latency_ms = elapsed / num_iters * 1000

    return {
        "fps": fps,
        "latency_ms": latency_ms,
        "device": device,
        "num_iters": num_iters,
    }


def compute_complexity(
    model: nn.Module,
    input_size: tuple = (1, 1, 256, 256),
    device: str = "cpu",
) -> dict:
    """计算模型全部复杂度指标。

    Args:
        model: 模型
        input_size: 输入尺寸
        device: 设备

    Returns:
        dict: 参数量 + FLOPs + FPS
    """
    params = count_parameters(model)
    flops = compute_flops(model, input_size, device)
    fps = compute_fps(model, input_size, device)

    return {
        "parameters": params,
        "flops": flops,
        "fps": fps,
    }
