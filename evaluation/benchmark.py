"""Validate the NUAA-SIRST A0 checkpoint and benchmark its FP32 inference."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
from torch import nn


def gpu_query(fields):
    return subprocess.check_output(
        ["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True
    ).strip()


def require_idle_gpu():
    pids = gpu_query("--query-compute-apps=pid").splitlines()
    foreign = [int(pid) for pid in pids if pid.isdecimal() and int(pid) != os.getpid()]
    if foreign:
        raise RuntimeError(f"GPU is in use by other compute processes: {foreign}")


def counted_layers(model, inputs):
    counts = {"conv": 0, "transposed_conv": 0, "linear": 0}

    def conv(layer, args, output):
        counts["conv"] += output.numel() * (layer.weight.numel() // layer.out_channels)

    def transposed(layer, args, output):
        counts["transposed_conv"] += (
            args[0].numel() * (layer.weight.numel() // layer.in_channels)
        )

    def linear(layer, args, output):
        counts["linear"] += output.numel() * layer.in_features

    handles = []
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            handles.append(layer.register_forward_hook(conv))
        elif isinstance(layer, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            handles.append(layer.register_forward_hook(transposed))
        elif isinstance(layer, nn.Linear):
            handles.append(layer.register_forward_hook(linear))

    try:
        result = model(inputs)["pred"]
        if result.shape != (1, 1, 512, 512) or not torch.isfinite(result).all().item():
            raise RuntimeError("Unexpected prediction for the A0 checkpoint.")
    finally:
        for handle in handles:
            handle.remove()
    return counts


def cuda_event_samples(model, inputs):
    warmup = 10
    iterations = 100
    for _ in range(warmup):
        model(inputs)["pred"]
    torch.cuda.synchronize()

    elapsed = []
    for _ in range(iterations):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        model(inputs)["pred"]
        end.record()
        torch.cuda.synchronize()
        elapsed.append(begin.elapsed_time(end))
    return {"warmup": warmup, "iterations": iterations, "elapsed_ms": elapsed,
            "latency_median_ms": median(elapsed), "fps": 1000 / median(elapsed)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Frozen A0 source tree with a src directory")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts-only", action="store_true", help="Use the CPU reference backend for MAC counting")
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo.resolve()))
    from src.models.dual_kan import DualKANDetector

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.counts_only:
        device = torch.device("cpu")
        driver = None
    else:
        if not torch.cuda.is_available() or "RTX 4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Paper protocol requires an NVIDIA GeForce RTX 4090.")
        require_idle_gpu()
        device = torch.device("cuda")
        driver = gpu_query("--query-gpu=driver_version")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = deepcopy(saved["cfg"])
    stats = saved["test_metrics"]
    assert cfg["ablation"]["group"] == "A0"
    assert cfg["ablation"]["dataset"] == "sirst"
    assert cfg["data"]["img_size"] == 512 and cfg["model"]["in_channels"] == 1
    assert cfg["model"]["kan"]["depth"] == 4
    assert cfg["model"]["bg_branch"]["mamba"]["fusion"] == "mean"
    assert abs(stats["iou"] - 0.7759957701797674) < 1e-12
    assert stats["epoch"] == saved["epoch"] + 1 == 168

    mamba = cfg["model"]["bg_branch"]["mamba"]
    original_backend = mamba["backend"]
    assert original_backend == "kernel"
    if args.counts_only:
        mamba["backend"] = "reference"
    model = DualKANDetector(cfg)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model = model.float().eval().to(device)
    params = sum(p.numel() for p in model.parameters())
    assert params == 3853362
    inputs = torch.zeros(1, 1, 512, 512, device=device)
    counts = counted_layers(model, inputs)
    record = {
        "method": "Ours", "experiment": "A0", "dataset": "NUAA-SIRST",
        "epoch": stats["epoch"], "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_test_iou": stats["iou"], "model_parameters": params,
        "input_shape": list(inputs.shape), "precision": str(inputs.dtype),
        "device": "CPU reference" if args.counts_only else torch.cuda.get_device_name(),
        "mamba_backend": mamba["backend"], "driver": driver, "torch_version": str(torch.__version__),
        "macs_by_type": counts, "gmacs": sum(counts.values()) / 1e9,
    }
    if not args.counts_only:
        record.update(cuda_event_samples(model, inputs))
        require_idle_gpu()
        record.update(
            timing="model forward to GPU probability; per-frame CUDA Events",
            deterministic_cudnn=True,
            cudnn_benchmark=False,
            tf32=False,
            cudnn_version=torch.backends.cudnn.version(),
        )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
