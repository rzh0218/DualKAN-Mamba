"""NUAA-SIRST cumulative ablation. Each new row is trained from scratch."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.nuaa_ablation_depth4_tau005 import run as original
from experiments.nuaa_sensitivity_20261202.run import check_data

LABELS = {
    "P0": "单目标分支 MLP",
    "P1": "+ 背景 MLP 与重建、稀疏监督",
    "P2": "+ 逐像素比值读出",
    "P3": "+ 目标小波 KAN",
    "P4": "+ 背景高斯 KAN",
    "P5": "+ 四向均值 Mamba-3",
    "P6": "+ 自适应高斯平滑",
    "P7": "+ 解耦损失（完整模型）",
}
REUSE = {}  # No historical results bundled. Train all groups locally.


def configs(data, output):
    base = dict(original.configurations(data, output))
    for i, group in enumerate(LABELS):
        cfg = copy.deepcopy(base["A0"])
        cfg["ablation"]["group"] = group
        model, loss = cfg["model"], cfg["loss"]
        bg = model["bg_branch"]
        if i < 7:
            loss["lambda_decouple"] = 0.0
        if i < 6:
            bg["mamba"]["omit_smoothing"] = True
        if i < 5:
            bg["mixer"] = "identity"
        if i < 4:
            bg["block_type"] = "token_mlp"
        if i < 3:
            model["target_branch"]["block_type"] = "token_mlp"
        if i < 2:
            model["head"]["diff_mode"] = "target_only"
        if i == 0:
            bg["type"] = "none"
            loss.update(lambda_rec=0.0, lambda_sparse=0.0)
        path = output / group / "test_selection.json"
    if not path.exists():
        return None
    data = read(path)
    history = data["history"]
    if [r["epoch"] for r in history] != list(range(100, 201)):
        if group in REUSE:
            raise ValueError("Incomplete archived history")
        return None
    best = data["top_checkpoints"][0].copy()
    peak = max(history, key=lambda row: row["iou"])
    if data["metric_label"] != "test_set_selection" or any(
            peak[k] != best[k] for k in ("epoch", "iou", "niou", "pd", "f1")):
        raise ValueError(f"Inconsistent selection for {group}")
    if not (path.parent / "checkpoints" / best["checkpoint"]).is_file():
        raise FileNotFoundError(best["checkpoint"])
    return dict(best=best, parameters=data["parameters"], epoch200=history[-1]["iou"],
                last20=statistics.mean(r["iou"] for r in history[-20:]))


def report(output):
    print("测试集选模，IoU、nIoU、Pd、F1 以 % 计，Δ 为相邻行峰值差（百分点），Fa 按式（22）以 ×10⁻⁶ 计。")
    print("|组|新增设计|来源|峰值轮次|IoU|Δ|nIoU|Pd|F1|Fa|参数 M|IoU@200|末20轮平均 IoU|")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    previous = None
    for g, label in LABELS.items():
        row = result(g, output)
        if row is None:
            print(f"|{g}|{label}|待完成|" + "—|" * 10)
            previous = None
            continue
        b = row["best"]
        delta = "—" if previous is None else f"{100 * (b['iou'] - previous):+.2f}"
        print(f"|{g}|{label}|{REUSE.get(g, '新训')}|{b['epoch']}|{100*b['iou']:.2f}|{delta}|"
              f"{100*b['niou']:.2f}|{100*b['pd']:.2f}|{100*b['f1']:.2f}|{b['fa_centroid']:.2f}|"
              f"{row['parameters']/1e6:.3f}|{row['epoch200']*100:.2f}|{row['last20']*100:.2f}|")
        previous = b["iou"]


def smoke(all_cfg, device):
    import torch
    from src.models.dual_kan import DualKANDetector
    from src.losses.build import build_loss
    from src.metrics.fast import FastMetricsCalculator
    from src.utils.misc import set_seed
    torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No training started.")
    for i, (g, cfg) in enumerate(copy.deepcopy(all_cfg).items()):
        set_seed(42)
        if device == "cpu":
            cfg["model"]["bg_branch"]["mamba"]["backend"] = "reference"
        model = DualKANDetector(cfg).to(device).train()
        bg = model.bg_branch
        assert (bg is not None) == (i >= 1)
        if bg is not None:
            assert (bg.mamba is not None) == (i >= 5)
            assert (bg.sigma_map is not None and bg.smooth_enabled) == (i >= 6)
        assert model.diff_mode == ("target_only" if i < 2 else "ratio")
        size = 128 if device == "cpu" else 512
        x = torch.rand(2, 1, size, size, device=device)
        mask = torch.zeros_like(x)
        mask[:, :, 20:25, 16:21] = 1
        y = model(x)
        assert y["pred"].shape == mask.shape and (y["B"] is None) == (i == 0)
        loss = build_loss(cfg)(y, {"image": x, "mask": mask}, stage=3)
        assert torch.isfinite(loss["loss"])
        loss["loss"].backward()
        for name, param in model.named_parameters():
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise RuntimeError(f"{g}: missing/nonfinite gradient: {name}")
        if i == 0:
            assert all(not loss[k].item() for k in ("loss_rec", "loss_sparse", "loss_decouple"))
        print(g, LABELS[g], sum(p.numel() for p in model.parameters()), "OK", flush=True)
    # One matched pixel and one distinct false alarm of the same area.
    truth = torch.zeros(1, 1, 10, 10)
    truth[0, 0, 1, 1] = 1
    pred = truth.clone()
    pred[0, 0, 4, 1] = 1
    calc = FastMetricsCalculator(all_cfg["P0"])
    calc.update(pred, truth)
    scores = calc.compute()
    assert scores["fa_centroid"] == 10000 and scores["fa_spkan"] == 0
    assert scores["tp"] == scores["fp"] == 1 and scores["iou"] == .5
    print("Forward/backward only. No optimizer updates.", device)


def queue(args, all_cfg):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [g for g in all_cfg if g not in REUSE and result(g, output) is None]
        if pending:
            subprocess.run([sys.executable, __file__, "smoke", "--device", "cuda",
                            "--data-root", str(args.data_root)], check=True)
        for g in pending:
            directory = output / g
            if directory.exists():
                import time
                directory.rename(output / f"{g}.partial.{time.time_ns()}")
            print("START", g, flush=True)
            with (output / f"{g}.log").open("a") as log:
                subprocess.run([sys.executable, "-u", __file__, "worker", "--group", g,
                                "--data-root", str(args.data_root), "--output", str(output)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            if result(g, output) is None:
                raise RuntimeError(f"{g} exited without 101 test records")
            print("DONE", g, flush=True)
        report(output)
        print("COMPLETED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "smoke", "train", "report", "worker"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--group", choices=[g for g in LABELS if g not in REUSE])
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".." / "datasets" / "NUAA-SIRST")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    if args.mode == "report":
        return report(args.output)
    all_cfg = dict(configs(args.data_root, args.output))
    check_data(all_cfg["P0"])
    for g in REUSE:
        result(g, args.output)
    if args.mode == "worker":
        if not args.group:
            parser.error("worker requires --group")
        return original.train_group(args.group, all_cfg[args.group])
    if args.group:
        parser.error("--group is only for the internal worker")
    if args.mode == "smoke":
        return smoke(all_cfg, args.device)
    if args.mode == "check":
        print("NUAA 213/214, seed 42, 200 epochs, test 100–200. P6 and P7 are trained locally.")
        report(args.output)
        return
    queue(args, all_cfg)


if __name__ == "__main__":
    main()
