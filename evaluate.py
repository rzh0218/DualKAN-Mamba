"""Evaluate one dataset and checkpoint per process, with one forward pass per image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parent
CONFIGS = {"NUAA-SIRST": "configs/A0.yaml", "NUDT-SIRST": "config.yaml",
           "IRSTD-1K": "config.yaml"}


def check_split(cfg):
    directory = Path(cfg["data"]["idx_dir"])
    manifest = cfg["ablation"]["split_manifest"]["splits"]
    seen = set()
    for name in ("train", "test"):
        raw = (directory / f"{name}.txt").read_bytes()
        names = raw.decode().split()
        expected = manifest[name]
        if (len(names) != len(set(names)) or seen.intersection(names)
                or len(names) != expected["count"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]):
            raise ValueError(f"Unexpected or overlapping split in {directory}")
        seen.update(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=CONFIGS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--check-only", action="store_true",
                        help="Check split hashes and load weights on the CPU without images.")
    args = parser.parse_args()
    folder = ROOT / args.dataset
    sys.path.insert(0, str(folder))
    cfg = yaml.safe_load((folder / CONFIGS[args.dataset]).read_text())
    cfg["data"]["idx_dir"] = str(folder / cfg["data"]["idx_dir"])
    cfg["data"]["data_root"] = str(args.data_root or ROOT / "datasets" / args.dataset)
    check_split(cfg)
    if args.check_only or args.device == "cpu":
        cfg["model"]["bg_branch"]["mamba"]["backend"] = "reference"
    if args.dataset == "NUAA-SIRST":
        from src.models.dual_kan import DualKANDetector
        model = DualKANDetector(cfg)
    else:
        from variants import build_variant
        model, _ = build_variant(cfg)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved.get("model_state_dict", saved), strict=True)
    if args.check_only:
        print(f"{args.dataset}: split hashes, disjoint IDs and strict weight loading passed.")
        return

    from src.data.build import build_dataset
    from src.metrics.fast import FastMetricsCalculator
    from evaluation.spkan_fa import SPKANFalseAlarm, gt_centroids

    model.set_force_T_zero(False)
    model.set_saliency_alpha_value(0.0)
    model.float().eval().to(args.device)
    loader = torch.utils.data.DataLoader(build_dataset(cfg, "test"), batch_size=1, shuffle=False)
    metrics = FastMetricsCalculator(cfg)
    alarm = SPKANFalseAlarm()
    with torch.inference_mode():
        for batch in loader:
            prediction = model(batch["image"].to(args.device))["pred"].float().cpu()
            if not torch.isfinite(prediction).all():
                raise ValueError("Non-finite prediction")
            mask = batch["mask"]
            metrics.update(prediction, mask)
            alarm.update((prediction[0, 0] > cfg["eval"]["threshold"]).numpy(),
                         gt_centroids((mask[0, 0] > 0.5).numpy()))
    stats = metrics.compute()
    report = {key: stats[key] for key in ("iou", "niou", "pd", "f1")}
    report.update(dataset=args.dataset, images=len(loader.dataset), views=1,
                  fa_per_million_pixels=alarm.result()["fa"])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
