"""Evaluate one dataset and checkpoint per process, using the matching inference protocol."""
import argparse
import json
from pathlib import Path
import sys

import torch

from tempfile import TemporaryDirectory

from util.project import ROOT, WEIGHTS, prepare


def main(legacy=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if legacy:
        parser.add_argument("dataset", choices=WEIGHTS)
        parser.add_argument("checkpoint", type=Path)
    else:
        parser.add_argument("--dataset", choices=WEIGHTS, default="NUAA-SIRST")
        parser.add_argument("--checkpoint", type=Path, help="Override the bundled state dict")
    parser.add_argument("--save-dir", type=Path, help="New directory for binary prediction masks")
    parser.add_argument("--limit", type=int, help="Evaluate the first N test images as a smoke test")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--check-only", action="store_true",
                        help="Check split hashes and load weights on the CPU without images.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.checkpoint = args.checkpoint or ROOT / "weights" / WEIGHTS[args.dataset]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / args.dataset
        cfg = prepare(args.dataset, folder, args.data_root)
        sys.path.insert(0, str(folder))
        evaluate(args, cfg)


def evaluate(args, cfg):
    if args.limit:
        cfg["data"]["limit"] = args.limit
    if args.check_only or args.device == "cpu":
        cfg["model"]["bg_branch"]["mamba"]["backend"] = "reference"
    if args.dataset == "NUAA-SIRST":
        from src.models.dual_kan import DualKANDetector
        model = DualKANDetector(cfg)
    else:
        from variants import build_variant
        model, _ = build_variant(cfg)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("model_state_dict", saved)
    model.set_force_T_zero(False)
    model.set_saliency_alpha_value(0.0)
    fusion = args.dataset == "NUDT-SIRST" and "rim.head.0.weight" in state
    if fusion:
        from src.models.nudt_fusion import DenseFusion, RimRefiner, predict_mask
        model = DenseFusion(RimRefiner(model))
    model.load_state_dict(state, strict=True)
    if args.check_only:
        print(f"{args.dataset}: split hashes, disjoint IDs and strict weight loading passed.")
        return

    from src.data.build import build_dataset
    from src.metrics.fast import FastMetricsCalculator
    from evaluation.spkan_fa import SPKANFalseAlarm, gt_centroids

    model.float().eval().to(args.device)
    loader = torch.utils.data.DataLoader(build_dataset(cfg, "test"), batch_size=1, shuffle=False)
    if args.save_dir:
        from PIL import Image
        args.save_dir.mkdir(parents=True, exist_ok=False)
    metrics = FastMetricsCalculator(cfg)
    alarm = SPKANFalseAlarm()
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(args.device)
            if fusion:
                prediction = predict_mask(model, image)
            else:
                prediction = model(image)["pred"].float().cpu()
            if not torch.isfinite(prediction).all():
                raise ValueError("Non-finite prediction")
            mask = batch["mask"]
            metrics.update(prediction, mask)
            binary = (prediction[0, 0] > cfg["eval"]["threshold"]).numpy()
            alarm.update(binary, gt_centroids((mask[0, 0] > 0.5).numpy()))
            if args.save_dir:
                Image.fromarray(binary.astype("uint8") * 255).save(args.save_dir / (batch["name"][0] + ".png"))
    stats = metrics.compute()
    report = {key: stats[key] for key in ("iou", "niou", "pd", "f1")}
    report.update(dataset=args.dataset, images=len(loader.dataset), views=8 if fusion else 1,
                  split="smoke-test" if args.limit else "test",
                  fa_per_million_pixels=alarm.result()["fa"])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
