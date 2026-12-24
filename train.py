"""Train DualKAN-Mamba with the original schedule for one dataset."""
import argparse
from pathlib import Path
import subprocess
import sys

from util.project import ROOT, SPLITS, configuration, prepare


def commands(dataset, data_root, group):
    if dataset == "NUAA-SIRST":
        yield ["experiments/nuaa_ablation_depth4_tau005/run.py", "train",
               "--group", group, "--data-root", str(data_root)]
    elif dataset == "NUDT-SIRST":
        yield ["suite.py", "--mode", "run"]
        for epoch in (328, 350, 500, 600):
            yield [f"continue{epoch}.py"]
    else:
        yield ["irstd_train.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPLITS, default="NUAA-SIRST")
    parser.add_argument("--data-root", type=Path, help="Folder containing images and masks")
    parser.add_argument("--output", type=Path, help="New run directory (default: outputs/DATASET)")
    parser.add_argument("--group", choices=[f"A{i}" for i in range(10)], default="A0",
                        help="NUAA ablation group (default: full model A0)")
    parser.add_argument("--check-only", action="store_true", help="Verify split IDs and all input paths")
    parser.add_argument("--prepare-only", action="store_true", help="Create the run folder without training")
    args = parser.parse_args()
    if args.dataset != "NUAA-SIRST" and args.group != "A0":
        parser.error("Ablations require NUAA-SIRST")
    if args.check_only:
        configuration(args.dataset, args.data_root, check_files=True)
        print(f"{args.dataset}: split hashes, disjoint IDs, image and mask paths verified.")
        return
    folder = (args.output or ROOT / "outputs" / args.dataset).resolve()
    if folder.exists():
        parser.error(f"Choose a new --output to preserve existing files in {folder}")
    cfg = prepare(args.dataset, folder, args.data_root, check_files=True)
    print(f"Run directory: {folder}", flush=True)
    for command in commands(args.dataset, cfg["data"]["data_root"], args.group):
        print([sys.executable, *command], flush=True)
        if not args.prepare_only:
            subprocess.run([sys.executable, *command], cwd=folder, check=True)


if __name__ == "__main__":
    main()
