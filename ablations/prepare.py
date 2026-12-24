"""Materialize a NUAA ablation without modifying the baseline."""
import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from util.project import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["kan_controls", "direct_sigmoid", "progressive"])
    parser.add_argument("destination", type=Path, help="New directory for this ablation")
    args = parser.parse_args()
    ignore = shutil.ignore_patterns("runs", "controls_runs", "outputs", "__pycache__", ".*")
    prepare("NUAA-SIRST", args.destination)
    shutil.copytree(HERE / args.variant, args.destination, dirs_exist_ok=True, ignore=ignore)
    print(args.destination.resolve())


if __name__ == "__main__":
    main()
