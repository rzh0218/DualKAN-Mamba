"""Configure, train, or summarize the NUAA-SIRST depth-4, tau-0.05 ablations."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPERIMENTS = HERE.parent
REFERENCE = EXPERIMENTS / "nuaa_depth4_tau005_300_20261202" / "configuration.json"
START_EPOCH = 100
END_EPOCH = 200
GROUPS = {
    "A0": ("完整模型", {}),
    "A1": ("目标 KAN → MLP", {"model.target_branch.block_type": "token_mlp"}),
    "A2": ("背景 KAN → MLP", {"model.bg_branch.block_type": "token_mlp"}),
    "A3": ("双 KAN → MLP", {
        "model.target_branch.block_type": "token_mlp",
        "model.bg_branch.block_type": "token_mlp",
    }),
    "A4": ("去掉 Mamba", {"model.bg_branch.mixer": "identity"}),
    "A5": ("Mamba → 3×3 卷积块", {"model.bg_branch.mixer": "conv3x3"}),
    "A6": ("单向扫描", {"model.bg_branch.mamba.scan_directions": 1}),
    "A7": ("双向扫描", {"model.bg_branch.mamba.scan_directions": 2}),
    "A8": ("Mamba → 自注意力", {"model.bg_branch.mixer": "self_attention"}),
    "A9": ("关闭解耦损失", {"loss.lambda_decouple": 0.0}),
}
CONTROL_GROUPS = {
    "K1": ("高斯目标 / 高斯背景", {"model.target_branch.block_type": "gaussian_kan"}),
    "K2": ("小波目标 / 小波背景", {"model.bg_branch.block_type": "wav_kan"}),
    "K3": ("高斯目标 / 小波背景", {
        "model.target_branch.block_type": "gaussian_kan",
        "model.bg_branch.block_type": "wav_kan",
    }),
    "R1": ("仅目标读出 T", {"model.head.diff_mode": "target_only"}),
    "R2": ("目标减背景 [T−B]₊", {"model.head.diff_mode": "positive_subtract"}),
    "R3": ("图像减背景 [I−B]₊", {"model.head.diff_mode": "positive_iminusb"}),
    "R4": ("全图均值背景比值 T/(mean(B)+ε)", {"model.head.diff_mode": "global_ratio"}),
    "R5": ("直接 Sigmoid 读出", {
        "model.head.diff_mode": "target_logit",
        "model.head.prob_mode": "sigmoid",
        "eval.paper_fa": True,
        "train.training_metrics": True,
        "train.fast_training_metrics": True,
    }),
}


def configurations(data_root, output, groups=GROUPS):
    base = json.loads(REFERENCE.read_text())
    base["data"].update(data_root=str(data_root), train_drop_last=False,
                        idx_dir=str(EXPERIMENTS / "nuaa_sensitivity_20261202" / "splits"))
    base["project"].update(name=HERE.name, output_dir=str(output))
    base["model"]["bg_branch"]["mamba"]["fusion"] = "mean"
    train = base["train"]
    train["stage3"]["epochs"] = END_EPOCH
    train.update(eval_on_test_from_epoch=START_EPOCH, training_metrics=False, test_top_k=3)
    base["eval"]["gpu_pixel_metrics"] = True
    base["ablation"]["training_protocol"] = "single_stage_joint200_from_scratch"
    for group, (_, changes) in groups.items():
        cfg = copy.deepcopy(base)
        cfg["ablation"]["group"] = group
        for path, value in changes.items():
            *parents, key = path.split(".")
            section = cfg
            for parent in parents:
                section = section[parent]
            section[key] = value
        yield group, cfg


def train_group(group, cfg):
    import torch

    from src.data.build import build_dataloader
    from src.engine.trainer import ThreeStageTrainer
    from src.losses.build import build_loss
    from src.models.dual_kan import DualKANDetector
    from src.utils.misc import set_seed

    # Import only the schedule. The previous worker imports a frozen source snapshot.
    sys.path.append(str(EXPERIMENTS / "s2_crossdataset300_20261112"))
    from schedules import AllGroupWarmupCosine

    if not torch.cuda.is_available():
        raise RuntimeError("NUAA-SIRST ablation requires CUDA")

    class JointTrainer(ThreeStageTrainer):
        def _build_mamba_warmup(self, total_epochs=None):
            # The joint scheduler already covers the Mamba parameter group.
            return None

        def _set_stage(self, stage):
            super()._set_stage(stage)
            warmup = self.cfg["train"]["all_group_warmup"]
            self.scheduler = AllGroupWarmupCosine(
                self.optimizer, self.cfg["train"], END_EPOCH,
                warmup["epochs"], warmup["start_factor"],
            )

        def _train_one_epoch(self, epoch, stage):
            set_seed(710001 + epoch)
            super()._train_one_epoch(epoch, stage)

    class FP32Loss(torch.nn.Module):
        def __init__(self, criterion):
            super().__init__()
            self.criterion = criterion

        def forward(self, outputs, batch, stage):
            with torch.autocast(device_type="cuda", enabled=False):
                outputs = {key: value.float() if torch.is_tensor(value) else value
                           for key, value in outputs.items()}
                return self.criterion(outputs, batch, stage=stage)

    set_seed(cfg["project"]["seed"])
    model = DualKANDetector(cfg)
    train_loader = build_dataloader(cfg, "train")
    test_loader = build_dataloader(cfg, "test")
    criterion = FP32Loss(build_loss(cfg))
    (Path(cfg["project"]["output_dir"]) / group).mkdir(parents=True, exist_ok=False)
    trainer = JointTrainer(cfg, model, criterion, train_loader, None, test_loader, group)
    trainer.train(start_stage=3)


def report(output, groups=GROUPS, reference_output=None):
    print("| 组别 | 变体 | 选中轮次 | IoU (%) ↑ | nIoU (%) ↑ | Pd (%) ↑ | F1 (%) ↑ | Fa（×10⁻⁶）↓ | 参数量（M）|")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for group, (label, _) in groups.items():
        directory = reference_output if group == "A0" and reference_output is not None else output
        path = directory / group / "test_selection.json"
        if path.is_file():
            data = json.loads(path.read_text())
            epochs = [row["epoch"] for row in data["history"]]
            if epochs == list(range(START_EPOCH, END_EPOCH + 1)):
                best = data["top_checkpoints"][0]
                print(f"| {group} | {label} | {best['epoch']} | "
                      f"{best['iou'] * 100:.2f} | {best['niou'] * 100:.2f} | "
                      f"{best['pd'] * 100:.2f} | {best['f1'] * 100:.2f} | "
                      f"{best['fa_pixel']:.2f} | {data['parameters'] / 1e6:.3f} |")
                continue
        print(f"| {group} | {label} | — | — | — | — | — | — | — |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train", "report"))
    parser.add_argument("--suite", choices=("original", "controls"), default="original")
    parser.add_argument("--group", choices=(*GROUPS, *CONTROL_GROUPS))
    parser.add_argument("--data-root", type=Path, default=REPO / ".." / "datasets" / "NUAA-SIRST")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-output", type=Path, default=HERE / "runs",
                        help="Original A0 output root for the controls report")
    args = parser.parse_args()
    controls = args.suite == "controls"
    suite = CONTROL_GROUPS if controls else GROUPS
    if args.group and args.group not in suite:
        parser.error(f"{args.group} is not in suite {args.suite}")
    output = (args.output or HERE / ("controls_runs" if controls else "runs")).resolve()
    if args.mode == "report":
        rows = {"A0": GROUPS["A0"], **suite} if controls else suite
        if args.group:
            rows = {group: rows[group] for group in rows if group in ("A0", args.group)}
        report(output, rows, args.reference_output.resolve() if controls else None)
        return

    sys.path.insert(0, str(REPO))
    from experiments.nuaa_sensitivity_20261202.run import check_data

    configs = dict(configurations(args.data_root.resolve(), output, suite))
    groups = [args.group] if args.group else list(suite)
    check_data(configs[groups[0]])
    if args.mode == "check":
        for group in groups:
            print(group, suite[group][0], suite[group][1])
        print("Verified NUAA-SIRST original 213/214 split and image/mask paths.")
        print("200 joint epochs; batch=4; depth=4; tau_init=.05; test epochs 100–200; top 3 IoU.")
    elif args.group:
        train_group(args.group, configs[args.group])
    else:
        for group in groups:
            subprocess.run([
                sys.executable, str(HERE / "run.py"), "train", "--suite", args.suite,
                "--group", group,
                "--data-root", str(args.data_root.resolve()), "--output", str(output),
            ], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
