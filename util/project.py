"""Build an isolated copy of the original experiment from versioned sources."""
import hashlib
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "NUAA-SIRST": "NUAA-SIRST_4layer_epoch168.pth",
    "NUDT-SIRST": "NUDT-SIRST_3layer_epoch575.pth",
    "IRSTD-1K": "IRSTD-1K_3layer_epoch267.pth",
}
SPLITS = {
    "NUAA-SIRST": "experiments/nuaa_sensitivity_20261202/splits",
    "NUDT-SIRST": "splits/nudt",
    "IRSTD-1K": "splits/irstd",
}


def configuration(dataset, data_root=None, check_files=False):
    cfg = yaml.safe_load((ROOT / "configs" / f"{dataset}.yaml").read_text())
    data = cfg["data"]
    base = Path(data_root or ROOT / data["data_root"]).resolve()
    data["data_root"] = str(base)
    index = ROOT / data["idx_dir"]
    seen = set()
    for split in ("train", "test"):
        path = index / f"{split}_{dataset}.txt"
        raw = path.read_bytes()
        names = raw.decode().split()
        spec = cfg["ablation"]["split_manifest"]["splits"][split]
        if (len(names) != len(set(names)) or seen.intersection(names)
                or len(names) != spec["count"]
                or hashlib.sha256(raw).hexdigest() != spec["sha256"]):
            raise ValueError(f"Unexpected or overlapping split: {path}")
        seen.update(names)
        if check_files:
            for name in names:
                for file in (base / data["img_subdir"] / f"{name}.png",
                             base / data["mask_subdir"] / f"{name}{data['mask_suffix']}.png"):
                    if not file.is_file():
                        raise FileNotFoundError(file)
    return cfg


def prepare(dataset, folder, data_root=None, check_files=False):
    """Restore the recipe's src imports and file names in a new directory."""
    cfg = configuration(dataset, data_root, check_files)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    src = folder / "src"
    ignore = shutil.ignore_patterns(".*", "__pycache__", "*.pyc", "three_layer")
    for base, dest in [(ROOT / "util/shared", src), (ROOT / "model", src / "models")]:
        shutil.copytree(base, dest, ignore=ignore)
        if dataset != "NUAA-SIRST":
            shutil.copytree(base / "three_layer", dest, dirs_exist_ok=True, ignore=ignore)
    shutil.copytree(ROOT / "util/recipes" / dataset, folder, dirs_exist_ok=True, ignore=ignore)

    index = ROOT / cfg["data"]["idx_dir"]
    target = folder / SPLITS[dataset]
    target.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        shutil.copyfile(index / f"{split}_{dataset}.txt", target / f"{split}.txt")
    cfg["data"]["idx_dir"] = str(target)
    path = folder / ("configs/A0.yaml" if dataset == "NUAA-SIRST" else "config.yaml")
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg
