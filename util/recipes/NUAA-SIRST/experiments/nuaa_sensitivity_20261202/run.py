"""Check the locked NUAA split and all input paths."""
import hashlib
from pathlib import Path


def check_data(cfg):
    data = cfg["data"]
    split_dir = Path(data["idx_dir"])
    root = Path(data["data_root"])
    splits = cfg["ablation"]["split_manifest"]["splits"]
    seen = set()
    for split, expected_count in (("train", 213), ("test", 214)):
        file = split_dir / f"{split}.txt"
        raw = file.read_bytes()
        names = raw.decode().split()
        if (hashlib.sha256(raw).hexdigest() != splits[split]["sha256"]
                or len(names) != expected_count or len(set(names)) != expected_count
                or seen.intersection(names)):
            raise ValueError(f"Unexpected or overlapping NUAA-SIRST split: {file}")
        seen.update(names)
        for name in names:
            image = root / data["img_subdir"] / f"{name}.png"
            mask = root / data["mask_subdir"] / f"{name}{data['mask_suffix']}.png"
            for path in (image, mask):
                if not path.is_file():
                    raise FileNotFoundError(path)
