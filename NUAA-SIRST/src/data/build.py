"""数据集构建入口：根据配置创建数据集和 DataLoader。"""

from torch.utils.data import DataLoader

from .sirst_dataset import SIRSTDataset
from .transforms import build_train_transforms, build_val_transforms


def build_dataset(cfg: dict, split: str = "train"):
    """根据配置构建数据集。

    Args:
        cfg: 配置 dict（需包含 data 字段）
        split: 划分（train / val / test）

    Returns:
        Dataset 实例
    """
    data_cfg = cfg["data"]
    dataset_name = data_cfg.get("dataset", "sirst")

    if dataset_name == "sirst":
        if split in ("train", "trainval"):
            transforms = build_train_transforms(
                img_size=data_cfg.get("img_size", 256),
                normalize=data_cfg.get("normalize", True),
                to_gray=data_cfg.get("to_gray", True),
                aug_crop=data_cfg.get("aug_crop", False),
                aug_brightness_contrast=data_cfg.get("aug_brightness_contrast", False),
                aug_scale_jitter=data_cfg.get("aug_scale_jitter", False),
                native_size=data_cfg.get("native_size", 256),
            )
        else:
            transforms = build_val_transforms(
                img_size=data_cfg.get("img_size", 256),
                normalize=data_cfg.get("normalize", True),
                to_gray=data_cfg.get("to_gray", True),
            )

        dataset = SIRSTDataset(
            data_root=data_cfg["data_root"],
            idx_dir=data_cfg.get("idx_dir", "idx_427"),
            split=split,
            transforms=transforms,
            img_subdir=data_cfg.get("img_subdir", "images/images"),
            mask_subdir=data_cfg.get("mask_subdir", "masks/masks"),
            mask_suffix=data_cfg.get("mask_suffix", "_pixels0"),
            limit=data_cfg.get("limit"),   # 可选：限制样本数（CPU 冒烟/调试）
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Supported: sirst")

    return dataset


def build_dataloader(cfg: dict, split: str = "train") -> DataLoader:
    """根据配置构建 DataLoader。

    Args:
        cfg: 配置 dict
        split: 划分（train / val / test）

    Returns:
        DataLoader 实例
    """
    data_cfg = cfg["data"]
    dataset = build_dataset(cfg, split)

    is_train = (split in ("train", "trainval"))
    loader = DataLoader(
        dataset,
        batch_size=data_cfg.get("batch_size", 8),
        shuffle=is_train,
        num_workers=cfg["project"].get("num_workers", 4),
        pin_memory=cfg["project"].get("pin_memory", True),
        drop_last=is_train and data_cfg.get("train_drop_last", True),
    )
    return loader
