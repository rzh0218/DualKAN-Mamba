"""SIRST 数据集加载器（支持 SIRST / NUDT-SIRST / IRSTD-1K 三种布局）。

数据集结构（SIRST，双层目录）：
    data_root/
    ├── images/images/          # 原始图像（PNG，RGB）
    ├── masks/masks/            # PNG 像素级 mask（*_pixels0.png）
    └── idx_427/                # 划分文件（train.txt, val.txt, test.txt 等）

数据集结构（NUDT-SIRST1 / IRSTD-1K，单层同名目录）：
    data_root/
    ├── images/                 # 原始图像（PNG）
    ├── masks/                  # PNG 像素级 mask（同名 .png）
    └── idx_xxx/                # 划分文件

注意：
- PNG 像素级 mask 存储在 masks.zip 中，需解压到 masks/masks/ 目录。
- 若 PNG mask 不存在，代码会抛出明确错误提示。
- 数据集正式名称为 SIRST，勿称 NUAA-SIRST（见数据集 README）。
"""

import os
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class SIRSTDataset(Dataset):
    """红外小目标检测数据集（SIRST / NUDT-SIRST / IRSTD-1K）。

    Args:
        data_root: 数据集根目录
        idx_dir: 划分目录名（如 idx_427, idx_320）
        split: 划分名称（train / val / test / trainval / trainvaltest）
        transforms: 数据变换
        ensure_png_masks: 是否自动从 masks.zip 解压 PNG mask
        img_subdir: 图像目录相对路径（SIRST 为 images/images，NUDT/IRSTD 为 images）
        mask_subdir: mask 目录相对路径（SIRST 为 masks/masks，NUDT/IRSTD 为 masks）
        mask_suffix: mask 文件名后缀（SIRST 为 _pixels0，NUDT/IRSTD 为空串）
        limit: 可选样本数限制（CPU 冒烟/调试用）
    """

    def __init__(
        self,
        data_root: str,
        idx_dir: str = "idx_427",
        split: str = "train",
        transforms=None,
        ensure_png_masks: bool = True,
        img_subdir: str = "images/images",
        mask_subdir: str = "masks/masks",
        mask_suffix: str = "_pixels0",
        limit: Optional[int] = None,
    ):
        self.data_root = Path(data_root)
        self.idx_dir = idx_dir
        self.split = split
        self.transforms = transforms
        self.mask_suffix = mask_suffix

        # 图像和 mask 目录
        self.img_dir = self.data_root / img_subdir
        self.mask_dir = self.data_root / mask_subdir

        # 读取划分文件
        idx_file = self.data_root / idx_dir / f"{split}.txt"
        if not idx_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {idx_file}\n"
                f"Available splits in {idx_dir}: "
                f"{[f.stem for f in (self.data_root / idx_dir).glob('*.txt')]}"
            )
        with open(idx_file, "r") as f:
            self.sample_names = [line.strip() for line in f if line.strip()]

        # 可选：限制样本数（CPU 冒烟/调试用）
        if limit is not None:
            assert limit > 0, "limit 必须为正整数"
            self.sample_names = self.sample_names[:limit]

        # 确保 PNG mask 已解压（仅 SIRST 双层布局需要）
        if ensure_png_masks and mask_suffix:
            self._ensure_png_masks()

        # 验证文件存在
        self._validate_files()

    def _ensure_png_masks(self) -> None:
        """检查 PNG 像素级 mask 是否存在，不存在则从 masks.zip 解压。"""
        # 检查是否已有 PNG mask
        sample_png = self.mask_dir / f"{self.sample_names[0]}_pixels0.png"
        if sample_png.exists():
            return

        # 检查 masks.zip 是否存在
        zip_path = self.data_root / "masks.zip"
        if not zip_path.exists():
            raise FileNotFoundError(
                f"PNG masks not found in {self.mask_dir}, "
                f"and masks.zip not found at {zip_path}.\n"
                f"Please extract *_pixels0.png from masks.zip to {self.mask_dir}/"
            )

        print(f"[INFO] Extracting PNG masks from {zip_path} to {self.mask_dir}/ ...")
        os.makedirs(self.mask_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as z:
            for name in z.namelist():
                if name.endswith("_pixels0.png") and "__MACOSX" not in name:
                    # 提取到 masks/masks/ 目录，去掉 masks/ 前缀
                    basename = os.path.basename(name)
                    target = self.mask_dir / basename
                    with z.open(name) as src, open(target, "wb") as dst:
                        dst.write(src.read())
        print(f"[INFO] PNG masks extracted.")

    def _validate_files(self) -> None:
        """验证图像和 mask 文件是否存在。"""
        missing_imgs = []
        missing_masks = []
        for name in self.sample_names:
            img_path = self.img_dir / f"{name}.png"
            mask_path = self.mask_dir / f"{name}{self.mask_suffix}.png"
            if not img_path.exists():
                missing_imgs.append(str(img_path))
            if not mask_path.exists():
                missing_masks.append(str(mask_path))

        if missing_imgs:
            raise FileNotFoundError(f"Missing {len(missing_imgs)} images, first: {missing_imgs[0]}")
        if missing_masks:
            raise FileNotFoundError(
                f"Missing {len(missing_masks)} PNG masks, first: {missing_masks[0]}\n"
                f"Expected naming: {{name}}{self.mask_suffix}.png in {self.mask_dir}/"
            )

    def __len__(self) -> int:
        return len(self.sample_names)

    def __getitem__(self, idx: int) -> dict:
        """获取一个样本。

        Returns:
            dict: {
                "image": torch.Tensor (1, H, W),
                "mask": torch.Tensor (1, H, W),
                "name": str,
            }
        """
        name = self.sample_names[idx]
        img_path = self.img_dir / f"{name}.png"
        mask_path = self.mask_dir / f"{name}{self.mask_suffix}.png"

        image = Image.open(img_path)
        mask = Image.open(mask_path)

        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return {
            "image": image,
            "mask": mask,
            "name": name,
        }

    def get_sample_info(self, idx: int) -> dict:
        """获取样本的原始尺寸信息（不做变换）。"""
        name = self.sample_names[idx]
        img_path = self.img_dir / f"{name}.png"
        mask_path = self.mask_dir / f"{name}{self.mask_suffix}.png"

        image = Image.open(img_path)
        mask = Image.open(mask_path)
        img_arr = np.array(image)
        mask_arr = np.array(mask)

        return {
            "name": name,
            "img_size": image.size,  # (W, H)
            "img_mode": image.mode,
            "img_dtype": img_arr.dtype,
            "img_min": img_arr.min(),
            "img_max": img_arr.max(),
            "mask_size": mask.size,
            "mask_mode": mask.mode,
            "mask_unique": np.unique(mask_arr).tolist(),
            "target_pixel_ratio": float((mask_arr > 127).sum() / mask_arr.size),
        }
