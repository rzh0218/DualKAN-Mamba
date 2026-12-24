"""数据变换：resize、归一化、数据增强等。"""

import numpy as np
import torch
from PIL import Image, ImageEnhance


class Compose:
    """按顺序执行多个变换。"""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        for t in self.transforms:
            if mask is not None:
                image, mask = t(image, mask)
            else:
                image = t(image)
        if mask is not None:
            return image, mask
        return image


class ToGray:
    """RGB 转灰度（红外图像通常为单通道）。"""

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        image = image.convert("L")
        if mask is not None:
            return image, mask
        return image


class Resize:
    """resize 图像和 mask 到指定尺寸。

    Args:
        size: 目标尺寸 (H, W) 或 int（正方形）
        interpolation: 图像插值方法
        mask_interpolation: mask 插值方法（用 NEAREST 保持二值）
    """

    def __init__(self, size, interpolation=Image.BILINEAR, mask_interpolation=Image.NEAREST):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        image = image.resize(self.size, self.interpolation)
        if mask is not None:
            mask = mask.resize(self.size, self.mask_interpolation)
            return image, mask
        return image


class Normalize:
    """图像归一化到 [0,1]（将 uint8 [0,255] 转为 float32 [0,1]）。

    Args:
        normalize: 是否归一化
    """

    def __init__(self, normalize: bool = True):
        self.normalize = normalize

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        img_arr = np.array(image, dtype=np.float32)
        if self.normalize:
            img_arr = img_arr / 255.0
        # 增加通道维度: (H,W) -> (1,H,W)
        if img_arr.ndim == 2:
            img_arr = img_arr[np.newaxis, :, :]
        image = torch.from_numpy(img_arr)

        if mask is not None:
            mask_arr = np.array(mask, dtype=np.float32)
            # 二值化：>127 为 1，否则为 0
            mask_arr = (mask_arr > 127).astype(np.float32)
            if mask_arr.ndim == 2:
                mask_arr = mask_arr[np.newaxis, :, :]
            mask = torch.from_numpy(mask_arr)
            return image, mask
        return image


class RandomHorizontalFlip:
    """随机水平翻转（图像和 mask 同步）。"""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        if np.random.random() < self.p:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if mask is not None:
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if mask is not None:
            return image, mask
        return image


class RandomVerticalFlip:
    """随机垂直翻转（图像和 mask 同步）。"""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        if np.random.random() < self.p:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            if mask is not None:
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        if mask is not None:
            return image, mask
        return image


class RandomBrightnessContrast:
    """随机亮度/对比度抖动（S1 增强，直接打 NUDT 5 类场景亮度差与云上暗目标）。

    NUDT-SIRST 训练集覆盖城市/田野/高光/海洋/云层五类背景，亮度差异大；
    T0 失败诊断显示"云/低对比背景暗弱目标漏检"是主要 FN 来源。
    在 uint8 PIL 阶段做亮度/对比度增强，迫使模型对场景亮度变化不敏感。
    """

    def __init__(self, p: float = 0.5, brightness: float = 0.15,
                 contrast: float = 0.20):
        self.p = p
        self.brightness = brightness
        self.contrast = contrast

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        if np.random.random() < self.p:
            b = 1.0 + np.random.uniform(-self.brightness, self.brightness)
            c = 1.0 + np.random.uniform(-self.contrast, self.contrast)
            image = ImageEnhance.Brightness(image).enhance(b)
            image = ImageEnhance.Contrast(image).enhance(c)
        if mask is not None:
            return image, mask
        return image


class RandomScaleJitter:
    """随机尺度抖动（S1 增强，等效多尺度训练，推理仍 512 协议）。

    在最终 Resize(img_size) 之前，以原生尺寸为基准随机缩放 s∈[0.88,1.12]，
    再交给后续 Resize 统一到 img_size。目标像素随之缩放，
    模拟目标在 256 原生尺度上的尺度方差（不改变评估协议）。
    """

    def __init__(self, native_size: int = 256, scale_min: float = 0.88,
                 scale_max: float = 1.12, p: float = 0.5):
        self.native_size = native_size
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        if np.random.random() < self.p:
            s = np.random.uniform(self.scale_min, self.scale_max)
            h = max(2, int(round(self.native_size * s)))
            image = image.resize((h, h), Image.BILINEAR)
            if mask is not None:
                mask = mask.resize((h, h), Image.NEAREST)
        if mask is not None:
            return image, mask
        return image


class RandomCrop:
    """随机裁剪到指定尺寸（保留目标原生尺度，IRSTD-1k 512 原图专用）。

    动机（RESULTS §10.1 / 2026-09-21 诊断）：IRSTD-1k 原图 512×512，
    旧管线 Resize 到 256 会把目标缩小一半、NEAREST 缩放 mask 甚至抹掉
    1-2px 真目标——小目标容量瓶颈之外最大的结构性损失。随机 256 裁剪
    从 512 原图直接取块：目标像素保持原生尺寸、数据量 ×4、显存不变。
    评估侧配合 img_size=512 全图推理（模型全卷积，mask 512 即原图无损）。
    """

    def __init__(self, size):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = tuple(size)

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        W, H = image.size
        cw, ch = self.size
        if W <= cw and H <= ch:
            # 原图不比裁剪窗大：退化为 resize（保底路径，如 SIRST 256 原图）
            image = image.resize((cw, ch), Image.BILINEAR)
            if mask is not None:
                mask = mask.resize((cw, ch), Image.NEAREST)
            return image, mask
        if mask is not None:
            m = np.array(mask)
            has_target = (m > 127).any()
            box = None
            # 保目标版：随机重试直到裁剪内包含目标像素（最多 10 次），
            # 避免 ~50% 空裁剪稀释正样本（IRSTD 目标仅几像素，随机裁剪常落空）
            for _ in range(10):
                left = np.random.randint(0, max(W - cw, 1))
                top = np.random.randint(0, max(H - ch, 1))
                cand = (left, top, left + cw, top + ch)
                if not has_target or (m[top:top + ch, left:left + cw] > 127).any():
                    box = cand
                    break
                box = cand  # 兜底：10 次仍未命中也接受最后一次
            image = image.crop(box)
            mask = mask.crop(box)
            return image, mask
        left = np.random.randint(0, max(W - cw, 1))
        top = np.random.randint(0, max(H - ch, 1))
        box = (left, top, left + cw, top + ch)
        image = image.crop(box)
        return image


class RandomRotate90:
    """随机旋转 90°/180°/270°（图像和 mask 同步，tune3 新增）。

    红外小目标对旋转近似不变（点源目标），90° 旋转不引入形变，
    对 SIRST 仅 256 张训练图是低成本高收益的增强。
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        if np.random.random() < self.p:
            k = int(np.random.choice([1, 2, 3]))
            image = image.rotate(90 * k, resample=Image.BILINEAR, expand=True)
            if mask is not None:
                mask = mask.rotate(90 * k, resample=Image.NEAREST, expand=True)
        if mask is not None:
            return image, mask
        return image


def build_train_transforms(img_size: int = 256, normalize: bool = True,
                           to_gray: bool = True, aug_crop: bool = False,
                           aug_brightness_contrast: bool = False,
                           aug_scale_jitter: bool = False,
                           native_size: int = 256):
    """构建训练集变换（含数据增强）。

    Args:
        img_size: 目标尺寸。
        aug_crop: True 时用 RandomCrop（从更大原图随机裁块，保留目标原生尺度），
                  否则沿用 Resize。IRSTD-1k（512 原图）建议 True。
        aug_brightness_contrast: True 时启用亮度/对比度抖动（NUDT 多场景亮度差）。
        aug_scale_jitter: True 时启用原生尺度抖动（多尺度训练，推理协议不变）。
        native_size: 原生输入尺寸（NUDT=256），供尺度抖动基准。
    """
    t_list = []
    if to_gray:
        t_list.append(ToGray())
    if aug_scale_jitter and not aug_crop:
        # 尺度抖动需在最终 Resize 之前（以原生尺度为基准）
        t_list.append(RandomScaleJitter(native_size=native_size))
    if aug_crop:
        t_list.append(RandomCrop(img_size))
    else:
        t_list.append(Resize(img_size))
    t_list.append(RandomHorizontalFlip(p=0.5))
    t_list.append(RandomVerticalFlip(p=0.5))
    t_list.append(RandomRotate90(p=0.5))
    if aug_brightness_contrast:
        # 亮度/对比度在几何增强后、归一化前（uint8 PIL 阶段）
        t_list.append(RandomBrightnessContrast())
    t_list.append(Normalize(normalize=normalize))
    return Compose(t_list)


def build_val_transforms(img_size: int = 256, normalize: bool = True, to_gray: bool = True):
    """构建验证/测试集变换（无数据增强）。"""
    t_list = []
    if to_gray:
        t_list.append(ToGray())
    t_list.append(Resize(img_size))
    t_list.append(Normalize(normalize=normalize))
    return Compose(t_list)
