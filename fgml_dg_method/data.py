import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


_DOMAIN_SUFFIX = re.compile(r"(.+)_(\d+)")


def _as_slice(array):
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2 or not array.size:
        raise ValueError(f"预期非空二维切片，实际形状为 {array.shape}")
    return array


def _intensities(image, normalized=None):
    image = _as_slice(image)
    is_byte = image.dtype == np.uint8
    image = image.astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError("图像含 NaN 或 Inf")
    low, high = float(image.min()), float(image.max())
    if is_byte and (not normalized or high > 1.0):
        return image / 127.5 - 1.0
    if normalized:
        if low < -1.000001 or high > 1.000001:
            raise ValueError("预计算图像的强度必须在 [-1, 1] 内")
        return np.clip(image, -1.0, 1.0)
    if -1.0 <= low < 0.0 and high <= 1.0:
        return image
    if 0.0 <= low and high <= 1.0:
        return 2.0 * image - 1.0
    if high == low:
        return np.full_like(image, -1.0)
    return 2.0 * ((image - low) / (high - low)) - 1.0


def _resize_image(image, image_size):
    tensor = torch.from_numpy(np.ascontiguousarray(image))[None, None]
    if tensor.shape[-2:] != (image_size, image_size):
        tensor = F.interpolate(
            tensor, size=(image_size, image_size), mode="bilinear", align_corners=False
        )
    return tensor[0]


def prepare_image(image, image_size=128, *, normalized=None):
    """将灰度切片转为 [1, H, W]，已归一化的切片可显式传入 normalized=True。"""
    if image_size <= 0:
        raise ValueError("image_size 必须大于 0")
    return _resize_image(_intensities(image, normalized), image_size)


def _bezier_lookup(domain_id, seed):
    # 前两条保持灰度顺序，后三条反转灰度，生成域与训练代码的相似域编号一致。
    strengths = (0.5, 0.75, 1.0, 0.5, 0.75)
    if domain_id <= len(strengths):
        strength = strengths[domain_id - 1]
    else:
        rng = np.random.default_rng([seed, domain_id])
        strength = rng.uniform(0.25, 0.95)
    points = np.array([[-1, -1], [-strength, strength], [strength, -strength], [1, 1]])
    if domain_id == 3:
        points[1], points[2] = points[0], points[3]
    t = np.linspace(0.0, 1.0, 100_000)
    inverse_t = 1.0 - t
    weights = np.stack((inverse_t**3, 3 * t * inverse_t**2, 3 * t**2 * inverse_t, t**3), axis=1)
    x_values, y_values = (weights @ points).T
    if domain_id > 2:
        y_values = y_values[::-1]
    return x_values, y_values


def _resize_mask(mask, image_size, num_classes):
    if not np.isfinite(mask).all() or np.any(mask != np.rint(mask)):
        raise ValueError("掩码必须包含有限的整数类别 ID")
    if num_classes == 1 and np.all((mask == 0) | (mask == 255)):
        mask = mask != 0
    max_label = max(num_classes - 1, 1)
    if mask.min() < 0 or mask.max() > max_label:
        raise ValueError(f"掩码类别 ID 必须在 [0, {max_label}] 内")
    tensor = torch.from_numpy(mask.astype(np.int64))
    if tensor.shape != (image_size, image_size):
        tensor = F.interpolate(
            tensor[None, None].float(), size=(image_size, image_size), mode="nearest"
        )[0, 0].long()
    return tensor


class DomainDataset(Dataset):
    def __init__(
        self, root, domain_id, num_augmented=5, *, augment_from_source=False,
        seed=0, image_size=128, num_classes=1,
    ):
        if not 0 <= domain_id <= num_augmented:
            raise ValueError("domain_id 必须在 [0, num_augmented] 内")
        if image_size <= 0 or num_classes <= 0 or seed < 0:
            raise ValueError("image_size 和 num_classes 必须为正，seed 必须非负")
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"找不到 NPZ 目录 {root}")

        paths = sorted(root.glob("*.npz"))
        groups = {}
        for path in paths:
            matched = _DOMAIN_SUFFIX.fullmatch(path.stem)
            if matched is None:
                continue
            case_id, suffix = matched.groups()
            domain_paths = groups.setdefault(int(suffix), {})
            if case_id in domain_paths:
                raise ValueError(f"样本 {case_id} 的域 {suffix} 有多个文件")
            domain_paths[case_id] = path

        source_paths = groups.get(0, {})
        if augment_from_source:
            # 支持目录内全为 <case>.npz 或已带源域后缀的 <case>_0.npz。
            selected = source_paths or {path.stem: path for path in paths}
        else:
            selected = groups.get(domain_id, {})
            missing = source_paths.keys() - selected.keys()
            extra = selected.keys() - source_paths.keys()
            if missing or extra:
                examples = sorted(missing or extra)[:3]
                raise ValueError(f"域 {domain_id} 与源域样本不一致，样本示例 {examples}")
        if not selected:
            raise ValueError(f"目录 {root} 中没有域 {domain_id} 的 NPZ 文件")

        self.case_ids = tuple(sorted(selected))
        self.paths = tuple(selected[case_id] for case_id in self.case_ids)
        self.image_size = image_size
        self.num_classes = num_classes
        self.precomputed = not augment_from_source
        self.curve = _bezier_lookup(domain_id, seed) if augment_from_source and domain_id else None
        self.invert_intensity = domain_id > 2

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as sample:
            try:
                image = _intensities(sample["image"], normalized=self.precomputed)
                mask = _as_slice(sample["label"])
            except (KeyError, ValueError) as error:
                raise ValueError(f"无法读取 {path} 的 image 和 label：{error}") from error
        if image.shape != mask.shape:
            raise ValueError(f"{path} 的 image 与 label 尺寸不一致")
        if self.curve is not None:
            x_values, y_values = self.curve
            mapped = np.interp(image, x_values, y_values)
            # 保留原预处理对反色曲线背景的处理。
            if self.invert_intensity:
                mapped[image == -1.0] = -1.0
            image = mapped.astype(np.float32)
        return _resize_image(image, self.image_size), _resize_mask(mask, self.image_size, self.num_classes)
