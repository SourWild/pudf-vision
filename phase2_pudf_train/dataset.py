"""
Phase 2 – Dataset with per-sample difficulty annotations.

ImageNetWithDifficulty
  Wraps torchvision.datasets.ImageFolder.
  Each item returns (image, label, sample_id, difficulty).
  If a sample_id is not found in difficulty_map, difficulty defaults to 0.0.

CalibrationSubset
  A fixed subset drawn at construction time, used for online theta estimation.
  Has the same __getitem__ signature as ImageNetWithDifficulty.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import IMAGENET_MEAN, IMAGENET_STD


# ── Transforms ────────────────────────────────────────────────────────────────

def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ── Main dataset ──────────────────────────────────────────────────────────────

class ImageNetWithDifficulty(datasets.ImageFolder):
    """
    ImageNet training set augmented with IRT difficulty scores.

    Returns:
        image      – transformed PIL image tensor
        label      – integer class index
        sample_id  – string "synset/stem", e.g. "n01440764/n01440764_10026"
        difficulty – float IRT difficulty (β); 0.0 if not in difficulty_map
    """

    def __init__(
        self,
        root: str,
        difficulty_map: Dict[str, float],
        transform=None,
        default_difficulty: float = 0.0,
    ):
        super().__init__(root, transform=transform)
        self.difficulty_map      = difficulty_map
        self.default_difficulty  = default_difficulty

        # Pre-compute difficulty for every sample (aligned with self.samples)
        self.difficulties: List[float] = []
        self.sample_ids:   List[str]   = []
        missing = 0
        for path, _ in self.samples:
            parts = Path(path).parts
            cls_dir = parts[-2]
            stem    = Path(path).stem
            sid     = f"{cls_dir}/{stem}"
            self.sample_ids.append(sid)
            d = difficulty_map.get(sid)
            if d is None:
                d = default_difficulty
                missing += 1
            self.difficulties.append(d)

        if missing:
            import warnings
            warnings.warn(
                f"{missing}/{len(self.samples)} images have no difficulty entry; "
                f"defaulting to {default_difficulty}"
            )

    def __getitem__(self, index: int) -> Tuple:
        image, label = super().__getitem__(index)
        return image, label, self.sample_ids[index], self.difficulties[index]

    # Convenience arrays (numpy)
    @property
    def difficulty_array(self) -> np.ndarray:
        return np.array(self.difficulties, dtype=np.float32)

    @property
    def label_array(self) -> np.ndarray:
        return np.array([lbl for _, lbl in self.samples], dtype=np.int64)


# ── Calibration subset ────────────────────────────────────────────────────────

class CalibrationSubset(Dataset):
    """
    A fixed random subset of ImageNetWithDifficulty used for online theta
    estimation.  Drawn once at construction; indices never change.
    """

    def __init__(
        self,
        base_dataset: ImageNetWithDifficulty,
        size: int,
        seed: int = 99,
        transform=None,
    ):
        super().__init__()
        rng     = np.random.default_rng(seed)
        total   = len(base_dataset)
        indices = rng.choice(total, min(size, total), replace=False).tolist()

        self._base    = base_dataset
        self._indices = indices
        self._tf      = transform  # optional override (e.g. eval_transform)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Tuple:
        real_idx = self._indices[idx]
        # Bypass ImageFolder's transform so we can apply our own
        path, label = self._base.samples[real_idx]
        img = self._base.loader(path)
        tf  = self._tf or self._base.transform
        if tf is not None:
            img = tf(img)
        sid  = self._base.sample_ids[real_idx]
        diff = self._base.difficulties[real_idx]
        return img, label, sid, diff

    @property
    def difficulties(self) -> List[float]:
        return [self._base.difficulties[i] for i in self._indices]

    @property
    def difficulty_array(self) -> np.ndarray:
        return np.array(self.difficulties, dtype=np.float32)


# ── Validation / test dataset (no difficulty needed) ─────────────────────────

def make_val_dataset(imagenet_dir: str) -> datasets.ImageFolder:
    return datasets.ImageFolder(
        os.path.join(imagenet_dir, "val"),
        transform=eval_transform(),
    )


# ── Convenience builder ───────────────────────────────────────────────────────

def make_train_dataset(imagenet_dir: str,
                       difficulty_map: Dict[str, float],
                       augment: bool = True) -> ImageNetWithDifficulty:
    tf = train_transform() if augment else eval_transform()
    return ImageNetWithDifficulty(
        root=os.path.join(imagenet_dir, "train"),
        difficulty_map=difficulty_map,
        transform=tf,
    )
