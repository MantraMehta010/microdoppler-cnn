"""
utils/dataset.py
================
Custom PyTorch Dataset for micro-Doppler spectrogram images.
Folder layout expected:
    root/
        train/drone/*.jpg  train/bird/*.jpg
        val/drone/*.jpg    val/bird/*.jpg
        test/drone/*.jpg   test/bird/*.jpg
"""

import os
from pathlib import Path
from typing import Optional, Callable

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


# ── Label map ────────────────────────────────────────────────────────────────
CLASS_TO_IDX = {"bird": 0, "drone": 1}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


# ── Dataset ──────────────────────────────────────────────────────────────────

class SpectrogramDataset(Dataset):
    """
    Loads spectrogram JPEG/PNG images from a class-subfolder directory.

    Args:
        root      : path to split folder  (e.g. 'data/spectrograms/train')
        transform : torchvision transform pipeline
        extensions: image file extensions to include
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
    ):
        self.root      = Path(root)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for class_name, class_idx in CLASS_TO_IDX.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for ext in extensions:
                for img_path in class_dir.glob(f"*{ext}"):
                    self.samples.append((img_path, class_idx))

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under '{root}'. "
                "Ensure sub-folders 'drone/' and 'bird/' exist."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def class_counts(self) -> dict[str, int]:
        counts = {cls: 0 for cls in CLASS_TO_IDX}
        for _, label in self.samples:
            counts[IDX_TO_CLASS[label]] += 1
        return counts


# ── Transform factories ───────────────────────────────────────────────────────

def get_train_transform(img_size: int = 128) -> T.Compose:
    """
    Augmentation pipeline for training (as specified in the SIH PPT):
      • Random horizontal flip
      • Random rotation (±10°)
      • Colour jitter (brightness / contrast)
      • Random erasing (simulates signal dropout)
      • Normalise to ImageNet mean/std (fine-tuning friendly)
    """
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])


def get_eval_transform(img_size: int = 128) -> T.Compose:
    """Deterministic pipeline for validation / test / inference."""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


# ── DataLoader builder ────────────────────────────────────────────────────────

def build_dataloaders(
    data_dir: str,
    img_size: int   = 128,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> dict[str, DataLoader]:
    """
    Build train / val / test DataLoaders from a split directory.

    Returns
    -------
    dict with keys 'train', 'val', 'test'
    """
    splits = {
        "train": (get_train_transform(img_size), True),
        "val":   (get_eval_transform(img_size),  False),
        "test":  (get_eval_transform(img_size),  False),
    }

    loaders: dict[str, DataLoader] = {}
    for split, (transform, shuffle) in splits.items():
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            print(f"  [!] Skipping '{split}' — directory not found: {split_dir}")
            continue
        dataset = SpectrogramDataset(split_dir, transform=transform)
        counts  = dataset.class_counts()
        print(f"  {split:5s} | bird={counts['bird']:4d}  drone={counts['drone']:4d}  total={len(dataset):4d}")
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train"),
        )

    return loaders


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "data/spectrograms"
    print(f"\nBuilding DataLoaders from: {root}\n")
    loaders = build_dataloaders(root, img_size=128, batch_size=8, num_workers=0)
    for split, loader in loaders.items():
        imgs, labels = next(iter(loader))
        print(f"  {split}: batch shape={imgs.shape}, labels={labels.tolist()}")
