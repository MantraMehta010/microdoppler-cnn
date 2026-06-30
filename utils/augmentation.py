"""
utils/augmentation.py
=====================
Standalone data augmentation utilities for micro-Doppler spectrograms.

Domain-specific augmentations beyond generic image transforms:
  - Time-masking   (simulate radar dropout / occlusion in time axis)
  - Freq-masking   (simulate Doppler-bin noise / clutter)
  - Gaussian noise injection (simulate radar receiver noise floor)

These mirror techniques used in SpecAugment (originally for audio spectrograms)
adapted here for radar micro-Doppler signatures, as referenced in the
Technical Approach slide ("implementing... data augmentation to prevent
overfitting and improve robustness").
"""

import random
import torch
import numpy as np


class TimeMasking:
    """Zero-out a random vertical band (time axis) of the spectrogram."""

    def __init__(self, max_width_pct: float = 0.15, p: float = 0.5):
        self.max_width_pct = max_width_pct
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        _, h, w = img.shape
        mask_w = int(w * random.uniform(0.05, self.max_width_pct))
        start = random.randint(0, max(w - mask_w, 1))
        img = img.clone()
        img[:, :, start:start + mask_w] = 0.0
        return img


class FrequencyMasking:
    """Zero-out a random horizontal band (frequency / Doppler axis)."""

    def __init__(self, max_height_pct: float = 0.15, p: float = 0.5):
        self.max_height_pct = max_height_pct
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        _, h, w = img.shape
        mask_h = int(h * random.uniform(0.05, self.max_height_pct))
        start = random.randint(0, max(h - mask_h, 1))
        img = img.clone()
        img[:, start:start + mask_h, :] = 0.0
        return img


class GaussianNoise:
    """Add Gaussian noise to simulate radar receiver noise floor."""

    def __init__(self, std: float = 0.03, p: float = 0.4):
        self.std = std
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        noise = torch.randn_like(img) * self.std
        return torch.clamp(img + noise, min=img.min().item(), max=img.max().item())


class ComposeAugmentations:
    """Chain multiple custom augmentation callables together."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            img = t(img)
        return img


def get_spectrogram_augmentations(p_time=0.4, p_freq=0.4, p_noise=0.3) -> ComposeAugmentations:
    """
    Returns a composed set of radar-specific augmentations to apply
    AFTER ToTensor() / Normalize() in the standard torchvision pipeline.

    Example:
        transform = T.Compose([
            T.Resize((128,128)),
            T.ToTensor(),
            T.Normalize(...),
        ])
        spec_aug = get_spectrogram_augmentations()

        # in Dataset.__getitem__:
        img = transform(pil_image)
        img = spec_aug(img)
    """
    return ComposeAugmentations([
        TimeMasking(p=p_time),
        FrequencyMasking(p=p_freq),
        GaussianNoise(p=p_noise),
    ])


if __name__ == "__main__":
    # quick sanity check
    dummy = torch.rand(3, 128, 128)
    aug = get_spectrogram_augmentations()
    out = aug(dummy)
    print(f"Input shape : {dummy.shape}")
    print(f"Output shape: {out.shape}")
    print("Augmentation pipeline OK ✓")
