"""Deterministic, picklable synthetic dataset for tests and smoke runs (no download)."""

import random

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """Index-seeded base images + random augmentation drawing from torch, NumPy and
    Python RNGs, so DataLoader worker seeding is actually exercised."""

    def __init__(
        self,
        length: int = 128,
        num_classes: int = 10,
        image_size: int = 64,
        augment: bool = True,
    ) -> None:
        if length < 1 or num_classes < 1 or image_size < 1:
            raise ValueError("length, num_classes and image_size must be >= 1")
        self.length = length
        self.num_classes = num_classes
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if not 0 <= index < self.length:
            raise IndexError(index)
        g = torch.Generator().manual_seed(index)
        image = torch.rand(3, self.image_size, self.image_size, generator=g)
        if self.augment:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
            image = torch.rot90(image, int(torch.randint(0, 4, ())), dims=(-2, -1))
            noise = np.random.standard_normal(image.shape).astype(np.float32)  # noqa: NPY002
            image = image + 0.01 * torch.from_numpy(noise)
            image = image * (1.0 + 0.01 * random.random())
        return image, index % self.num_classes
