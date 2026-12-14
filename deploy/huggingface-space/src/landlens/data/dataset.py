"""PyTorch Dataset implementation for EuroSAT RGB tiles."""

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as v2_functional

_DOWNLOAD_HINT = "Run `python scripts/download_data.py` to download and verify the EuroSAT dataset."
_MAX_REPORTED_MISSING = 5


class DataError(RuntimeError):
    """Raised when dataset files, manifests, splits, stats, or images are missing or invalid."""


class Sample(NamedTuple):
    """Lightweight, spawn-picklable sample record (POSIX relpath relative to ``image_dir``).

    ``relpath`` is the canonical NFC POSIX identifier used for provenance and bootstrap
    pairing; ``disk_relpath`` optionally preserves a non-NFC on-disk filename for I/O.
    """

    relpath: str
    label: int
    disk_relpath: str | None = None


Transform = Callable[[Image.Image], torch.Tensor]


def _split_relpath(relpath: str) -> tuple[str, str]:
    """Split a POSIX relative path into ``(parent_dir, filename)``."""
    if "/" in relpath:
        parent, name = relpath.rsplit("/", 1)
        return parent, name
    return "", relpath


class EuroSATDataset(Dataset[tuple[torch.Tensor, int]]):
    """EuroSAT RGB ``Dataset`` backed by an explicit sequence of ``Sample`` records.

    Stores only ``image_dir``, ``samples``, and ``transform`` so instances are lightweight
    and picklable under Windows ``spawn`` multiprocessing.
    """

    def __init__(
        self,
        image_dir: str | Path,
        samples: Sequence[Sample],
        transform: Transform | None = None,
        *,
        check_files: bool = True,
    ) -> None:
        if len(samples) == 0:
            raise DataError("EuroSATDataset requires at least one sample")
        self.image_dir = Path(image_dir)
        self.samples: tuple[Sample, ...] = tuple(samples)
        self.transform = transform

        if check_files:
            self._validate_files()

    def _validate_files(self) -> None:
        if not self.image_dir.is_dir():
            raise DataError(
                f"EuroSAT image directory not found: {self.image_dir}. {_DOWNLOAD_HINT}"
            )

        by_parent: dict[str, list[tuple[str, str]]] = {}
        for sample in self.samples:
            io_relpath = sample.disk_relpath or sample.relpath
            parent, name = _split_relpath(io_relpath)
            by_parent.setdefault(parent, []).append((name, sample.relpath))

        missing: list[str] = []
        for parent, entries in by_parent.items():
            target_dir = self.image_dir / parent if parent else self.image_dir
            if not target_dir.is_dir():
                missing.extend(relpath for _, relpath in entries)
                continue
            with os.scandir(target_dir) as it:
                existing = {entry.name for entry in it if entry.is_file()}
            for name, relpath in entries:
                if name not in existing:
                    missing.append(relpath)

        if missing:
            preview = ", ".join(missing[:_MAX_REPORTED_MISSING])
            suffix = ", ..." if len(missing) > _MAX_REPORTED_MISSING else ""
            raise DataError(
                f"Missing {len(missing)} image file(s) under {self.image_dir} "
                f"(e.g. {preview}{suffix}). {_DOWNLOAD_HINT}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        io_relpath = sample.disk_relpath or sample.relpath
        path = self.image_dir / io_relpath
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise DataError(f"Failed to load image {path}: {exc}") from exc

        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = v2_functional.to_dtype(
                v2_functional.to_image(img),
                dtype=torch.float32,
                scale=True,
            )
        return tensor, sample.label

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """POSIX relative paths for all samples in dataset order."""
        return tuple(sample.relpath for sample in self.samples)

    @property
    def targets(self) -> tuple[int, ...]:
        """Integer class labels for all samples in dataset order."""
        return tuple(sample.label for sample in self.samples)
