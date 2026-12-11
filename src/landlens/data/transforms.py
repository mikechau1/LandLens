"""Normalization resolution and torchvision v2 train/eval transform pipelines."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from landlens.config import AugmentationConfig, Config, DataConfig
from landlens.data.stats import load_stats, resolve_default_stats_path

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
EUROSAT_NATIVE_SIZE: int = 64


@dataclass(frozen=True)
class NormalizationStats:
    """Resolved channel normalization parameters and their provenance."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    source: Literal["train_stats", "imagenet"]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for checkpoints and ``meta.json``."""
        return {
            "source": self.source,
            "mean": list(self.mean),
            "std": list(self.std),
        }


def resolve_normalization(
    data_cfg: DataConfig,
    stats_path: str | Path | None = None,
    *,
    expected_manifest_sha256: str | None = None,
    expected_train_indices_sha256: str | None = None,
    expected_split_seed: int | None = None,
    expected_num_images: int | None = None,
) -> NormalizationStats:
    """Resolve channel normalization statistics from ``data_cfg.normalization``."""
    if data_cfg.normalization == "imagenet":
        return NormalizationStats(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            source="imagenet",
        )
    if data_cfg.normalization == "train_stats":
        resolved_path = resolve_default_stats_path() if stats_path is None else Path(stats_path)
        stats = load_stats(
            resolved_path,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_train_indices_sha256=expected_train_indices_sha256,
            expected_split_seed=expected_split_seed,
            expected_num_images=expected_num_images,
        )
        return NormalizationStats(
            mean=stats.mean,
            std=stats.std,
            source="train_stats",
        )
    raise ValueError(f"unsupported normalization mode: {data_cfg.normalization!r}")


class RandomRot90(torch.nn.Module):
    """Randomly rotate an image tensor by a multiple of 90 degrees (0, 90, 180, or 270)."""

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 0:
            return img
        rotated = torch.rot90(img, k, dims=(-2, -1))
        if isinstance(img, tv_tensors.TVTensor):
            return tv_tensors.wrap(rotated, like=img)
        return rotated


def build_train_transform(
    data_cfg: DataConfig,
    aug_cfg: AugmentationConfig,
    norm: NormalizationStats,
) -> v2.Compose:
    """Build the training-time ``torchvision.transforms.v2`` pipeline."""
    ops: list[torch.nn.Module] = [v2.ToImage()]
    if aug_cfg.enabled:
        if aug_cfg.hflip:
            ops.append(v2.RandomHorizontalFlip(p=0.5))
        if aug_cfg.vflip:
            ops.append(v2.RandomVerticalFlip(p=0.5))
        if aug_cfg.rot90:
            ops.append(RandomRot90())
    if data_cfg.image_size != EUROSAT_NATIVE_SIZE:
        ops.append(
            v2.Resize(
                (data_cfg.image_size, data_cfg.image_size),
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    ops.append(v2.ToDtype(torch.float32, scale=True))
    ops.append(v2.Normalize(mean=list(norm.mean), std=list(norm.std)))
    return v2.Compose(ops)


def build_eval_transform(
    data_cfg: DataConfig,
    norm: NormalizationStats,
) -> v2.Compose:
    """Build the strictly deterministic validation/test ``torchvision.transforms.v2`` pipeline."""
    ops: list[torch.nn.Module] = [v2.ToImage()]
    if data_cfg.image_size != EUROSAT_NATIVE_SIZE:
        ops.append(
            v2.Resize(
                (data_cfg.image_size, data_cfg.image_size),
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    ops.append(v2.ToDtype(torch.float32, scale=True))
    ops.append(v2.Normalize(mean=list(norm.mean), std=list(norm.std)))
    return v2.Compose(ops)


def build_transforms(
    cfg: Config,
    stats_path: str | Path | None = None,
    *,
    expected_manifest_sha256: str | None = None,
    expected_train_indices_sha256: str | None = None,
    expected_split_seed: int | None = None,
    expected_num_images: int | None = None,
) -> tuple[v2.Compose, v2.Compose]:
    """Resolve normalization and build ``(train_transform, eval_transform)`` from ``cfg``."""
    norm = resolve_normalization(
        cfg.data,
        stats_path,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_train_indices_sha256=expected_train_indices_sha256,
        expected_split_seed=expected_split_seed,
        expected_num_images=expected_num_images,
    )
    return (
        build_train_transform(cfg.data, cfg.augmentation, norm),
        build_eval_transform(cfg.data, norm),
    )
