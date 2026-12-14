"""Dataset and DataLoader factory for LandLens EuroSAT experiments."""

from collections.abc import Sequence, Sized
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch.utils.data import DataLoader

from landlens.config import Config
from landlens.data.dataset import DataError, EuroSATDataset, Sample
from landlens.data.splits import (
    REPO_ROOT,
    Manifest,
    SplitError,
    SplitSpec,
    default_image_dir,
    load_split_spec,
    resolve_default_split_path,
    scan_manifest,
)
from landlens.data.stats import StatsError
from landlens.data.transforms import (
    NormalizationStats,
    build_eval_transform,
    build_train_transform,
    resolve_normalization,
)
from landlens.seed import seeded_loader_kwargs

SplitName = Literal["train", "val", "test"]

_DOWNLOAD_HINT = "Run `python scripts/download_data.py` to download and verify the EuroSAT dataset."


def _portable_path(path: Path) -> str:
    """Return a repo-relative POSIX path when inside ``REPO_ROOT``, else basename only."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


@dataclass(frozen=True, slots=True)
class DataLoaders:
    """Bundle of train/val/(optional test) DataLoaders and data provenance metadata."""

    train: DataLoader[tuple[torch.Tensor, int]]
    val: DataLoader[tuple[torch.Tensor, int]]
    test: DataLoader[tuple[torch.Tensor, int]] | None
    class_names: tuple[str, ...]
    normalization: NormalizationStats
    split_path: Path
    manifest_sha256: str
    train_indices_sha256: str = ""
    split_seed: int = 42
    train_fraction: float = 1.0
    image_size: int = 64

    def sizes(self) -> dict[str, int]:
        """Return dataset sizes for all constructed splits."""
        result: dict[str, int] = {
            "train": len(cast(Sized, self.train.dataset)),
            "val": len(cast(Sized, self.val.dataset)),
        }
        if self.test is not None:
            result["test"] = len(cast(Sized, self.test.dataset))
        return result

    def provenance(self) -> dict[str, Any]:
        """Return a JSON-serializable, portable provenance summary for checkpoints/meta.json."""
        return {
            "sizes": self.sizes(),
            "class_names": list(self.class_names),
            "normalization": self.normalization.to_dict(),
            "manifest_sha256": self.manifest_sha256,
            "train_indices_sha256": self.train_indices_sha256,
            "split_seed": self.split_seed,
            "train_fraction": self.train_fraction,
            "image_size": self.image_size,
            "split_path": _portable_path(self.split_path),
        }


def _use_cuda(cfg_device: str, device: torch.device | str | None) -> bool:
    """Return True iff the resolved target device is CUDA and CUDA is available."""
    if not torch.cuda.is_available():
        return False
    target = cfg_device if device is None else device
    if isinstance(target, torch.device):
        return target.type == "cuda"
    if target == "auto":
        return True
    return target.startswith("cuda")


def _make_samples(manifest: Manifest, indices: Sequence[int]) -> tuple[Sample, ...]:
    """Convert manifest indices into a tuple of spawn-picklable ``Sample`` records."""
    fs_paths = manifest.fs_paths
    return tuple(
        Sample(
            manifest.paths[i],
            manifest.labels[i],
            fs_paths[i] if fs_paths[i] != manifest.paths[i] else None,
        )
        for i in indices
    )


def build_datasets(
    cfg: Config,
    *,
    include_test: bool = False,
    split_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    check_files: bool = True,
) -> tuple[dict[SplitName, EuroSATDataset], NormalizationStats, SplitSpec]:
    """Build validated train, val, and (optionally) test ``EuroSATDataset`` instances."""
    img_dir = default_image_dir(cfg.data.root)
    if not img_dir.is_dir():
        raise DataError(f"EuroSAT image directory not found: {img_dir}. {_DOWNLOAD_HINT}")

    resolved_split_path = resolve_default_split_path() if split_path is None else Path(split_path)
    try:
        manifest = scan_manifest(img_dir)
        spec = load_split_spec(resolved_split_path)
        spec.check_config(cfg.data)
        spec.verify_manifest(manifest)
        train_indices = spec.train_subset(cfg.data.train_fraction)
    except SplitError as exc:
        raise DataError(str(exc)) from exc

    if len(spec.classes) != cfg.model.num_classes:
        raise DataError(
            f"Split has {len(spec.classes)} classes ({spec.classes}), "
            f"but config specifies model.num_classes={cfg.model.num_classes}"
        )

    try:
        norm = resolve_normalization(
            cfg.data,
            stats_path,
            expected_manifest_sha256=spec.manifest_sha256,
            expected_train_indices_sha256=spec.train_indices_sha256,
            expected_split_seed=spec.split_seed,
            expected_num_images=len(spec.indices("train")),
        )
    except (StatsError, ValueError) as exc:
        raise DataError(str(exc)) from exc

    train_tf = build_train_transform(cfg.data, cfg.augmentation, norm)
    eval_tf = build_eval_transform(cfg.data, norm)

    datasets: dict[SplitName, EuroSATDataset] = {
        "train": EuroSATDataset(
            img_dir,
            _make_samples(manifest, train_indices),
            transform=train_tf,
            check_files=check_files,
        ),
        "val": EuroSATDataset(
            img_dir,
            _make_samples(manifest, spec.indices("val")),
            transform=eval_tf,
            check_files=check_files,
        ),
    }
    if include_test:
        datasets["test"] = EuroSATDataset(
            img_dir,
            _make_samples(manifest, spec.indices("test")),
            transform=eval_tf,
            check_files=check_files,
        )

    return datasets, norm, spec


def _make_dataloader(
    dataset: EuroSATDataset,
    *,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    seed: int,
) -> DataLoader[tuple[torch.Tensor, int]]:
    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs["multiprocessing_context"] = "spawn"
        worker_kwargs["persistent_workers"] = persistent_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **seeded_loader_kwargs(seed),
        **worker_kwargs,
    )


def build_dataloaders(
    cfg: Config,
    *,
    include_test: bool = False,
    device: torch.device | str | None = None,
    eval_batch_size: int | None = None,
    split_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    check_files: bool = True,
) -> DataLoaders:
    """Build reproducible train, val, and (optionally) test ``DataLoader`` instances.

    Does not call ``set_seed``; callers own global RNG seeding. Each loader receives
    a fresh ``seeded_loader_kwargs(cfg.seed)`` so iterating ``val`` or ``test`` never
    mutates PyTorch's global RNG state.
    """
    if eval_batch_size is not None and (isinstance(eval_batch_size, bool) or eval_batch_size < 1):
        raise DataError(f"eval_batch_size must be an int >= 1, got {eval_batch_size!r}")

    datasets, norm, spec = build_datasets(
        cfg,
        include_test=include_test,
        split_path=split_path,
        stats_path=stats_path,
        check_files=check_files,
    )

    resolved_split_path = resolve_default_split_path() if split_path is None else Path(split_path)
    use_cuda = _use_cuda(cfg.train.device, device)
    num_workers = cfg.data.num_workers
    train_bs = cfg.train.batch_size
    eval_bs = train_bs if eval_batch_size is None else eval_batch_size

    train_ds = datasets["train"]
    train_drop_last = len(train_ds) > 1 and len(train_ds) % train_bs == 1

    train_loader = _make_dataloader(
        train_ds,
        batch_size=train_bs,
        shuffle=True,
        drop_last=train_drop_last,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=True,
        seed=cfg.seed,
    )
    val_loader = _make_dataloader(
        datasets["val"],
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=True,
        seed=cfg.seed,
    )
    test_loader: DataLoader[tuple[torch.Tensor, int]] | None = None
    if include_test:
        test_loader = _make_dataloader(
            datasets["test"],
            batch_size=eval_bs,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=use_cuda,
            persistent_workers=False,
            seed=cfg.seed,
        )

    return DataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        class_names=spec.classes,
        normalization=norm,
        split_path=resolved_split_path,
        manifest_sha256=spec.manifest_sha256,
        train_indices_sha256=spec.train_indices_sha256,
        split_seed=spec.split_seed,
        train_fraction=cfg.data.train_fraction,
        image_size=cfg.data.image_size,
    )
