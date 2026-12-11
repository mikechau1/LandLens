"""Datasets and data utilities.

Public symbols are lazily re-exported via PEP 562 ``__getattr__`` so importing
torch-free submodules (such as ``landlens.data.stats`` or ``landlens.data.splits``)
does not eagerly pull in ``torch`` or sibling submodules.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from landlens.data.benchmark import (
        LoaderThroughput,
        measure_loader_throughput,
        measure_model_throughput,
    )
    from landlens.data.dataset import DataError, EuroSATDataset, Sample
    from landlens.data.eurosat import CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES
    from landlens.data.loaders import DataLoaders, build_dataloaders, build_datasets
    from landlens.data.splits import (
        DEFAULT_SPLIT_PATH,
        Manifest,
        SplitError,
        SplitSpec,
        load_split_spec,
        scan_manifest,
    )
    from landlens.data.stats import DEFAULT_STATS_PATH, ChannelStats, StatsError, load_stats
    from landlens.data.synthetic import SyntheticImageDataset
    from landlens.data.transforms import (
        NormalizationStats,
        RandomRot90,
        build_eval_transform,
        build_train_transform,
        build_transforms,
        resolve_normalization,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "DataError": ("landlens.data.dataset", "DataError"),
    "Sample": ("landlens.data.dataset", "Sample"),
    "EuroSATDataset": ("landlens.data.dataset", "EuroSATDataset"),
    "DataLoaders": ("landlens.data.loaders", "DataLoaders"),
    "build_datasets": ("landlens.data.loaders", "build_datasets"),
    "build_dataloaders": ("landlens.data.loaders", "build_dataloaders"),
    "LoaderThroughput": ("landlens.data.benchmark", "LoaderThroughput"),
    "measure_loader_throughput": ("landlens.data.benchmark", "measure_loader_throughput"),
    "measure_model_throughput": ("landlens.data.benchmark", "measure_model_throughput"),
    "CLASS_NAMES": ("landlens.data.eurosat", "CLASS_NAMES"),
    "CLASS_TO_IDX": ("landlens.data.eurosat", "CLASS_TO_IDX"),
    "NUM_CLASSES": ("landlens.data.eurosat", "NUM_CLASSES"),
    "Manifest": ("landlens.data.splits", "Manifest"),
    "SplitSpec": ("landlens.data.splits", "SplitSpec"),
    "SplitError": ("landlens.data.splits", "SplitError"),
    "scan_manifest": ("landlens.data.splits", "scan_manifest"),
    "load_split_spec": ("landlens.data.splits", "load_split_spec"),
    "DEFAULT_SPLIT_PATH": ("landlens.data.splits", "DEFAULT_SPLIT_PATH"),
    "ChannelStats": ("landlens.data.stats", "ChannelStats"),
    "StatsError": ("landlens.data.stats", "StatsError"),
    "load_stats": ("landlens.data.stats", "load_stats"),
    "DEFAULT_STATS_PATH": ("landlens.data.stats", "DEFAULT_STATS_PATH"),
    "NormalizationStats": ("landlens.data.transforms", "NormalizationStats"),
    "resolve_normalization": ("landlens.data.transforms", "resolve_normalization"),
    "RandomRot90": ("landlens.data.transforms", "RandomRot90"),
    "build_train_transform": ("landlens.data.transforms", "build_train_transform"),
    "build_eval_transform": ("landlens.data.transforms", "build_eval_transform"),
    "build_transforms": ("landlens.data.transforms", "build_transforms"),
    "SyntheticImageDataset": ("landlens.data.synthetic", "SyntheticImageDataset"),
}

__all__ = [
    "CLASS_NAMES",
    "CLASS_TO_IDX",
    "DEFAULT_SPLIT_PATH",
    "DEFAULT_STATS_PATH",
    "NUM_CLASSES",
    "ChannelStats",
    "DataError",
    "DataLoaders",
    "EuroSATDataset",
    "LoaderThroughput",
    "Manifest",
    "NormalizationStats",
    "RandomRot90",
    "Sample",
    "SplitError",
    "SplitSpec",
    "StatsError",
    "SyntheticImageDataset",
    "build_dataloaders",
    "build_datasets",
    "build_eval_transform",
    "build_train_transform",
    "build_transforms",
    "load_split_spec",
    "load_stats",
    "measure_loader_throughput",
    "measure_model_throughput",
    "resolve_normalization",
    "scan_manifest",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *__all__])
