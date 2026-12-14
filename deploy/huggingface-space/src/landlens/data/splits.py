"""Deterministic, torch-free stratified dataset splits, nested training subsets, and manifest verification."""

from __future__ import annotations

import bisect
import hashlib
import importlib.resources
import itertools
import json
import math
import os
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from landlens._validation import check_seed
from landlens.config import DataConfig
from landlens.naming import fraction_to_percent

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPLIT_FILENAME = "eurosat_70_15_15.json"
DEFAULT_SPLIT_PATH = REPO_ROOT / "splits" / DEFAULT_SPLIT_FILENAME


def resolve_default_split_path() -> Path:
    """Resolve the default split file across editable checkouts, ``LANDLENS_ROOT``, and wheels."""
    env_root = os.environ.get("LANDLENS_ROOT")
    if env_root:
        candidate = Path(env_root) / "splits" / DEFAULT_SPLIT_FILENAME
        if candidate.is_file():
            return candidate
    if DEFAULT_SPLIT_PATH.is_file():
        return DEFAULT_SPLIT_PATH
    try:
        bundled = importlib.resources.files("landlens.data").joinpath(
            "_bundled", DEFAULT_SPLIT_FILENAME
        )
        bundled_path = Path(str(bundled))
        if bundled_path.is_file():
            return bundled_path
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        pass
    return DEFAULT_SPLIT_PATH


SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
DEFAULT_SUBSET_PERCENTS: tuple[int, ...] = (10, 50, 100)
SCHEMA_VERSION = 1
METHOD = "sha256-rank-v1"
POLICY_TEXT = (
    "test split is reserved for one-time final evaluation; "
    "never used for training, tuning, calibration or threshold selection"
)

_HEX_CHARS = frozenset("0123456789abcdef")


class SplitError(ValueError):
    """Raised when scanning a dataset manifest or building/loading/validating splits fails."""


def default_image_dir(data_root: str | Path) -> Path:
    """Return the default EuroSAT RGB image directory under ``data_root``."""
    return Path(data_root) / "eurosat" / "2750"


def manifest_sha256(paths: Sequence[str]) -> str:
    """Compute a deterministic SHA-256 digest over a sequence of relative POSIX paths."""
    payload = ("\n".join(paths) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _check_seed_or_raise(seed: object, name: str = "seed") -> int:
    try:
        return check_seed(seed, name)
    except ValueError as exc:
        raise SplitError(str(exc)) from exc


@dataclass(frozen=True)
class Manifest:
    """Canonical, OS-independent listing of image paths and integer class labels.

    ``paths`` stores NFC-normalized POSIX paths used for sorting, hashing, and
    portable sample IDs. ``disk_paths`` preserves the raw on-disk relative paths
    so decomposed Unicode filenames on case-/form-sensitive filesystems remain
    readable.
    """

    classes: tuple[str, ...]
    paths: tuple[str, ...]
    labels: tuple[int, ...]
    disk_paths: tuple[str, ...] | None = None

    @property
    def fs_paths(self) -> tuple[str, ...]:
        """On-disk relative POSIX paths matching ``paths`` element-for-element."""
        return self.disk_paths if self.disk_paths is not None else self.paths

    @property
    def sha256(self) -> str:
        """SHA-256 fingerprint of ``paths``."""
        return manifest_sha256(self.paths)

    @property
    def class_counts(self) -> tuple[int, ...]:
        """Exact sample count per class index."""
        counts = [0] * len(self.classes)
        for label in self.labels:
            counts[label] += 1
        return tuple(counts)

    def __len__(self) -> int:
        return len(self.paths)


def scan_manifest(
    image_dir: str | Path,
    *,
    suffixes: tuple[str, ...] = (".jpg",),
) -> Manifest:
    """Scan ``image_dir/<class>/<file>`` into a canonical, codepoint-sorted ``Manifest``."""
    root = Path(image_dir)
    if not root.exists() or not root.is_dir():
        raise SplitError(f"Image directory does not exist or is not a directory: {root}")
    if not suffixes:
        raise SplitError("suffixes must be a non-empty tuple of file extensions")
    allowed_suffixes = tuple(s.lower() for s in suffixes)

    raw_class_dirs: list[tuple[str, Path]] = []
    seen_class_folded: dict[str, str] = {}
    for entry in root.iterdir():
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        cls_name = unicodedata.normalize("NFC", entry.name)
        folded_cls = cls_name.casefold()
        if folded_cls in seen_class_folded:
            raise SplitError(
                f"Duplicate class directory (case-insensitive): "
                f"{cls_name!r} conflicts with {seen_class_folded[folded_cls]!r}"
            )
        seen_class_folded[folded_cls] = cls_name
        raw_class_dirs.append((cls_name, entry))

    if not raw_class_dirs:
        raise SplitError(f"No class directories found under image directory: {root}")

    raw_class_dirs.sort(key=lambda pair: pair[0])

    classes: list[str] = []
    paths: list[str] = []
    disk_paths: list[str] = []
    labels: list[int] = []
    seen_path_folded: dict[str, str] = {}

    for label_idx, (cls_name, cls_dir) in enumerate(raw_class_dirs):
        cls_entries: list[tuple[str, str, str]] = []
        for item in cls_dir.iterdir():
            if item.is_dir():
                raise SplitError(
                    f"Unexpected subdirectory inside class folder {cls_dir}: {item.name!r}"
                )
            if item.name.startswith(".") or item.name.lower() == "thumbs.db":
                continue
            if not item.is_file() or item.suffix.lower() not in allowed_suffixes:
                continue
            fname = unicodedata.normalize("NFC", item.name)
            rel_path = unicodedata.normalize("NFC", f"{cls_name}/{fname}")
            raw_rel_path = f"{cls_dir.name}/{item.name}"
            folded = rel_path.casefold()
            if folded in seen_path_folded:
                raise SplitError(
                    f"Duplicate image path (case-insensitive): "
                    f"{rel_path!r} conflicts with {seen_path_folded[folded]!r}"
                )
            seen_path_folded[folded] = rel_path
            cls_entries.append((fname, rel_path, raw_rel_path))

        if not cls_entries:
            raise SplitError(
                f"Class directory {cls_dir} contains no files matching {allowed_suffixes}"
            )

        cls_entries.sort(key=lambda pair: pair[0])
        classes.append(cls_name)
        for _, rel_path, raw_rel_path in cls_entries:
            paths.append(rel_path)
            disk_paths.append(raw_rel_path)
            labels.append(label_idx)

    return Manifest(
        classes=tuple(classes),
        paths=tuple(paths),
        labels=tuple(labels),
        disk_paths=tuple(disk_paths),
    )


def allocate_counts(total: int, ratios: Sequence[float]) -> tuple[int, ...]:
    """Allocate ``total`` items across ``ratios`` using exact largest-remainder rounding."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise SplitError(f"total must be an int >= 1, got {total!r}")
    if not ratios:
        raise SplitError("ratios must be non-empty")

    fracs: list[Fraction] = []
    for idx, ratio in enumerate(ratios):
        if isinstance(ratio, bool) or not isinstance(ratio, int | float):
            raise SplitError(f"ratios[{idx}] must be a positive finite number, got {ratio!r}")
        fval = float(ratio)
        if not math.isfinite(fval) or fval <= 0.0:
            raise SplitError(f"ratios[{idx}] must be > 0 and finite, got {ratio!r}")
        frac = Fraction(fval).limit_denominator(10**6)
        if frac <= 0:
            raise SplitError(f"ratios[{idx}] is too small to represent positively: {ratio!r}")
        fracs.append(frac)

    if sum(fracs) != 1:
        raise SplitError(
            f"ratios must sum to 1 (exact after limit_denominator), got {list(ratios)!r}"
        )

    exact = [frac * total for frac in fracs]
    floors = [int(x) for x in exact]
    remainders = [x - fl for x, fl in zip(exact, floors, strict=True)]
    leftover = total - sum(floors)

    order = sorted(range(len(fracs)), key=lambda i: (-remainders[i], i))
    for i in order[:leftover]:
        floors[i] += 1

    if any(count < 1 for count in floors):
        raise SplitError(
            f"Cannot allocate {total} samples across ratios {list(ratios)!r} without a zero count: "
            f"{tuple(floors)}"
        )
    return tuple(floors)


def _rank_key(path: str, seed: int, purpose: str) -> bytes:
    """Return a deterministic SHA-256 sort key for ``path`` under ``(purpose, seed)``."""
    return hashlib.sha256(f"{purpose}\0{seed}\0{path}".encode()).digest()


def stratified_split(
    manifest: Manifest,
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, tuple[int, ...]]:
    """Compute a deterministic, class-stratified train/val/test split of ``manifest``."""
    _check_seed_or_raise(seed, "seed")
    if len(ratios) != len(SPLIT_NAMES):
        raise SplitError(f"ratios must have length {len(SPLIT_NAMES)}, got {len(ratios)}")
    if len(manifest) == 0 or not manifest.classes:
        raise SplitError("manifest must be non-empty")
    if len(manifest.paths) != len(manifest.labels):
        raise SplitError("manifest paths and labels must have equal length")

    by_class: list[list[int]] = [[] for _ in range(len(manifest.classes))]
    for idx, label in enumerate(manifest.labels):
        by_class[label].append(idx)

    split_buckets: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    for cls_indices in by_class:
        n_train, n_val, _n_test = allocate_counts(len(cls_indices), ratios)
        ranked = sorted(cls_indices, key=lambda i: _rank_key(manifest.paths[i], seed, "split"))
        split_buckets["train"].extend(ranked[:n_train])
        split_buckets["val"].extend(ranked[n_train : n_train + n_val])
        split_buckets["test"].extend(ranked[n_train + n_val :])

    return {name: tuple(sorted(split_buckets[name])) for name in SPLIT_NAMES}


def subset_count(n: int, percent: int) -> int:
    """Return exact round-half-up sample count for ``percent``% of ``n`` (at least 1)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise SplitError(f"n must be an int >= 1, got {n!r}")
    if isinstance(percent, bool) or not isinstance(percent, int) or not 1 <= percent <= 100:
        raise SplitError(f"percent must be an int in [1, 100], got {percent!r}")
    return max(1, int(Fraction(n * percent, 100) + Fraction(1, 2)))


def nested_subsets(
    manifest: Manifest,
    train: Sequence[int],
    percents: Sequence[int] = DEFAULT_SUBSET_PERCENTS,
    seed: int = 42,
) -> dict[int, tuple[int, ...]]:
    """Build strictly nested, class-stratified training subsets from ``train``.

    Per-class indices are ranked by an independent ``"subset"`` SHA-256 stream and sliced
    as prefixes, guaranteeing ``subset(p1) ⊆ subset(p2) ⊆ train`` for ``p1 < p2``.
    ``100`` is omitted from the returned mapping because it equals full ``train``.
    """
    _check_seed_or_raise(seed, "seed")
    if len(manifest) == 0 or not manifest.classes:
        raise SplitError("manifest must be non-empty")
    if len(manifest.paths) != len(manifest.labels):
        raise SplitError("manifest paths and labels must have equal length")

    if not percents:
        raise SplitError("percents must be non-empty")
    validated_percents: list[int] = []
    seen_percents: set[int] = set()
    for pct in percents:
        if isinstance(pct, bool) or not isinstance(pct, int) or not 1 <= pct <= 100:
            raise SplitError(f"Each percent must be an int in [1, 100], got {pct!r}")
        if pct in seen_percents:
            raise SplitError(f"Duplicate percent {pct} in percents")
        seen_percents.add(pct)
        validated_percents.append(pct)

    by_class: list[list[int]] = [[] for _ in range(len(manifest.classes))]
    seen_train: set[int] = set()
    for idx in train:
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < len(manifest):
            raise SplitError(f"train contains invalid manifest index {idx!r}")
        if idx in seen_train:
            raise SplitError(f"train contains duplicate index {idx}")
        seen_train.add(idx)
        by_class[manifest.labels[idx]].append(idx)

    for cls_idx, cls_train in enumerate(by_class):
        if not cls_train:
            raise SplitError(f"train split has 0 samples for class {manifest.classes[cls_idx]!r}")

    ranked_by_class = [
        sorted(cls_train, key=lambda i: _rank_key(manifest.paths[i], seed, "subset"))
        for cls_train in by_class
    ]

    result: dict[int, tuple[int, ...]] = {}
    for pct in sorted(validated_percents):
        if pct == 100:
            continue
        chosen: list[int] = []
        for ranked in ranked_by_class:
            k = subset_count(len(ranked), pct)
            chosen.extend(ranked[:k])
        result[pct] = tuple(sorted(chosen))
    return result


def _check_strictly_increasing_indices(
    seq: object,
    num_samples: int,
    label: str,
) -> tuple[int, ...]:
    if not isinstance(seq, tuple | list):
        raise SplitError(f"{label} must be a sequence of ints, got {type(seq).__name__}")
    prev: int | None = None
    out: list[int] = []
    for idx in seq:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise SplitError(f"{label} contains non-int index {idx!r}")
        if not 0 <= idx < num_samples:
            raise SplitError(f"{label} index {idx} out of range [0, {num_samples})")
        if prev is not None and idx <= prev:
            raise SplitError(
                f"{label} must be strictly increasing (unsorted or duplicate index at {idx})"
            )
        prev = idx
        out.append(idx)
    return tuple(out)


@dataclass(frozen=True)
class SplitSpec:
    """Validated dataset split and nested subset specification persisted as canonical JSON."""

    dataset: str
    split_seed: int
    ratios: tuple[float, float, float]
    classes: tuple[str, ...]
    class_counts: tuple[int, ...]
    manifest_sha256: str
    num_samples: int
    splits: Mapping[str, tuple[int, ...]]
    subsets: Mapping[int, tuple[int, ...]]
    policy: str = POLICY_TEXT

    def label_of(self, index: int) -> int:
        """Return the class index for manifest position ``index``."""
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < self.num_samples
        ):
            raise IndexError(f"Sample index {index!r} out of range [0, {self.num_samples})")
        ends = list(itertools.accumulate(self.class_counts))
        return bisect.bisect_right(ends, index)

    def indices(self, split: Literal["train", "val", "test"]) -> tuple[int, ...]:
        """Return the sorted manifest indices for ``split``."""
        if split not in self.splits:
            raise SplitError(f"Unknown split {split!r}; expected one of {SPLIT_NAMES}")
        return self.splits[split]

    def train_subset(self, train_fraction: float) -> tuple[int, ...]:
        """Return the sorted training indices for ``train_fraction`` (e.g. 0.1, 0.5, 1.0)."""
        try:
            pct = fraction_to_percent(train_fraction)
        except ValueError as exc:
            raise SplitError(str(exc)) from exc
        if pct == 100:
            return self.splits["train"]
        if pct not in self.subsets:
            available = sorted((*self.subsets.keys(), 100))
            raise SplitError(
                f"No training subset for {pct}% (train_fraction={train_fraction!r}); "
                f"available percents: {available}"
            )
        return self.subsets[pct]

    def check_config(self, data_cfg: DataConfig) -> None:
        """Verify that this split matches ``data_cfg`` (dataset, seed, and ratios)."""
        if self.dataset != data_cfg.dataset:
            raise SplitError(
                f"Split dataset {self.dataset!r} does not match config dataset {data_cfg.dataset!r}"
            )
        if self.split_seed != data_cfg.split_seed:
            raise SplitError(
                f"Split seed {self.split_seed} does not match config split_seed "
                f"{data_cfg.split_seed}"
            )
        if len(self.ratios) != len(data_cfg.split_ratios) or not all(
            math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
            for a, b in zip(self.ratios, data_cfg.split_ratios, strict=True)
        ):
            raise SplitError(
                f"Split ratios {self.ratios!r} do not match config split_ratios "
                f"{data_cfg.split_ratios!r}"
            )

    def verify_manifest(self, manifest: Manifest) -> None:
        """Verify that ``manifest`` matches this split's classes, counts, and SHA-256."""
        if manifest.classes != self.classes:
            raise SplitError(
                f"Manifest classes {manifest.classes!r} do not match split classes "
                f"{self.classes!r}. Regenerate with scripts/create_splits.py."
            )
        if manifest.class_counts != self.class_counts:
            raise SplitError(
                f"Manifest class counts {manifest.class_counts!r} do not match split counts "
                f"{self.class_counts!r}. Regenerate with scripts/create_splits.py."
            )
        if manifest.sha256 != self.manifest_sha256:
            raise SplitError(
                f"Manifest SHA-256 {manifest.sha256} does not match split manifest_sha256 "
                f"{self.manifest_sha256}. Regenerate with scripts/create_splits.py."
            )

    @property
    def train_indices_sha256(self) -> str:
        """SHA-256 digest of the sorted full training split indices."""
        payload = ",".join(str(idx) for idx in self.splits["train"]).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def validate(self) -> None:
        """Validate all structural, stratification, disjointness, and subset-nesting invariants."""
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise SplitError(f"dataset must be a non-empty string, got {self.dataset!r}")
        _check_seed_or_raise(self.split_seed, "split_seed")

        if not isinstance(self.ratios, tuple) or len(self.ratios) != len(SPLIT_NAMES):
            raise SplitError(
                f"ratios must be a {len(SPLIT_NAMES)}-tuple of floats, got {self.ratios!r}"
            )

        if not isinstance(self.classes, tuple) or not self.classes:
            raise SplitError("classes must be a non-empty tuple of class names")
        if any(not isinstance(c, str) or not c.strip() for c in self.classes):
            raise SplitError(f"classes must contain non-empty strings, got {self.classes!r}")
        if len(set(self.classes)) != len(self.classes):
            raise SplitError(f"classes must be unique, got {self.classes!r}")

        if not isinstance(self.class_counts, tuple) or len(self.class_counts) != len(self.classes):
            raise SplitError("class_counts must be a tuple matching len(classes)")
        for idx, count in enumerate(self.class_counts):
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise SplitError(f"class_counts[{idx}] must be an int >= 1, got {count!r}")

        if isinstance(self.num_samples, bool) or not isinstance(self.num_samples, int):
            raise SplitError(f"num_samples must be an int, got {self.num_samples!r}")
        if self.num_samples != sum(self.class_counts):
            raise SplitError(
                f"num_samples ({self.num_samples}) must equal sum(class_counts) "
                f"({sum(self.class_counts)})"
            )

        if (
            not isinstance(self.manifest_sha256, str)
            or len(self.manifest_sha256) != 64
            or any(ch not in _HEX_CHARS for ch in self.manifest_sha256)
        ):
            raise SplitError(
                f"manifest_sha256 must be a 64-character lowercase hex digest, "
                f"got {self.manifest_sha256!r}"
            )

        if not isinstance(self.policy, str) or not self.policy.strip():
            raise SplitError(f"policy must be a non-empty string, got {self.policy!r}")

        if not isinstance(self.splits, Mapping) or set(self.splits.keys()) != set(SPLIT_NAMES):
            raise SplitError(
                f"splits must have exact keys {SPLIT_NAMES}, got "
                f"{sorted(self.splits.keys()) if isinstance(self.splits, Mapping) else type(self.splits).__name__}"
            )

        checked_splits: dict[str, tuple[int, ...]] = {}
        seen: set[int] = set()
        for name in SPLIT_NAMES:
            idxs = _check_strictly_increasing_indices(
                self.splits[name], self.num_samples, f"splits[{name!r}]"
            )
            overlap = seen.intersection(idxs)
            if overlap:
                raise SplitError(
                    f"splits[{name!r}] overlaps with an earlier split on {len(overlap)} "
                    f"index(es) (first: {min(overlap)})"
                )
            seen.update(idxs)
            checked_splits[name] = idxs

        if len(seen) != self.num_samples:
            missing = self.num_samples - len(seen)
            raise SplitError(
                f"splits must cover all {self.num_samples} samples; missing {missing} index(es)"
            )

        ends = list(itertools.accumulate(self.class_counts))
        per_split_counts: dict[str, list[int]] = {
            name: [0] * len(self.classes) for name in SPLIT_NAMES
        }
        for name, idxs in checked_splits.items():
            counts = per_split_counts[name]
            for idx in idxs:
                counts[bisect.bisect_right(ends, idx)] += 1

        for cls_idx, cls_total in enumerate(self.class_counts):
            expected = allocate_counts(cls_total, self.ratios)
            actual = tuple(per_split_counts[name][cls_idx] for name in SPLIT_NAMES)
            if actual != expected:
                raise SplitError(
                    f"Class {self.classes[cls_idx]!r} (total={cls_total}) has split counts "
                    f"{actual}, expected {expected}"
                )

        if not isinstance(self.subsets, Mapping):
            raise SplitError(f"subsets must be a mapping, got {type(self.subsets).__name__}")

        for pct in self.subsets:
            if isinstance(pct, bool) or not isinstance(pct, int) or not 1 <= pct <= 99:
                raise SplitError(
                    f"subsets keys must be ints in [1, 99] (100 is implicit as train), got {pct!r}"
                )

        train_set = set(checked_splits["train"])
        train_class_counts = per_split_counts["train"]
        prev_set: set[int] | None = None
        prev_pct: int | None = None

        for pct in sorted(self.subsets.keys()):
            sub_idxs = _check_strictly_increasing_indices(
                self.subsets[pct], self.num_samples, f"subsets[{pct}]"
            )
            cur_set = set(sub_idxs)
            outside_train = cur_set - train_set
            if outside_train:
                raise SplitError(
                    f"subsets[{pct}] contains {len(outside_train)} index(es) not in train "
                    f"(first: {min(outside_train)})"
                )

            sub_counts = [0] * len(self.classes)
            for idx in sub_idxs:
                sub_counts[bisect.bisect_right(ends, idx)] += 1
            for cls_idx, cls_train_total in enumerate(train_class_counts):
                expected_sub = subset_count(cls_train_total, pct)
                if sub_counts[cls_idx] != expected_sub:
                    raise SplitError(
                        f"subsets[{pct}] class {self.classes[cls_idx]!r} has {sub_counts[cls_idx]} "
                        f"sample(s), expected {expected_sub}"
                    )

            if prev_set is not None and not prev_set.issubset(cur_set):
                missing_nested = prev_set - cur_set
                raise SplitError(
                    f"subsets[{prev_pct}] is not nested inside subsets[{pct}] "
                    f"({len(missing_nested)} index(es) missing, first: {min(missing_nested)})"
                )
            prev_set = cur_set
            prev_pct = pct


def build_split_spec(
    manifest: Manifest,
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    percents: Sequence[int] = DEFAULT_SUBSET_PERCENTS,
    dataset: str = "eurosat_rgb",
) -> SplitSpec:
    """Build and validate a ``SplitSpec`` (splits + nested training subsets) from ``manifest``."""
    splits = stratified_split(manifest, ratios=ratios, seed=seed)
    subsets = nested_subsets(manifest, splits["train"], percents=percents, seed=seed)
    spec = SplitSpec(
        dataset=dataset,
        split_seed=seed,
        ratios=tuple(float(r) for r in ratios),  # type: ignore[arg-type]
        classes=manifest.classes,
        class_counts=manifest.class_counts,
        manifest_sha256=manifest.sha256,
        num_samples=len(manifest),
        splits=MappingProxyType(splits),
        subsets=MappingProxyType(subsets),
    )
    spec.validate()
    return spec


def _compact_json_array(values: Sequence[int | float]) -> str:
    return json.dumps(list(values), separators=(",", ":"))


def dumps_split_spec(spec: SplitSpec) -> str:
    """Serialize ``spec`` to canonical JSON (2-space indent, single-line numeric arrays, LF)."""
    spec.validate()
    classes_lines = ",\n".join(f"    {json.dumps(cls, ensure_ascii=False)}" for cls in spec.classes)
    splits_lines = ",\n".join(
        f"    {json.dumps(name)}: {_compact_json_array(spec.splits[name])}" for name in SPLIT_NAMES
    )
    lines = [
        "{",
        f'  "schema_version": {SCHEMA_VERSION},',
        f'  "method": {json.dumps(METHOD)},',
        f'  "dataset": {json.dumps(spec.dataset, ensure_ascii=False)},',
        f'  "split_seed": {spec.split_seed},',
        f'  "ratios": {_compact_json_array(spec.ratios)},',
        '  "classes": [',
        classes_lines,
        "  ],",
        f'  "class_counts": {_compact_json_array(spec.class_counts)},',
        f'  "manifest_sha256": {json.dumps(spec.manifest_sha256)},',
        f'  "num_samples": {spec.num_samples},',
        f'  "policy": {json.dumps(spec.policy, ensure_ascii=False)},',
        '  "splits": {',
        splits_lines,
        "  },",
    ]
    if spec.subsets:
        subsets_lines = ",\n".join(
            f"    {json.dumps(str(pct))}: {_compact_json_array(spec.subsets[pct])}"
            for pct in sorted(spec.subsets.keys())
        )
        lines.extend(
            [
                '  "subsets": {',
                subsets_lines,
                "  }",
            ]
        )
    else:
        lines.append('  "subsets": {}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def save_split_spec(spec: SplitSpec, path: str | Path = DEFAULT_SPLIT_PATH) -> Path:
    """Write ``spec`` as canonical UTF-8 JSON with LF line endings and return the path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps_split_spec(spec)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return out_path


def _require_field(data: Mapping[str, Any], key: str) -> Any:
    if key not in data:
        raise SplitError(f"Split file is missing required key {key!r}")
    return data[key]


def load_split_spec(path: str | Path | None = None) -> SplitSpec:
    """Load and validate a ``SplitSpec`` from a JSON file."""
    src = resolve_default_split_path() if path is None else Path(path)
    try:
        raw_text = src.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SplitError(f"Cannot read split file {src}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SplitError(f"Invalid JSON in split file {src}: {exc}") from exc

    if not isinstance(data, dict):
        raise SplitError(f"Split file {src} must contain a JSON object, got {type(data).__name__}")

    schema_version = _require_field(data, "schema_version")
    if isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION:
        raise SplitError(
            f"Unsupported schema_version {schema_version!r} (expected {SCHEMA_VERSION})"
        )

    method = _require_field(data, "method")
    if method != METHOD:
        raise SplitError(f"Unsupported split method {method!r} (expected {METHOD!r})")

    raw_ratios = _require_field(data, "ratios")
    if not isinstance(raw_ratios, list) or len(raw_ratios) != len(SPLIT_NAMES):
        raise SplitError(f"ratios must be a list of length {len(SPLIT_NAMES)}, got {raw_ratios!r}")
    if any(isinstance(r, bool) or not isinstance(r, int | float) for r in raw_ratios):
        raise SplitError(f"ratios must contain numbers, got {raw_ratios!r}")
    ratios = (float(raw_ratios[0]), float(raw_ratios[1]), float(raw_ratios[2]))

    raw_classes = _require_field(data, "classes")
    if not isinstance(raw_classes, list):
        raise SplitError(f"classes must be a list, got {type(raw_classes).__name__}")

    raw_counts = _require_field(data, "class_counts")
    if not isinstance(raw_counts, list):
        raise SplitError(f"class_counts must be a list, got {type(raw_counts).__name__}")

    raw_splits = _require_field(data, "splits")
    if not isinstance(raw_splits, dict):
        raise SplitError(f"splits must be a JSON object, got {type(raw_splits).__name__}")
    splits: dict[str, tuple[int, ...]] = {}
    for key, val in raw_splits.items():
        if not isinstance(val, list):
            raise SplitError(f"splits[{key!r}] must be a list, got {type(val).__name__}")
        splits[key] = tuple(val)

    raw_subsets = _require_field(data, "subsets")
    if not isinstance(raw_subsets, dict):
        raise SplitError(f"subsets must be a JSON object, got {type(raw_subsets).__name__}")
    subsets: dict[int, tuple[int, ...]] = {}
    for key, val in raw_subsets.items():
        if (
            not isinstance(key, str)
            or not key.isascii()
            or not key.isdigit()
            or str(int(key)) != key
        ):
            raise SplitError(
                f"subsets key {key!r} must be a canonical decimal integer string (e.g. '10')"
            )
        if not isinstance(val, list):
            raise SplitError(f"subsets[{key!r}] must be a list, got {type(val).__name__}")
        subsets[int(key)] = tuple(val)

    spec = SplitSpec(
        dataset=_require_field(data, "dataset"),
        split_seed=_require_field(data, "split_seed"),
        ratios=ratios,
        classes=tuple(raw_classes),
        class_counts=tuple(raw_counts),
        manifest_sha256=_require_field(data, "manifest_sha256"),
        num_samples=_require_field(data, "num_samples"),
        splits=MappingProxyType(splits),
        subsets=MappingProxyType(subsets),
        policy=_require_field(data, "policy"),
    )
    spec.validate()
    return spec
