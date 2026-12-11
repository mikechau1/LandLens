"""Exploratory data analysis (EDA) utilities and figure generators for EuroSAT RGB.

All scanning and statistical accumulation runs in a single streaming pass over tiles so
peak memory stays bounded even across the full 27,000-image EuroSAT RGB dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from landlens.data.eurosat import (
    CLASS_INFO,
    CLASS_NAMES,
    CONFUSABLE_PAIRS,
    DATASET,
    IMAGE_SIZE,
    image_dir,
    manifest_path,
    read_manifest,
)

EDA_SCHEMA_VERSION = 1
DEFAULT_PNG_DPI = 110
_PNG_METADATA: dict[str, str | None] = {"Software": None}
_CHANNEL_COLORS: tuple[tuple[str, str], ...] = (
    ("R", "#d62728"),
    ("G", "#2ca02c"),
    ("B", "#1f77b4"),
)


def manifest_relpaths_sha256(relpaths: Sequence[str]) -> str:
    """Compute a deterministic SHA-256 fingerprint over ordered POSIX relpaths.

    Matches ``landlens.data.splits.manifest_sha256`` so EDA artifacts, split files,
    and training-statistics files share an identical manifest digest.
    """
    payload = ("\n".join(relpaths) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dhash64(img: np.ndarray | Image.Image) -> np.uint64:
    """Compute a 64-bit difference hash (dHash) packed in big-endian ``np.uint64``.

    Converts ``img`` to 8-bit grayscale (``"L"``), resizes to ``(9, 8)`` with box
    averaging, compares adjacent horizontal pixels (``arr[:, :-1] > arr[:, 1:]``),
    and packs the 64 comparison bits in row-major big-endian order.
    """
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img)
    elif isinstance(img, Image.Image):
        pil = img
    else:
        raise TypeError(f"Expected numpy.ndarray or PIL.Image.Image, got {type(img).__name__}")

    gray = pil if pil.mode == "L" else pil.convert("L")
    resized = gray.resize((9, 8), resample=Image.Resampling.BOX)
    arr = np.asarray(resized, dtype=np.uint8)
    bits = (arr[:, :-1] > arr[:, 1:]).reshape(-1)
    packed = np.packbits(bits, bitorder="big")
    return np.uint64(int.from_bytes(packed.tobytes(), byteorder="big", signed=False))


def hamming(a: np.ndarray | np.uint64 | int, b: np.ndarray | np.uint64 | int) -> np.ndarray:
    """Vectorized bitwise Hamming distance between 64-bit unsigned integer hashes."""
    a_u64 = np.asarray(a, dtype=np.uint64)
    b_u64 = np.asarray(b, dtype=np.uint64)
    return np.asarray(np.bitwise_count(np.bitwise_xor(a_u64, b_u64)))


def pixel_sha256(arr: np.ndarray) -> str:
    """Return the SHA-256 hex digest of contiguous decoded uint8 RGB pixel bytes."""
    contiguous = np.ascontiguousarray(arr, dtype=np.uint8)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


@dataclass
class RunningChannelStats:
    """Numerically stable float64 parallel-Welford accumulator over ``(H, W, 3)`` uint8 tiles."""

    count: int = 0
    num_images: int = 0
    _mean_255: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    _m2_255: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def update(self, arr: np.ndarray) -> None:
        """Incorporate one ``(H, W, 3)`` image array into the running statistics."""
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected array of shape (H, W, 3), got {arr.shape}")
        pixels = arr.reshape(-1, 3).astype(np.float64)
        n_b = int(pixels.shape[0])
        if n_b == 0:
            return

        mean_b = pixels.mean(axis=0)
        diff = pixels - mean_b
        m2_b = np.einsum("ij,ij->j", diff, diff)

        if self.count == 0:
            self._mean_255 = mean_b
            self._m2_255 = m2_b
            self.count = n_b
        else:
            n_a = self.count
            n_ab = n_a + n_b
            delta = mean_b - self._mean_255
            self._mean_255 = self._mean_255 + delta * (n_b / n_ab)
            self._m2_255 = self._m2_255 + m2_b + (delta**2) * (n_a * n_b / n_ab)
            self.count = n_ab

        self.num_images += 1

    @property
    def mean(self) -> np.ndarray:
        """Per-channel RGB mean on the ``[0, 1]`` scale."""
        if self.count == 0:
            return np.full(3, np.nan, dtype=np.float64)
        return self._mean_255 / 255.0

    @property
    def std(self) -> np.ndarray:
        """Per-channel RGB population standard deviation (``ddof=0``) on ``[0, 1]``."""
        if self.count == 0:
            return np.full(3, np.nan, dtype=np.float64)
        return np.sqrt(np.maximum(self._m2_255 / self.count, 0.0)) / 255.0


@dataclass
class ScanResult:
    """Aggregated single-pass EDA scan output over a EuroSAT dataset."""

    relpaths: list[str]
    labels: np.ndarray
    dhash: np.ndarray
    pixel_hash: list[str]
    img_mean: np.ndarray
    img_std: np.ndarray
    gray_std: np.ndarray
    class_hist: np.ndarray
    channel_stats: RunningChannelStats
    per_class_stats: list[RunningChannelStats]
    corrupt: list[str]
    wrong_size: list[str]
    wrong_mode: list[str]
    constant_images: list[str]


def scan_dataset(
    root: str | Path,
    manifest: pd.DataFrame | None = None,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    progress: bool = False,
) -> ScanResult:
    """Scan all manifest tiles in a single streaming pass without holding pixels in RAM.

    ``img_mean`` and ``img_std`` are stored on the ``[0, 1]`` scale; ``gray_std`` is on
    the ``[0, 255]`` uint8 luma scale to align with ``confirm_pairs(..., flat_std=2.0)``.
    """
    img_root = image_dir(root)
    if not img_root.is_dir():
        raise FileNotFoundError(f"EuroSAT image directory not found: {img_root}")

    if manifest is None:
        mpath = manifest_path(root)
        if not mpath.is_file():
            raise FileNotFoundError(f"EuroSAT manifest not found: {mpath}")
        df = read_manifest(mpath)
    else:
        df = manifest

    num_classes = len(class_names)
    if num_classes == 0:
        raise ValueError("class_names must be non-empty")

    total = len(df)
    relpaths: list[str] = []
    labels = np.empty(total, dtype=np.int64)
    dhashes = np.empty(total, dtype=np.uint64)
    pixel_hashes: list[str] = []
    img_mean = np.empty((total, 3), dtype=np.float64)
    img_std = np.empty((total, 3), dtype=np.float64)
    gray_std = np.empty(total, dtype=np.float64)
    class_hist = np.zeros((num_classes, 3, 256), dtype=np.int64)
    channel_stats = RunningChannelStats()
    per_class_stats = [RunningChannelStats() for _ in range(num_classes)]

    corrupt: list[str] = []
    wrong_size: list[str] = []
    wrong_mode: list[str] = []
    constant_images: list[str] = []

    relpath_col = df["relpath"].tolist()
    label_col = df["label"].tolist()
    iterator = zip(relpath_col, label_col, strict=True)
    if progress:
        iterator = tqdm(iterator, total=total, desc="Scanning EuroSAT tiles")

    valid_idx = 0
    for relpath, raw_label in iterator:
        label = int(raw_label)
        if label < 0 or label >= num_classes:
            raise ValueError(f"Label {label} for {relpath!r} out of range [0, {num_classes})")

        tile_path = img_root / relpath
        try:
            with Image.open(tile_path) as im:
                im.load()
                if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                    wrong_size.append(relpath)
                if im.mode != "RGB":
                    wrong_mode.append(relpath)
                rgb_im = im if im.mode == "RGB" else im.convert("RGB")
                gray_im = rgb_im.convert("L")
                arr = np.asarray(rgb_im, dtype=np.uint8)
                gray_arr = np.asarray(gray_im, dtype=np.float64)
                tile_dhash = dhash64(gray_im)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError):
            corrupt.append(relpath)
            continue

        g_std = float(gray_arr.std())
        p_hash = pixel_sha256(arr)

        channel_stats.update(arr)
        per_class_stats[label].update(arr)

        flat_rgb = arr.reshape(-1, 3)
        img_mean[valid_idx] = flat_rgb.mean(axis=0, dtype=np.float64) / 255.0
        img_std[valid_idx] = flat_rgb.std(axis=0, dtype=np.float64) / 255.0
        gray_std[valid_idx] = g_std
        labels[valid_idx] = label
        dhashes[valid_idx] = tile_dhash
        relpaths.append(relpath)
        pixel_hashes.append(p_hash)

        for c in range(3):
            class_hist[label, c] += np.bincount(flat_rgb[:, c], minlength=256)

        if bool(np.all(arr == arr[0, 0])):
            constant_images.append(relpath)

        valid_idx += 1

    return ScanResult(
        relpaths=relpaths,
        labels=labels[:valid_idx],
        dhash=dhashes[:valid_idx],
        pixel_hash=pixel_hashes,
        img_mean=img_mean[:valid_idx],
        img_std=img_std[:valid_idx],
        gray_std=gray_std[:valid_idx],
        class_hist=class_hist,
        channel_stats=channel_stats,
        per_class_stats=per_class_stats,
        corrupt=corrupt,
        wrong_size=wrong_size,
        wrong_mode=wrong_mode,
        constant_images=constant_images,
    )


def find_exact_duplicates(
    pixel_hash: Sequence[str],
    relpaths: Sequence[str],
) -> list[list[str]]:
    """Return deterministic sorted groups (size >= 2) of pixel-identical tiles."""
    if len(pixel_hash) != len(relpaths):
        raise ValueError(
            f"Length mismatch: pixel_hash has {len(pixel_hash)} entries, "
            f"relpaths has {len(relpaths)}"
        )

    buckets: dict[str, list[str]] = defaultdict(list)
    for digest, relpath in zip(pixel_hash, relpaths, strict=True):
        buckets[digest].append(relpath)

    groups = [sorted(paths) for paths in buckets.values() if len(paths) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


def find_near_duplicates(
    hashes: np.ndarray,
    *,
    max_hamming: int = 2,
    chunk: int = 1024,
) -> list[tuple[int, int, int]]:
    """Find all strict upper-triangle index pairs ``(i, j, dist)`` with ``hamming <= max_hamming``."""
    h = np.asarray(hashes, dtype=np.uint64)
    if h.ndim != 1:
        raise ValueError(f"Expected 1D hash array, got shape {h.shape}")
    if (
        isinstance(max_hamming, bool)
        or not isinstance(max_hamming, int)
        or not 0 <= max_hamming <= 63
    ):
        raise ValueError(f"max_hamming must be an int in [0, 63], got {max_hamming!r}")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk!r}")

    n = int(h.shape[0])
    pairs: list[tuple[int, int, int]] = []
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        a = h[i0:i1, None]
        for j0 in range(i0, n, chunk):
            j1 = min(j0 + chunk, n)
            b = h[None, j0:j1]
            dists = hamming(a, b)
            mask = dists <= max_hamming
            if i0 == j0:
                mask &= np.triu(np.ones_like(mask, dtype=bool), k=1)
            rows, cols = np.nonzero(mask)
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
                pairs.append((i0 + r, j0 + c, int(dists[r, c])))

    pairs.sort(key=lambda item: (item[0], item[1]))
    return pairs


def confirm_pairs(
    pairs: Sequence[tuple[int, int, int]],
    load_fn: Callable[[int], np.ndarray],
    gray_std: np.ndarray,
    *,
    max_mae: float = 4.0,
    flat_std: float = 2.0,
) -> list[tuple[int, int, float]]:
    """Confirm candidate duplicate pairs via pixel MAE on ``[0, 255]``.

    Skips any pair where either tile is flat/near-uniform (``gray_std < flat_std``),
    preventing flat open-water or uniform-canopy tiles from chaining through a single
    slightly textured tile into spurious union-find clusters.
    """
    if isinstance(max_mae, bool) or not math.isfinite(max_mae) or max_mae < 0.0:
        raise ValueError(f"max_mae must be a finite float >= 0, got {max_mae!r}")
    if isinstance(flat_std, bool) or not math.isfinite(flat_std) or flat_std < 0.0:
        raise ValueError(f"flat_std must be a finite float >= 0, got {flat_std!r}")

    @lru_cache(maxsize=2048)
    def _cached_load(index: int) -> np.ndarray:
        return np.asarray(load_fn(index), dtype=np.int16)

    confirmed: list[tuple[int, int, float]] = []
    for i, j, _dist in pairs:
        if float(gray_std[i]) < flat_std or float(gray_std[j]) < flat_std:
            continue
        arr_i = _cached_load(int(i))
        arr_j = _cached_load(int(j))
        if arr_i.shape != arr_j.shape:
            continue
        mae = float(np.abs(arr_i - arr_j).mean())
        if mae <= max_mae:
            lo, hi = (int(i), int(j)) if i < j else (int(j), int(i))
            confirmed.append((lo, hi, mae))

    confirmed.sort(key=lambda item: (item[0], item[1]))
    return confirmed


def group_pairs(pairs: Sequence[tuple[int, int, Any]], n: int) -> list[list[int]]:
    """Group connected index pairs via union-find into sorted components of size >= 2."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0 or not pairs:
        return []

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for pair in pairs:
        i, j = int(pair[0]), int(pair[1])
        if i < 0 or i >= n or j < 0 or j >= n:
            raise ValueError(f"Pair index ({i}, {j}) out of range [0, {n})")
        _union(i, j)

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        components[_find(idx)].append(idx)

    groups = [sorted(members) for members in components.values() if len(members) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


def class_hist_distance(class_hist: np.ndarray) -> np.ndarray:
    """Compute the symmetric ``(C, C)`` Bhattacharyya distance matrix over per-class RGB histograms."""
    hist = np.asarray(class_hist, dtype=np.float64)
    if hist.ndim != 3 or hist.shape[1] != 3:
        raise ValueError(f"Expected class_hist of shape (C, 3, B), got {hist.shape}")

    num_classes = hist.shape[0]
    totals = hist.sum(axis=2, keepdims=True)
    probs = np.divide(hist, totals, out=np.zeros_like(hist), where=totals > 0.0)

    dist = np.zeros((num_classes, num_classes), dtype=np.float64)
    for c in range(3):
        sqrt_p = np.sqrt(np.maximum(probs[:, c, :], 0.0))
        bc = sqrt_p @ sqrt_p.T
        bc = np.clip(bc, 1e-12, 1.0)
        dist += -np.log(bc)

    dist /= 3.0
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return dist


def load_duplicate_groups(path: str | Path) -> list[list[str]]:
    """Load and validate relpath duplicate groups from a ``duplicate_groups.json`` artifact."""
    json_path = Path(path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "groups" not in data:
        raise ValueError(f"Invalid duplicate groups JSON at {json_path}: missing 'groups' key")

    raw_groups = data["groups"]
    if not isinstance(raw_groups, list):
        raise ValueError(f"Invalid duplicate groups JSON at {json_path}: 'groups' must be a list")

    groups: list[list[str]] = []
    for idx, grp in enumerate(raw_groups):
        if not isinstance(grp, list) or not all(isinstance(item, str) for item in grp):
            raise ValueError(f"Invalid group at index {idx} in {json_path}: expected list[str]")
        groups.append(list(grp))
    return groups


def _combine_groups_as_relpaths(
    exact_groups: Sequence[Sequence[str]],
    confirmed_near_pairs: Sequence[tuple[int, int, Any]],
    relpaths: Sequence[str],
) -> tuple[list[list[str]], list[list[str]]]:
    """Return ``(near_groups_relpaths, combined_groups_relpaths)``."""
    n = len(relpaths)
    relpath_to_idx = {rp: idx for idx, rp in enumerate(relpaths)}

    near_idx_groups = group_pairs(confirmed_near_pairs, n)
    near_groups = [sorted(relpaths[i] for i in grp) for grp in near_idx_groups]
    near_groups.sort(key=lambda g: g[0])

    combined_pairs: list[tuple[int, int, float]] = [
        (int(i), int(j), float(mae)) for i, j, mae in confirmed_near_pairs
    ]
    for grp in exact_groups:
        if len(grp) >= 2:
            anchor = relpath_to_idx[grp[0]]
            for member in grp[1:]:
                combined_pairs.append((anchor, relpath_to_idx[member], 0.0))

    combined_idx_groups = group_pairs(combined_pairs, n)
    combined_groups = [sorted(relpaths[i] for i in grp) for grp in combined_idx_groups]
    combined_groups.sort(key=lambda g: g[0])
    return near_groups, combined_groups


def _compute_cross_split_overlap(
    groups: Sequence[Sequence[str]],
    exact_groups: Sequence[Sequence[str]],
    confirmed_near_pairs: Sequence[tuple[int, int, Any]],
    scanned_relpaths: Sequence[str],
    manifest_relpaths: Sequence[str],
    expected_manifest_sha256: str,
    split_path: str | Path,
) -> dict[str, Any] | None:
    """Count duplicate groups and direct held-out matches spanning splits when split JSON matches."""
    sp = Path(split_path)
    if not sp.is_file():
        return None

    data = json.loads(sp.read_text(encoding="utf-8"))
    if data.get("manifest_sha256") != expected_manifest_sha256:
        return None

    splits_map: dict[str, list[int]] = data.get("splits", {})
    relpath_to_split: dict[str, str] = {}
    for split_name, indices in splits_map.items():
        for idx in indices:
            if 0 <= idx < len(manifest_relpaths):
                relpath_to_split[manifest_relpaths[idx]] = split_name

    def _summarize(group_list: Sequence[Sequence[str]]) -> tuple[int, int, dict[str, int]]:
        spanning = 0
        spanning_tiles = 0
        combo_counts: dict[str, int] = defaultdict(int)
        for grp in group_list:
            present = sorted({relpath_to_split[rp] for rp in grp if rp in relpath_to_split})
            if len(present) >= 2:
                spanning += 1
                spanning_tiles += len(grp)
                combo_counts["+".join(present)] += 1
        return spanning, spanning_tiles, dict(sorted(combo_counts.items()))

    spanning_combined, spanning_tiles, combo_counts = _summarize(groups)
    spanning_exact, _, _ = _summarize(exact_groups)

    direct_val_tiles: set[str] = set()
    direct_test_tiles: set[str] = set()
    direct_train_val_pairs = 0
    direct_train_test_pairs = 0

    for i, j, _mae in confirmed_near_pairs:
        rp_i = scanned_relpaths[int(i)]
        rp_j = scanned_relpaths[int(j)]
        sp_i = relpath_to_split.get(rp_i)
        sp_j = relpath_to_split.get(rp_j)
        if sp_i == "train" and sp_j == "val":
            direct_val_tiles.add(rp_j)
            direct_train_val_pairs += 1
        elif sp_j == "train" and sp_i == "val":
            direct_val_tiles.add(rp_i)
            direct_train_val_pairs += 1
        elif sp_i == "train" and sp_j == "test":
            direct_test_tiles.add(rp_j)
            direct_train_test_pairs += 1
        elif sp_j == "train" and sp_i == "test":
            direct_test_tiles.add(rp_i)
            direct_train_test_pairs += 1

    for grp in exact_groups:
        grp_splits = {rp: relpath_to_split.get(rp) for rp in grp}
        if "train" in grp_splits.values():
            for rp, sp_name in grp_splits.items():
                if sp_name == "val":
                    direct_val_tiles.add(rp)
                elif sp_name == "test":
                    direct_test_tiles.add(rp)

    return {
        "direct_train_test_pairs": direct_train_test_pairs,
        "direct_train_val_pairs": direct_train_val_pairs,
        "exact_groups_spanning_splits": spanning_exact,
        "groups_by_split_combination": combo_counts,
        "groups_spanning_splits": spanning_combined,
        "holdout_tiles_with_direct_train_match": {
            "test": len(direct_test_tiles),
            "val": len(direct_val_tiles),
        },
        "split_file": sp.as_posix() if not sp.is_absolute() else sp.name,
        "split_seed": data.get("split_seed"),
        "tiles_in_cross_split_groups": spanning_tiles,
    }


def build_duplicate_groups_payload(
    exact_groups: Sequence[Sequence[str]],
    confirmed_near_pairs: Sequence[tuple[int, int, float]],
    relpaths: Sequence[str],
    *,
    manifest_sha256: str | None = None,
    max_hamming: int = 2,
    max_mae: float = 4.0,
    flat_std: float = 2.0,
) -> dict[str, Any]:
    """Build the JSON-serializable payload for ``duplicate_groups.json``."""
    digest = manifest_sha256 or manifest_relpaths_sha256(relpaths)
    sorted_exact = sorted((sorted(grp) for grp in exact_groups), key=lambda g: g[0])
    near_groups, combined_groups = _combine_groups_as_relpaths(
        sorted_exact, confirmed_near_pairs, relpaths
    )
    return {
        "dataset": DATASET,
        "exact_groups": sorted_exact,
        "groups": combined_groups,
        "manifest_sha256": digest,
        "near_groups": near_groups,
        "num_exact_groups": len(sorted_exact),
        "num_groups": len(combined_groups),
        "num_near_groups": len(near_groups),
        "num_tiles_in_groups": sum(len(g) for g in combined_groups),
        "parameters": {
            "flat_std": float(flat_std),
            "max_hamming": int(max_hamming),
            "max_mae": float(max_mae),
        },
        "schema_version": EDA_SCHEMA_VERSION,
    }


def build_summary(
    scan: ScanResult,
    exact_groups: Sequence[Sequence[str]],
    near_candidate_pairs: Sequence[tuple[int, int, int]],
    confirmed_near_pairs: Sequence[tuple[int, int, float]],
    dist_matrix: np.ndarray,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    manifest_sha256: str | None = None,
    manifest_relpaths: Sequence[str] | None = None,
    max_hamming: int = 2,
    max_mae: float = 4.0,
    flat_std: float = 2.0,
    split_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable payload for ``eda_summary.json``."""
    full_relpaths = list(manifest_relpaths) if manifest_relpaths is not None else scan.relpaths
    digest = manifest_sha256 or manifest_relpaths_sha256(full_relpaths)
    num_classes = len(class_names)

    class_counts: dict[str, int] = {}
    for cls_idx, cls_name in enumerate(class_names):
        class_counts[cls_name] = int(np.sum(scan.labels == cls_idx))

    nonzero_counts = [c for c in class_counts.values() if c > 0]
    min_count = min(nonzero_counts) if nonzero_counts else 0
    max_count = max(nonzero_counts) if nonzero_counts else 0
    imbalance_ratio = (max_count / min_count) if min_count > 0 else 0.0

    per_class_channel: dict[str, dict[str, Any]] = {}
    for cls_idx, cls_name in enumerate(class_names):
        stats = scan.per_class_stats[cls_idx]
        if stats.count > 0:
            per_class_channel[cls_name] = {
                "mean": stats.mean.tolist(),
                "num_images": stats.num_images,
                "std": stats.std.tolist(),
            }
        else:
            per_class_channel[cls_name] = {
                "mean": [0.0, 0.0, 0.0],
                "num_images": 0,
                "std": [0.0, 0.0, 0.0],
            }

    flat_mask = scan.gray_std < flat_std
    flat_by_class = {
        cls_name: int(np.sum(flat_mask & (scan.labels == cls_idx)))
        for cls_idx, cls_name in enumerate(class_names)
    }

    if scan.gray_std.size > 0:
        q_vals = np.quantile(scan.gray_std, [0.0, 0.01, 0.05, 0.50, 0.95, 0.99, 1.0])
        gray_quantiles = {
            "min": float(q_vals[0]),
            "p01": float(q_vals[1]),
            "p05": float(q_vals[2]),
            "p50": float(q_vals[3]),
            "p95": float(q_vals[4]),
            "p99": float(q_vals[5]),
            "max": float(q_vals[6]),
        }
    else:
        gray_quantiles = {}

    near_groups, combined_groups = _combine_groups_as_relpaths(
        exact_groups, confirmed_near_pairs, scan.relpaths
    )
    relpath_to_class = {
        rp: class_names[int(lbl)] for rp, lbl in zip(scan.relpaths, scan.labels, strict=True)
    }
    cross_class_groups = sum(
        1 for grp in combined_groups if len({relpath_to_class[rp] for rp in grp}) > 1
    )

    cross_split_overlap: dict[str, Any] | None = None
    if split_path is not None:
        cross_split_overlap = _compute_cross_split_overlap(
            combined_groups,
            exact_groups,
            confirmed_near_pairs,
            scan.relpaths,
            full_relpaths,
            digest,
            split_path,
        )

    confusable_set = {tuple(sorted(pair)) for pair in CONFUSABLE_PAIRS}
    all_pairs: list[dict[str, Any]] = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            a, b = class_names[i], class_names[j]
            key = tuple(sorted((a, b)))
            all_pairs.append(
                {
                    "class_a": a,
                    "class_b": b,
                    "distance": float(dist_matrix[i, j]),
                    "in_confusable_pairs": key in confusable_set,
                }
            )
    all_pairs.sort(key=lambda item: (item["distance"], item["class_a"], item["class_b"]))

    pair_rank = {
        tuple(sorted((item["class_a"], item["class_b"]))): rank + 1
        for rank, item in enumerate(all_pairs)
    }
    name_to_idx = {name: idx for idx, name in enumerate(class_names)}
    confusable_summary: list[dict[str, Any]] = []
    for a, b in CONFUSABLE_PAIRS:
        if a in name_to_idx and b in name_to_idx:
            ia, ib = name_to_idx[a], name_to_idx[b]
            key = tuple(sorted((a, b)))
            confusable_summary.append(
                {
                    "class_a": a,
                    "class_b": b,
                    "distance": float(dist_matrix[ia, ib]),
                    "rank": pair_rank[key],
                }
            )

    overall_mean = (
        scan.channel_stats.mean.tolist() if scan.channel_stats.count > 0 else [0.0, 0.0, 0.0]
    )
    overall_std = (
        scan.channel_stats.std.tolist() if scan.channel_stats.count > 0 else [0.0, 0.0, 0.0]
    )

    return {
        "channel_stats": {
            "channel_order": ["R", "G", "B"],
            "mean": overall_mean,
            "per_class": per_class_channel,
            "pixel_scale": "uint8 / 255",
            "scope": "full_dataset_eda_only",
            "std": overall_std,
        },
        "class_balance": {
            "imbalance_ratio": float(imbalance_ratio),
            "max_count": max_count,
            "min_count": min_count,
        },
        "class_counts": class_counts,
        "class_names": list(class_names),
        "class_similarity": {
            "confusable_pairs": confusable_summary,
            "distance_matrix": dist_matrix.tolist(),
            "metric": "bhattacharyya_rgb_mean",
            "most_similar_pairs": all_pairs[:10],
        },
        "dataset": DATASET,
        "duplicates": {
            "combined_group_count": len(combined_groups),
            "combined_tile_count": sum(len(g) for g in combined_groups),
            "confirmed_near_pair_count": len(confirmed_near_pairs),
            "cross_class_group_count": cross_class_groups,
            "cross_split_overlap": cross_split_overlap,
            "exact_group_count": len(exact_groups),
            "exact_tile_count": sum(len(g) for g in exact_groups),
            "near_candidate_pair_count": len(near_candidate_pairs),
            "near_group_count": len(near_groups),
            "parameters": {
                "flat_std": float(flat_std),
                "max_hamming": int(max_hamming),
                "max_mae": float(max_mae),
            },
        },
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "manifest_sha256": digest,
        "num_classes": num_classes,
        "num_images": len(scan.relpaths) + len(scan.corrupt),
        "num_scanned": len(scan.relpaths),
        "quality": {
            "constant_image_count": len(scan.constant_images),
            "constant_images": sorted(scan.constant_images),
            "corrupt": sorted(scan.corrupt),
            "corrupt_count": len(scan.corrupt),
            "flat_tile_count": int(np.sum(flat_mask)),
            "flat_tile_threshold_std": float(flat_std),
            "flat_tiles_by_class": flat_by_class,
            "gray_std_quantiles": gray_quantiles,
            "wrong_mode": sorted(scan.wrong_mode),
            "wrong_mode_count": len(scan.wrong_mode),
            "wrong_size": sorted(scan.wrong_size),
            "wrong_size_count": len(scan.wrong_size),
        },
        "schema_version": EDA_SCHEMA_VERSION,
    }


def _normalize_for_json(obj: Any, *, ndigits: int = 6) -> Any:
    """Recursively convert numpy types and round finite floats for deterministic JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot be serialized to JSON: {val!r}")
        rounded = round(val, ndigits)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, np.ndarray):
        return _normalize_for_json(obj.tolist(), ndigits=ndigits)
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_json(v, ndigits=ndigits) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_normalize_for_json(v, ndigits=ndigits) for v in obj]
    raise TypeError(f"Unsupported type for JSON serialization: {type(obj).__name__}")


def write_json(obj: Any, path: str | Path) -> Path:
    """Write deterministic UTF-8 LF JSON (sorted keys, 2-space indent, floats rounded to 6 decimals)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_for_json(obj, ndigits=6)
    text = json.dumps(normalized, indent=2, sort_keys=True) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def _save_figure(fig: Figure, out: str | Path, *, dpi: int = DEFAULT_PNG_DPI) -> Path:
    """Render and save a Matplotlib ``Figure`` via the headless Agg backend."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(
        out_path,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        metadata=_PNG_METADATA,
        pil_kwargs={"optimize": True, "compress_level": 9},
    )
    return out_path


def plot_class_distribution(class_counts: Mapping[str, int], out: str | Path) -> Path:
    """Plot a horizontal bar chart of tile counts per class and save as PNG."""
    names = list(class_counts.keys())
    counts = [int(class_counts[name]) for name in names]
    total = sum(counts)
    mean_count = (total / len(counts)) if counts else 0.0

    fig = Figure(figsize=(9.0, 5.2))
    ax = fig.add_subplot(111)
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, counts, color="#2b6cb0", edgecolor="#1a365d", height=0.68)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Number of 64x64 RGB Tiles", fontsize=10)
    ax.set_title(
        f"EuroSAT RGB Class Distribution (N = {total:,})",
        fontsize=12,
        fontweight="bold",
        pad=18,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    if mean_count > 0:
        ax.axvline(
            mean_count,
            color="#c53030",
            linestyle="--",
            linewidth=1.3,
            label=f"Mean ({mean_count:,.0f})",
        )
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            frameon=True,
            fontsize=9,
        )

    max_val = max(counts) if counts else 1
    ax.set_xlim(0, max_val * 1.18)
    for bar, count in zip(bars, counts, strict=True):
        pct = (100.0 * count / total) if total > 0 else 0.0
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save_figure(fig, out)


def plot_sample_grid(
    root: str | Path,
    manifest: pd.DataFrame,
    out: str | Path,
    *,
    per_class: int = 8,
    seed: int = 0,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    """Plot a deterministic ``len(class_names) x per_class`` sample tile grid and save as PNG."""
    img_root = image_dir(root)
    rng = np.random.default_rng(seed)
    nrows = len(class_names)
    ncols = max(1, int(per_class))

    fig = Figure(figsize=(ncols * 0.56 + 1.4, nrows * 0.54 + 0.45))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    fig.suptitle(
        f"EuroSAT RGB Sample Tiles ({nrows} Classes x {ncols} Random Tiles, seed={seed})",
        fontsize=10.5,
        fontweight="bold",
        y=0.992,
    )

    for row_idx, cls_name in enumerate(class_names):
        cls_paths = manifest.loc[manifest["class_name"] == cls_name, "relpath"].tolist()
        if len(cls_paths) > ncols:
            chosen_indices = rng.choice(len(cls_paths), size=ncols, replace=False)
            chosen = [cls_paths[int(i)] for i in sorted(chosen_indices.tolist())]
        else:
            chosen = cls_paths

        for col_idx in range(ncols):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if col_idx < len(chosen):
                with Image.open(img_root / chosen[col_idx]) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                ax.imshow(arr, interpolation="nearest")
            else:
                ax.set_facecolor("#f7fafc")

            if col_idx == 0:
                ax.set_ylabel(
                    cls_name,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=6,
                    fontsize=8,
                    fontweight="bold",
                )

    fig.text(
        0.99,
        0.004,
        "Contains modified Copernicus Sentinel data [2015-2018]",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color="#4a5568",
    )
    fig.subplots_adjust(left=0.24, right=0.99, top=0.945, bottom=0.03, wspace=0.06, hspace=0.08)
    return _save_figure(fig, out)


def plot_channel_histograms(
    class_hist: np.ndarray,
    out: str | Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    """Plot overall and per-class R/G/B pixel intensity distributions and save as PNG."""
    hist = np.asarray(class_hist, dtype=np.float64)
    if hist.ndim != 3 or hist.shape[1] != 3:
        raise ValueError(f"Expected class_hist of shape (C, 3, 256), got {hist.shape}")

    num_classes = len(class_names)
    bins = np.arange(hist.shape[2])
    total_panels = num_classes + 1
    ncols = 3
    nrows = math.ceil(total_panels / ncols)

    fig = Figure(figsize=(11.5, nrows * 2.55 + 0.6))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    fig.suptitle(
        "EuroSAT RGB Pixel Intensity Histograms (Overall & Per-Class, Full Dataset EDA)",
        fontsize=12,
        fontweight="bold",
        y=0.992,
    )

    overall_hist = hist.sum(axis=0)
    panels: list[tuple[str, np.ndarray]] = [("Overall Dataset", overall_hist)]
    for cls_idx, cls_name in enumerate(class_names):
        panels.append((cls_name, hist[cls_idx]))

    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= len(panels):
            ax.axis("off")
            continue

        title, panel_hist = panels[idx]
        for ch_idx, (ch_label, color) in enumerate(_CHANNEL_COLORS):
            counts = panel_hist[ch_idx]
            total = counts.sum()
            density = (counts / total) if total > 0 else np.zeros_like(counts)
            ax.plot(bins, density, color=color, linewidth=1.2, label=ch_label)
            ax.fill_between(bins, 0.0, density, color=color, alpha=0.12)

        ax.set_title(title, fontsize=9.5, fontweight="bold" if idx == 0 else "normal")
        ax.set_xlim(0, hist.shape[2] - 1)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.tick_params(labelsize=8)
        if r == nrows - 1:
            ax.set_xlabel("Pixel Intensity (0-255)", fontsize=8.5)
        if c == 0:
            ax.set_ylabel("Density", fontsize=8.5)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    return _save_figure(fig, out)


def plot_class_similarity(
    dist: np.ndarray,
    out: str | Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    """Plot a Bhattacharyya distance heatmap highlighting hypothesized confusable class pairs."""
    mat = np.asarray(dist, dtype=np.float64)
    n = len(class_names)
    if mat.shape != (n, n):
        raise ValueError(f"Expected distance matrix of shape ({n}, {n}), got {mat.shape}")

    fig = Figure(figsize=(8.8, 7.4))
    ax = fig.add_subplot(111)
    im = ax.imshow(mat, cmap="YlGnBu_r", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Bhattacharyya Distance (lower = more similar)", fontsize=9.5)

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(class_names, fontsize=8.5)
    ax.set_title(
        "Per-Class RGB Histogram Similarity (Bhattacharyya Distance)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )

    vmax = float(mat.max()) if mat.size > 0 else 1.0
    threshold = vmax * 0.55
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            text_color = "white" if val < threshold else "#1a202c"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=7.5)

    name_to_idx = {name: idx for idx, name in enumerate(class_names)}
    highlighted = False
    for a, b in CONFUSABLE_PAIRS:
        if a in name_to_idx and b in name_to_idx:
            ia, ib = name_to_idx[a], name_to_idx[b]
            for r, c in ((ia, ib), (ib, ia)):
                rect = Rectangle(
                    (c - 0.48, r - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#dd6b20",
                    linewidth=2.0,
                )
                ax.add_patch(rect)
            highlighted = True

    if highlighted:
        legend_patch = Patch(
            facecolor="none",
            edgecolor="#dd6b20",
            linewidth=2.0,
            label="Hypothesized confusable pair (CONFUSABLE_PAIRS)",
        )
        ax.legend(
            handles=[legend_patch],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            frameon=True,
            fontsize=8.5,
        )

    fig.tight_layout()
    return _save_figure(fig, out)


def plot_duplicate_examples(
    root: str | Path,
    groups: Sequence[Sequence[str]],
    out: str | Path,
    *,
    max_groups: int = 8,
) -> Path:
    """Plot example duplicate or near-duplicate tile groups (handles 0 groups gracefully)."""
    selected = [list(grp) for grp in groups[: max(0, int(max_groups))] if len(grp) >= 2]

    if not selected:
        fig = Figure(figsize=(8.0, 3.2))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.set_title(
            "Duplicate & Near-Duplicate Tile Examples",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax.text(
            0.5,
            0.5,
            "No exact or confirmed near-duplicate tile groups were detected\n"
            "under the configured dHash Hamming and pixel MAE thresholds.",
            ha="center",
            va="center",
            fontsize=10.5,
            color="#2d3748",
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#edf2f7", "edgecolor": "#cbd5e0"},
        )
        fig.tight_layout()
        return _save_figure(fig, out)

    img_root = image_dir(root)
    nrows = len(selected)
    ncols = min(5, max(len(grp) for grp in selected))

    fig = Figure(figsize=(ncols * 1.9 + 1.5, nrows * 1.7 + 0.8))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    fig.suptitle(
        f"Duplicate & Near-Duplicate Tile Examples (showing {nrows} of {len(groups)} groups)",
        fontsize=11.5,
        fontweight="bold",
        y=0.992,
    )

    for row_idx, grp in enumerate(selected):
        loaded: list[np.ndarray] = []
        for col_idx in range(ncols):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx >= len(grp):
                ax.axis("off")
                continue

            relpath = grp[col_idx]
            with Image.open(img_root / relpath) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            loaded.append(arr)
            ax.imshow(arr, interpolation="nearest")

            label_text = Path(relpath).stem
            if col_idx > 0 and loaded:
                mae = float(np.abs(loaded[0].astype(np.int16) - arr.astype(np.int16)).mean())
                label_text = f"{label_text}\nMAE={mae:.2f}"
            ax.set_title(label_text, fontsize=7.5, pad=5, linespacing=1.3)

            if col_idx == 0:
                classes_in_group = sorted({Path(rp).parent.name for rp in grp})
                cls_tag = classes_in_group[0] if len(classes_in_group) == 1 else "CROSS-CLASS"
                ax.set_ylabel(
                    f"Group {row_idx + 1}\n(n={len(grp)})\n{cls_tag}",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=8,
                    fontsize=8,
                    fontweight="bold",
                )

    fig.text(
        0.98,
        0.006,
        "Contains modified Copernicus Sentinel data [2015-2018]",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color="#4a5568",
    )
    fig.subplots_adjust(left=0.20, right=0.98, top=0.92, bottom=0.06, wspace=0.14, hspace=0.45)
    return _save_figure(fig, out)


__all__ = [
    "CLASS_INFO",
    "CLASS_NAMES",
    "CONFUSABLE_PAIRS",
    "EDA_SCHEMA_VERSION",
    "RunningChannelStats",
    "ScanResult",
    "build_duplicate_groups_payload",
    "build_summary",
    "class_hist_distance",
    "confirm_pairs",
    "dhash64",
    "find_exact_duplicates",
    "find_near_duplicates",
    "group_pairs",
    "hamming",
    "load_duplicate_groups",
    "manifest_relpaths_sha256",
    "pixel_sha256",
    "plot_channel_histograms",
    "plot_class_distribution",
    "plot_class_similarity",
    "plot_duplicate_examples",
    "plot_sample_grid",
    "scan_dataset",
    "write_json",
]
