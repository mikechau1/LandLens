"""Exact training-split RGB channel statistics (torch-free).

Accumulates exact integer pixel sums and sums of squares on the native uint8
``0..255`` scale so mean and population standard deviation (``ddof=0``) have
zero floating-point accumulation drift across all training images.
"""

import hashlib
import importlib.resources
import json
import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STATS_FILENAME = "eurosat_train_stats.json"
DEFAULT_STATS_PATH = REPO_ROOT / "splits" / DEFAULT_STATS_FILENAME
STATS_SCHEMA_VERSION = 1
_HEX_CHARS = frozenset("0123456789abcdef")


class StatsError(ValueError):
    """Raised when computing, serializing, or validating dataset statistics fails."""


class _ManifestLike(Protocol):
    paths: Sequence[str]


class _SplitSpecLike(Protocol):
    manifest_sha256: str
    split_seed: int
    dataset: str

    def indices(self, split: Any) -> Sequence[int]: ...
    def verify_manifest(self, manifest: Any) -> None: ...


def resolve_default_stats_path() -> Path:
    """Resolve the default train stats JSON across checkouts, ``LANDLENS_ROOT``, and wheels."""
    env_root = os.environ.get("LANDLENS_ROOT")
    if env_root:
        candidate = Path(env_root) / "splits" / DEFAULT_STATS_FILENAME
        if candidate.is_file():
            return candidate
    if DEFAULT_STATS_PATH.is_file():
        return DEFAULT_STATS_PATH
    try:
        bundled = importlib.resources.files("landlens.data").joinpath(
            "_bundled", DEFAULT_STATS_FILENAME
        )
        bundled_path = Path(str(bundled))
        if bundled_path.is_file():
            return bundled_path
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        pass
    return DEFAULT_STATS_PATH


def train_indices_digest(indices: Sequence[int]) -> str:
    """Compute a deterministic SHA-256 digest over sorted training split indices."""
    payload = ",".join(str(int(idx)) for idx in indices).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_hex_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in _HEX_CHARS for ch in value):
        raise StatsError(f"{field}: expected 64-character lowercase hex digest, got {value!r}")
    return value


def _require_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StatsError(f"{field}: expected int, got {value!r}")
    if min_value is not None and value < min_value:
        raise StatsError(f"{field}: must be >= {min_value}, got {value!r}")
    return value


def _require_int_triple(
    values: Any,
    field: str,
    *,
    allow_list: bool = False,
) -> tuple[int, int, int]:
    allowed_types: type | tuple[type, ...] = (tuple, list) if allow_list else tuple
    if not isinstance(values, allowed_types) or len(values) != 3:
        raise StatsError(f"{field}: expected 3 ints, got {values!r}")
    validated = tuple(_require_int(v, f"{field}[{i}]", min_value=0) for i, v in enumerate(values))
    return (validated[0], validated[1], validated[2])


def _require_float_triple(values: Any, field: str) -> tuple[float, float, float]:
    if not isinstance(values, list | tuple) or len(values) != 3:
        raise StatsError(f"{field}: expected 3 finite floats, got {values!r}")
    out: list[float] = []
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise StatsError(f"{field}[{i}]: expected finite float, got {value!r}")
        fval = float(value)
        if not math.isfinite(fval):
            raise StatsError(f"{field}[{i}]: expected finite float, got {value!r}")
        out.append(fval)
    return (out[0], out[1], out[2])


@dataclass(frozen=True)
class ChannelStats:
    """Exact RGB channel statistics computed from uint8 images on the ``0..255`` scale."""

    num_images: int
    pixels_per_channel: int
    sums: tuple[int, int, int]
    sums_sq: tuple[int, int, int]
    image_size: int = 64
    manifest_sha256: str | None = None
    train_indices_sha256: str | None = None
    split_seed: int | None = None
    dataset: str = "eurosat_rgb"
    split_file: str = "splits/eurosat_70_15_15.json"

    def __post_init__(self) -> None:
        _require_int(self.num_images, "num_images", min_value=1)
        _require_int(self.pixels_per_channel, "pixels_per_channel", min_value=1)
        _require_int(self.image_size, "image_size", min_value=1)
        _require_int_triple(self.sums, "sums")
        _require_int_triple(self.sums_sq, "sums_sq")
        if self.manifest_sha256 is not None:
            _require_hex_sha256(self.manifest_sha256, "manifest_sha256")
        if self.train_indices_sha256 is not None:
            _require_hex_sha256(self.train_indices_sha256, "train_indices_sha256")
        if self.split_seed is not None:
            _require_int(self.split_seed, "split_seed", min_value=0)
        n = self.pixels_per_channel
        for channel, (s1, s2) in enumerate(zip(self.sums, self.sums_sq, strict=True)):
            if s1 > 255 * n:
                raise StatsError(f"channel {channel}: sum {s1} exceeds uint8 upper bound {255 * n}")
            if s2 > 255 * s1:
                raise StatsError(
                    f"channel {channel}: sum_sq {s2} exceeds uint8 upper bound {255 * s1}"
                )
            if n * s2 < s1 * s1:
                raise StatsError(
                    f"channel {channel}: negative variance (N * sum_sq = {n * s2} < sum^2 = {s1 * s1})"
                )

    @property
    def mean(self) -> tuple[float, float, float]:
        """Exact per-channel mean on the ``[0, 1]`` scale."""
        denom = 255 * self.pixels_per_channel
        return (
            float(Fraction(self.sums[0], denom)),
            float(Fraction(self.sums[1], denom)),
            float(Fraction(self.sums[2], denom)),
        )

    @property
    def std(self) -> tuple[float, float, float]:
        """Exact per-channel population standard deviation (``ddof=0``) on ``[0, 1]``."""
        n = self.pixels_per_channel
        denom = (255 * n) ** 2
        return (
            math.sqrt(float(Fraction(n * self.sums_sq[0] - self.sums[0] ** 2, denom))),
            math.sqrt(float(Fraction(n * self.sums_sq[1] - self.sums[1] ** 2, denom))),
            math.sqrt(float(Fraction(n * self.sums_sq[2] - self.sums[2] ** 2, denom))),
        )


def accumulate_channel_stats(
    images: Iterable[np.ndarray],
    *,
    image_size: int | None = None,
) -> ChannelStats:
    """Accumulate exact uint8 RGB statistics over an iterable of ``(H, W, 3)`` arrays."""
    if image_size is not None:
        _require_int(image_size, "image_size", min_value=1)

    num_images = 0
    pixels_per_channel = 0
    s1 = [0, 0, 0]
    s2 = [0, 0, 0]
    resolved_size = image_size if image_size is not None else 0

    for idx, arr in enumerate(images):
        if not isinstance(arr, np.ndarray):
            raise StatsError(f"image {idx}: expected numpy.ndarray, got {type(arr).__name__}")
        if arr.dtype != np.uint8:
            raise StatsError(f"image {idx}: expected uint8 array, got dtype={arr.dtype}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise StatsError(f"image {idx}: expected shape (H, W, 3), got {arr.shape}")
        h, w, _ = arr.shape
        if h == 0 or w == 0:
            raise StatsError(f"image {idx}: spatial dimensions must be non-empty, got {arr.shape}")
        if image_size is not None and (h != image_size or w != image_size):
            raise StatsError(
                f"image {idx}: expected spatial size ({image_size}, {image_size}), got ({h}, {w})"
            )
        if resolved_size == 0:
            resolved_size = h

        for c in range(3):
            chan = arr[:, :, c]
            s1[c] += int(chan.sum(dtype=np.int64))
            s2[c] += int(np.square(chan, dtype=np.int64).sum(dtype=np.int64))

        num_images += 1
        pixels_per_channel += h * w

    if num_images == 0:
        raise StatsError("cannot compute statistics over an empty image iterable")

    return ChannelStats(
        num_images=num_images,
        pixels_per_channel=pixels_per_channel,
        sums=(s1[0], s1[1], s1[2]),
        sums_sq=(s2[0], s2[1], s2[2]),
        image_size=resolved_size,
    )


def load_rgb_uint8(path: Path) -> np.ndarray:
    """Open an image file and convert it to a ``(H, W, 3)`` ``uint8`` RGB array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def compute_stats_from_paths(
    image_dir: str | Path,
    relpaths: Sequence[str],
    *,
    loader: Callable[[Path], np.ndarray] = load_rgb_uint8,
    expected_size: int | None = 64,
    manifest_sha256: str | None = None,
    train_indices_sha256: str | None = None,
    split_seed: int | None = None,
    dataset: str = "eurosat_rgb",
    split_file: str = "splits/eurosat_70_15_15.json",
) -> ChannelStats:
    """Compute exact channel statistics opening ONLY ``Path(image_dir) / rp`` for ``relpaths``."""
    base_dir = Path(image_dir)
    images = (loader(base_dir / rp) for rp in relpaths)
    stats = accumulate_channel_stats(images, image_size=expected_size)
    return replace(
        stats,
        manifest_sha256=manifest_sha256,
        train_indices_sha256=train_indices_sha256,
        split_seed=split_seed,
        dataset=dataset,
        split_file=split_file,
    )


def compute_train_stats(
    spec: _SplitSpecLike | Any,
    manifest: _ManifestLike | Any,
    image_dir: str | Path,
    *,
    loader: Callable[[Path], np.ndarray] = load_rgb_uint8,
    expected_size: int | None = 64,
    split_file: str = "splits/eurosat_70_15_15.json",
) -> ChannelStats:
    """Verify ``manifest`` against ``spec`` and compute exact RGB stats strictly on ``train``."""
    verify_fn = getattr(spec, "verify_manifest", None)
    if callable(verify_fn):
        try:
            verify_fn(manifest)
        except ValueError as exc:
            raise StatsError(f"manifest verification failed: {exc}") from exc

    train_indices = spec.indices("train")
    io_paths = getattr(manifest, "fs_paths", manifest.paths)
    relpaths = [io_paths[i] for i in train_indices]
    train_digest = getattr(spec, "train_indices_sha256", None) or train_indices_digest(
        train_indices
    )
    return compute_stats_from_paths(
        image_dir=image_dir,
        relpaths=relpaths,
        loader=loader,
        expected_size=expected_size,
        manifest_sha256=getattr(spec, "manifest_sha256", None),
        train_indices_sha256=train_digest,
        split_seed=getattr(spec, "split_seed", None),
        dataset=getattr(spec, "dataset", "eurosat_rgb"),
        split_file=split_file,
    )


def dumps_stats(stats: ChannelStats) -> str:
    """Serialize ``ChannelStats`` to canonical indented JSON with LF endings and trailing newline."""
    payload: dict[str, Any] = {
        "schema_version": STATS_SCHEMA_VERSION,
        "dataset": stats.dataset,
        "computed_on": "train",
        "split_file": stats.split_file,
        "split_seed": stats.split_seed,
        "manifest_sha256": stats.manifest_sha256,
        "train_indices_sha256": stats.train_indices_sha256,
        "num_images": stats.num_images,
        "image_size": stats.image_size,
        "pixels_per_channel": stats.pixels_per_channel,
        "channel_order": ["R", "G", "B"],
        "pixel_scale": "uint8 / 255",
        "ddof": 0,
        "sum": list(stats.sums),
        "sum_sq": list(stats.sums_sq),
        "mean": list(stats.mean),
        "std": list(stats.std),
    }
    return json.dumps(payload, indent=2) + "\n"


def save_stats(stats: ChannelStats, path: str | Path = DEFAULT_STATS_PATH) -> Path:
    """Write ``ChannelStats`` JSON to ``path`` using UTF-8 and LF line endings."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_stats(stats), encoding="utf-8", newline="\n")
    return out_path


def load_stats(
    path: str | Path | None = None,
    *,
    expected_manifest_sha256: str | None = None,
    expected_train_indices_sha256: str | None = None,
    expected_split_seed: int | None = None,
    expected_num_images: int | None = None,
) -> ChannelStats:
    """Load and verify a serialized training-split statistics JSON file."""
    stats_path = resolve_default_stats_path() if path is None else Path(path)
    try:
        raw_text = stats_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StatsError(f"cannot read stats file {stats_path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StatsError(f"invalid JSON in {stats_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise StatsError(f"{stats_path}: expected JSON object at top level")

    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != STATS_SCHEMA_VERSION:
        raise StatsError(
            f"{stats_path}: unsupported schema_version {schema_version!r} "
            f"(expected {STATS_SCHEMA_VERSION})"
        )

    computed_on = data.get("computed_on")
    if computed_on != "train":
        raise StatsError(f"{stats_path}: expected computed_on='train', got {computed_on!r}")

    channel_order = data.get("channel_order")
    if channel_order != ["R", "G", "B"]:
        raise StatsError(
            f"{stats_path}: expected channel_order=['R', 'G', 'B'], got {channel_order!r}"
        )

    pixel_scale = data.get("pixel_scale")
    if pixel_scale != "uint8 / 255":
        raise StatsError(f"{stats_path}: expected pixel_scale='uint8 / 255', got {pixel_scale!r}")

    ddof = data.get("ddof")
    if isinstance(ddof, bool) or ddof != 0:
        raise StatsError(f"{stats_path}: expected ddof=0, got {ddof!r}")

    sums = _require_int_triple(data.get("sum"), "sum", allow_list=True)
    sums_sq = _require_int_triple(data.get("sum_sq"), "sum_sq", allow_list=True)
    stored_mean = _require_float_triple(data.get("mean"), "mean")
    stored_std = _require_float_triple(data.get("std"), "std")

    num_images = _require_int(data.get("num_images"), "num_images", min_value=1)
    pixels_per_channel = _require_int(
        data.get("pixels_per_channel"), "pixels_per_channel", min_value=1
    )
    image_size = _require_int(data.get("image_size"), "image_size", min_value=1)
    expected_pixels = num_images * image_size * image_size
    if pixels_per_channel != expected_pixels:
        raise StatsError(
            f"{stats_path}: pixels_per_channel ({pixels_per_channel}) must equal "
            f"num_images * image_size^2 ({expected_pixels})"
        )

    manifest_sha256 = data.get("manifest_sha256")
    if manifest_sha256 is not None:
        manifest_sha256 = _require_hex_sha256(manifest_sha256, "manifest_sha256")

    train_indices_sha256 = data.get("train_indices_sha256")
    if train_indices_sha256 is not None:
        train_indices_sha256 = _require_hex_sha256(train_indices_sha256, "train_indices_sha256")

    split_seed = data.get("split_seed")
    if split_seed is not None:
        split_seed = _require_int(split_seed, "split_seed", min_value=0)

    dataset = data.get("dataset", "eurosat_rgb")
    if not isinstance(dataset, str) or not dataset.strip():
        raise StatsError(f"dataset: expected non-empty str, got {dataset!r}")

    split_file = data.get("split_file", "splits/eurosat_70_15_15.json")
    if not isinstance(split_file, str) or not split_file.strip():
        raise StatsError(f"split_file: expected non-empty str, got {split_file!r}")

    stats = ChannelStats(
        num_images=num_images,
        pixels_per_channel=pixels_per_channel,
        sums=sums,
        sums_sq=sums_sq,
        image_size=image_size,
        manifest_sha256=manifest_sha256,
        train_indices_sha256=train_indices_sha256,
        split_seed=split_seed,
        dataset=dataset,
        split_file=split_file,
    )

    recomputed_mean = stats.mean
    recomputed_std = stats.std
    for channel in range(3):
        if not math.isclose(
            stored_mean[channel],
            recomputed_mean[channel],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise StatsError(
                f"{stats_path}: mean[{channel}]={stored_mean[channel]!r} does not match "
                f"recomputed {recomputed_mean[channel]!r} from exact sums"
            )
        if not math.isclose(
            stored_std[channel],
            recomputed_std[channel],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise StatsError(
                f"{stats_path}: std[{channel}]={stored_std[channel]!r} does not match "
                f"recomputed {recomputed_std[channel]!r} from exact sums"
            )
        if recomputed_std[channel] <= 0.0:
            raise StatsError(
                f"{stats_path}: std[{channel}] must be > 0, got {recomputed_std[channel]!r}"
            )

    if expected_manifest_sha256 is not None and stats.manifest_sha256 != expected_manifest_sha256:
        raise StatsError(
            f"{stats_path}: manifest_sha256 mismatch: expected {expected_manifest_sha256!r}, "
            f"got {stats.manifest_sha256!r}"
        )
    if (
        expected_train_indices_sha256 is not None
        and stats.train_indices_sha256 != expected_train_indices_sha256
    ):
        raise StatsError(
            f"{stats_path}: train_indices_sha256 mismatch: expected "
            f"{expected_train_indices_sha256!r}, got {stats.train_indices_sha256!r}"
        )
    if expected_split_seed is not None and stats.split_seed != expected_split_seed:
        raise StatsError(
            f"{stats_path}: split_seed mismatch: expected {expected_split_seed!r}, "
            f"got {stats.split_seed!r}"
        )
    if expected_num_images is not None and stats.num_images != expected_num_images:
        raise StatsError(
            f"{stats_path}: num_images mismatch: expected {expected_num_images!r}, "
            f"got {stats.num_images!r}"
        )

    return stats
