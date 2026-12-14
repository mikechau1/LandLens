"""Unit tests for exact training-split RGB channel statistics."""

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from landlens.data.stats import (
    DEFAULT_STATS_PATH,
    STATS_SCHEMA_VERSION,
    ChannelStats,
    StatsError,
    accumulate_channel_stats,
    compute_stats_from_paths,
    compute_train_stats,
    dumps_stats,
    load_rgb_uint8,
    load_stats,
    save_stats,
)


def _save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def test_accumulate_matches_float64_reference() -> None:
    rng = np.random.default_rng(12345)
    images = [rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8) for _ in range(12)]

    stats = accumulate_channel_stats(images, image_size=16)

    stacked = np.stack(images, axis=0).astype(np.float64) / 255.0
    ref_mean = stacked.mean(axis=(0, 1, 2))
    ref_std = stacked.std(axis=(0, 1, 2), ddof=0)

    assert stats.num_images == 12
    assert stats.pixels_per_channel == 12 * 16 * 16
    assert stats.image_size == 16
    assert np.allclose(stats.mean, ref_mean, rtol=1e-12, atol=0.0)
    assert np.allclose(stats.std, ref_std, rtol=1e-12, atol=0.0)


def test_accumulate_known_constant_halves() -> None:
    zeros = np.zeros((8, 8, 3), dtype=np.uint8)
    ones = np.full((8, 8, 3), 255, dtype=np.uint8)

    stats = accumulate_channel_stats([zeros, ones])

    assert stats.image_size == 8
    assert stats.mean == (0.5, 0.5, 0.5)
    assert stats.std == (0.5, 0.5, 0.5)


def test_compute_train_stats_zero_leakage(tmp_path: Path) -> None:
    # Train images are all 0 (black), while val/test images are all 255 (white).
    relpaths = [
        "ClassA/train_0.png",
        "ClassA/train_1.png",
        "ClassB/val_0.png",
        "ClassB/test_0.png",
    ]
    _save_png(tmp_path / relpaths[0], np.zeros((8, 8, 3), dtype=np.uint8))
    _save_png(tmp_path / relpaths[1], np.zeros((8, 8, 3), dtype=np.uint8))
    _save_png(tmp_path / relpaths[2], np.full((8, 8, 3), 255, dtype=np.uint8))
    _save_png(tmp_path / relpaths[3], np.full((8, 8, 3), 255, dtype=np.uint8))

    split_map = {"train": [0, 1], "val": [2], "test": [3]}
    fake_sha = "a" * 64
    spec = SimpleNamespace(
        indices=lambda split: split_map[split],
        manifest_sha256=fake_sha,
        split_seed=42,
        dataset="eurosat_rgb",
    )
    manifest = SimpleNamespace(paths=relpaths)

    opened: list[Path] = []

    def spy_loader(path: Path) -> np.ndarray:
        opened.append(path)
        return load_rgb_uint8(path)

    stats = compute_train_stats(
        spec,
        manifest,
        tmp_path,
        loader=spy_loader,
        expected_size=8,
        split_file="splits/eurosat_70_15_15.json",
    )

    assert opened == [tmp_path / relpaths[0], tmp_path / relpaths[1]]
    assert stats.num_images == 2
    assert stats.mean == (0.0, 0.0, 0.0)
    assert stats.std == (0.0, 0.0, 0.0)
    assert stats.manifest_sha256 == fake_sha
    assert stats.train_indices_sha256 is not None
    assert len(stats.train_indices_sha256) == 64
    assert stats.split_seed == 42
    assert stats.dataset == "eurosat_rgb"

    # Mismatched manifest triggers zero loader calls
    opened.clear()
    bad_spec = SimpleNamespace(
        indices=lambda split: split_map[split],
        manifest_sha256=fake_sha,
        split_seed=42,
        dataset="eurosat_rgb",
        verify_manifest=lambda _m: (_ for _ in ()).throw(ValueError("manifest mismatch")),
    )
    with pytest.raises(StatsError, match="manifest verification failed"):
        compute_train_stats(bad_spec, manifest, tmp_path, loader=spy_loader, expected_size=8)
    assert opened == []


def test_compute_stats_from_paths_real_images(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    arr0 = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    arr1 = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    _save_png(tmp_path / "a.png", arr0)
    _save_png(tmp_path / "b.png", arr1)

    sha = "b" * 64
    stats = compute_stats_from_paths(
        tmp_path,
        ["a.png", "b.png"],
        expected_size=8,
        manifest_sha256=sha,
        split_seed=7,
    )
    ref = accumulate_channel_stats([arr0, arr1], image_size=8)
    assert stats.sums == ref.sums
    assert stats.sums_sq == ref.sums_sq
    assert stats.manifest_sha256 == sha
    assert stats.split_seed == 7


def test_save_load_round_trip_and_lf_newlines(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    imgs = [rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8) for _ in range(4)]
    base = accumulate_channel_stats(imgs, image_size=16)
    sha = "c" * 64
    tsha = "d" * 64
    stats = ChannelStats(
        num_images=base.num_images,
        pixels_per_channel=base.pixels_per_channel,
        sums=base.sums,
        sums_sq=base.sums_sq,
        image_size=16,
        manifest_sha256=sha,
        train_indices_sha256=tsha,
        split_seed=42,
        dataset="eurosat_rgb",
        split_file="splits/eurosat_70_15_15.json",
    )

    out_path = tmp_path / "nested" / "stats.json"
    written = save_stats(stats, out_path)
    assert written == out_path

    raw_bytes = out_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.endswith(b"\n")

    payload = json.loads(raw_bytes.decode("utf-8"))
    assert payload["schema_version"] == STATS_SCHEMA_VERSION
    assert payload["computed_on"] == "train"
    assert payload["channel_order"] == ["R", "G", "B"]
    assert payload["pixel_scale"] == "uint8 / 255"
    assert payload["ddof"] == 0
    assert payload["train_indices_sha256"] == tsha
    assert payload["sum"] == list(stats.sums)
    assert payload["sum_sq"] == list(stats.sums_sq)

    reloaded = load_stats(
        out_path,
        expected_manifest_sha256=sha,
        expected_train_indices_sha256=tsha,
        expected_split_seed=42,
        expected_num_images=4,
    )
    assert reloaded == stats
    assert dumps_stats(reloaded) == raw_bytes.decode("utf-8")


@pytest.mark.parametrize(
    ("bad_input", "match"),
    [
        (["not_an_array"], "expected numpy.ndarray"),
        ([np.zeros((8, 8, 3), dtype=np.float32)], "expected uint8"),
        ([np.zeros((8, 8), dtype=np.uint8)], r"expected shape \(H, W, 3\)"),
        ([np.zeros((8, 8, 4), dtype=np.uint8)], r"expected shape \(H, W, 3\)"),
        ([np.zeros((0, 8, 3), dtype=np.uint8)], "non-empty"),
        ([np.zeros((8, 0, 3), dtype=np.uint8)], "non-empty"),
        ([], "empty image iterable"),
    ],
)
def test_accumulate_validation_errors(bad_input: list[object], match: str) -> None:
    with pytest.raises(StatsError, match=match):
        accumulate_channel_stats(bad_input)  # type: ignore[arg-type]


def test_accumulate_wrong_image_size_errors() -> None:
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(StatsError, match="expected spatial size"):
        accumulate_channel_stats([img], image_size=16)

    rect = np.zeros((8, 12, 3), dtype=np.uint8)
    with pytest.raises(StatsError, match="expected spatial size"):
        accumulate_channel_stats([rect], image_size=8)

    with pytest.raises(StatsError, match="image_size"):
        accumulate_channel_stats([img], image_size=0)


def test_channel_stats_post_init_validation() -> None:
    with pytest.raises(StatsError, match="num_images"):
        ChannelStats(0, 10, (1, 1, 1), (1, 1, 1))
    with pytest.raises(StatsError, match="num_images"):
        ChannelStats(True, 10, (1, 1, 1), (1, 1, 1))  # type: ignore[arg-type]
    with pytest.raises(StatsError, match="pixels_per_channel"):
        ChannelStats(1, 0, (1, 1, 1), (1, 1, 1))
    with pytest.raises(StatsError, match="sums"):
        ChannelStats(1, 10, (1, 2), (1, 2, 3))  # type: ignore[arg-type]
    with pytest.raises(StatsError, match="sums"):
        ChannelStats(1, 10, (-1, 2, 3), (1, 2, 3))
    with pytest.raises(StatsError, match="sums_sq"):
        ChannelStats(1, 10, (1, 2, 3), [1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(StatsError, match="negative variance"):
        # N=2, sum=10 -> sum^2=100, N*sum_sq=2*40=80 < 100
        ChannelStats(1, 2, (10, 0, 0), (40, 0, 0))
    with pytest.raises(StatsError, match="split_seed"):
        ChannelStats(1, 2, (1, 1, 1), (1, 1, 1), split_seed=-1)
    with pytest.raises(StatsError, match="exceeds uint8 upper bound"):
        ChannelStats(1, 2, (600, 0, 0), (180000, 0, 0))
    with pytest.raises(StatsError, match="exceeds uint8 upper bound"):
        ChannelStats(1, 2, (10, 0, 0), (3000, 0, 0))


def _valid_stats_payload() -> dict[str, object]:
    stats = accumulate_channel_stats(
        [
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.full((4, 4, 3), 255, dtype=np.uint8),
        ],
        image_size=4,
    )
    stats = ChannelStats(
        num_images=stats.num_images,
        pixels_per_channel=stats.pixels_per_channel,
        sums=stats.sums,
        sums_sq=stats.sums_sq,
        image_size=4,
        manifest_sha256="e" * 64,
        train_indices_sha256="f" * 64,
        split_seed=42,
    )
    return json.loads(dumps_stats(stats))


def test_load_stats_validation_errors(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(StatsError, match="cannot read stats file"):
        load_stats(missing)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(StatsError, match="invalid JSON"):
        load_stats(bad_json)

    not_obj = tmp_path / "list.json"
    not_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(StatsError, match="JSON object"):
        load_stats(not_obj)

    def write_mutated(name: str, mutator) -> Path:
        payload = _valid_stats_payload()
        mutator(payload)
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    # Wrong schema_version (int and bool)
    with pytest.raises(StatsError, match="schema_version"):
        load_stats(write_mutated("v2", lambda d: d.__setitem__("schema_version", 2)))
    with pytest.raises(StatsError, match="schema_version"):
        load_stats(write_mutated("vbool", lambda d: d.__setitem__("schema_version", True)))

    # Wrong computed_on
    with pytest.raises(StatsError, match="computed_on"):
        load_stats(write_mutated("val_split", lambda d: d.__setitem__("computed_on", "val")))

    # Bad mean/std shapes or types
    with pytest.raises(StatsError, match="mean"):
        load_stats(write_mutated("short_mean", lambda d: d.__setitem__("mean", [0.5, 0.5])))
    with pytest.raises(StatsError, match="mean"):
        load_stats(write_mutated("bool_mean", lambda d: d.__setitem__("mean", [True, 0.5, 0.5])))
    with pytest.raises(StatsError, match="std"):
        load_stats(
            write_mutated("nan_std", lambda d: d.__setitem__("std", [float("nan"), 0.5, 0.5]))
        )

    # Tampered mean or std (hand edit mismatch)
    with pytest.raises(StatsError, match="does not match recomputed"):
        load_stats(write_mutated("tamper_mean", lambda d: d.__setitem__("mean", [0.6, 0.5, 0.5])))
    with pytest.raises(StatsError, match="does not match recomputed"):
        load_stats(write_mutated("tamper_std", lambda d: d.__setitem__("std", [0.5, 0.4, 0.5])))

    # Zero std
    zero_stats = accumulate_channel_stats([np.zeros((4, 4, 3), dtype=np.uint8)], image_size=4)
    zero_path = save_stats(zero_stats, tmp_path / "zero_std.json")
    with pytest.raises(StatsError, match="must be > 0"):
        load_stats(zero_path)

    # Bad metadata fields & provenance invariants
    with pytest.raises(StatsError, match="channel_order"):
        load_stats(
            write_mutated("bad_order", lambda d: d.__setitem__("channel_order", ["B", "G", "R"]))
        )
    with pytest.raises(StatsError, match="pixel_scale"):
        load_stats(write_mutated("bad_scale", lambda d: d.__setitem__("pixel_scale", "0-255")))
    with pytest.raises(StatsError, match="ddof"):
        load_stats(write_mutated("bad_ddof", lambda d: d.__setitem__("ddof", 1)))
    with pytest.raises(StatsError, match="pixels_per_channel"):
        load_stats(write_mutated("bad_px", lambda d: d.__setitem__("num_images", 99)))
    with pytest.raises(StatsError, match="manifest_sha256"):
        load_stats(write_mutated("bad_sha_type", lambda d: d.__setitem__("manifest_sha256", 123)))
    with pytest.raises(StatsError, match="train_indices_sha256"):
        load_stats(
            write_mutated("bad_tsha", lambda d: d.__setitem__("train_indices_sha256", "not-hex"))
        )
    with pytest.raises(StatsError, match="dataset"):
        load_stats(write_mutated("bad_dataset", lambda d: d.__setitem__("dataset", "  ")))
    with pytest.raises(StatsError, match="split_file"):
        load_stats(write_mutated("bad_split_file", lambda d: d.__setitem__("split_file", "")))

    # Provenance mismatches
    valid_path = write_mutated("valid", lambda _d: None)
    with pytest.raises(StatsError, match="manifest_sha256 mismatch"):
        load_stats(valid_path, expected_manifest_sha256="0" * 64)
    with pytest.raises(StatsError, match="train_indices_sha256 mismatch"):
        load_stats(valid_path, expected_train_indices_sha256="0" * 64)
    with pytest.raises(StatsError, match="split_seed mismatch"):
        load_stats(valid_path, expected_split_seed=7)
    with pytest.raises(StatsError, match="num_images mismatch"):
        load_stats(valid_path, expected_num_images=999)

    # split_seed null is allowed
    null_seed_path = write_mutated("null_seed", lambda d: d.__setitem__("split_seed", None))
    assert load_stats(null_seed_path).split_seed is None


def test_stats_module_is_torch_and_splits_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, landlens.data.stats; "
                "assert 'torch' not in sys.modules; "
                "assert 'landlens.data.splits' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_committed_eurosat_train_stats() -> None:
    from landlens.data.splits import load_split_spec

    assert DEFAULT_STATS_PATH.is_file(), f"Required committed stats missing: {DEFAULT_STATS_PATH}"
    spec = load_split_spec()
    stats = load_stats(
        expected_manifest_sha256=spec.manifest_sha256,
        expected_train_indices_sha256=spec.train_indices_sha256,
        expected_split_seed=spec.split_seed,
        expected_num_images=len(spec.indices("train")),
    )
    assert stats.dataset == "eurosat_rgb"
    assert stats.image_size == 64
    assert stats.num_images == 18_900
    assert stats.pixels_per_channel == stats.num_images * 64 * 64
    for m, s in zip(stats.mean, stats.std, strict=True):
        assert 0.0 < m < 1.0
        assert 0.0 < s < 1.0
        assert math.isfinite(m)
        assert math.isfinite(s)
