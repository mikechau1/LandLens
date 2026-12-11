"""Unit tests for landlens.data.eda."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from landlens.data.eda import (
    RunningChannelStats,
    build_duplicate_groups_payload,
    build_summary,
    class_hist_distance,
    confirm_pairs,
    dhash64,
    find_exact_duplicates,
    find_near_duplicates,
    group_pairs,
    hamming,
    load_duplicate_groups,
    manifest_relpaths_sha256,
    pixel_sha256,
    plot_channel_histograms,
    plot_class_distribution,
    plot_class_similarity,
    plot_duplicate_examples,
    plot_sample_grid,
    scan_dataset,
    write_json,
)
from landlens.data.eurosat import CLASS_NAMES, ImageRecord, image_dir, manifest_path, write_manifest

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_gradient_rgb(width: int = 64, height: int = 64) -> np.ndarray:
    row = np.linspace(0, 255, width, dtype=np.uint8)
    plane = np.tile(row[None, :], (height, 1))
    return np.stack([plane, plane, plane], axis=-1)


def _save_tile(path: Path, arr: np.ndarray, *, mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path, format="PNG")


def _build_synthetic_dataset(root: Path) -> tuple[Path, pd.DataFrame, list[str]]:
    """Build a small deterministic dataset with planted exact/near dupes, flat tiles, and defects."""
    img_root = image_dir(root)
    rng = np.random.default_rng(12345)
    classes = ("AnnualCrop", "Forest", "SeaLake")

    base_a = rng.integers(10, 240, size=(64, 64, 3), dtype=np.uint8)
    near_a = np.clip(base_a.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    other_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    constant_tile = np.full((64, 64, 3), 42, dtype=np.uint8)
    flat_tile_1 = np.full((64, 64, 3), 50, dtype=np.uint8)
    flat_tile_2 = np.full((64, 64, 3), 51, dtype=np.uint8)
    small_tile = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    gray_tile = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)

    specs: list[tuple[str, int, str, np.ndarray | None, str]] = [
        ("AnnualCrop/a_0.png", 0, "AnnualCrop", base_a, "RGB"),
        ("AnnualCrop/a_1_exact.png", 0, "AnnualCrop", base_a.copy(), "RGB"),
        ("AnnualCrop/a_2_near.png", 0, "AnnualCrop", near_a, "RGB"),
        ("AnnualCrop/a_3_other.png", 0, "AnnualCrop", other_a, "RGB"),
        ("Forest/f_0_const.png", 1, "Forest", constant_tile, "RGB"),
        ("Forest/f_1_small.png", 1, "Forest", small_tile, "RGB"),
        ("Forest/f_2_gray.png", 1, "Forest", gray_tile, "L"),
        ("Forest/f_3_corrupt.png", 1, "Forest", None, "RGB"),
        ("SeaLake/s_0_flat.png", 2, "SeaLake", flat_tile_1, "RGB"),
        ("SeaLake/s_1_flat.png", 2, "SeaLake", flat_tile_2, "RGB"),
    ]

    records: list[ImageRecord] = []
    for idx, (relpath, label, cls_name, arr, mode) in enumerate(specs):
        full_path = img_root / relpath
        if arr is None:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_bytes(b"not-a-valid-image-file")
            w, h = 64, 64
        else:
            _save_tile(full_path, arr, mode=mode)
            h, w = arr.shape[:2]
        records.append(
            ImageRecord(
                index=idx,
                relpath=relpath,
                label=label,
                class_name=cls_name,
                sha256="0" * 64,
                width=w,
                height=h,
                mode=mode,
            )
        )

    mpath = write_manifest(records, manifest_path(root))
    df = pd.read_csv(mpath)
    return root, df, list(classes)


def test_dhash64_gradient_and_flip_complement() -> None:
    grad = _make_gradient_rgb()
    flipped = grad[:, ::-1, :].copy()

    h_grad = dhash64(grad)
    h_flip = dhash64(flipped)
    assert isinstance(h_grad, np.uint64)
    assert h_grad == np.uint64(0)
    assert h_flip == np.bitwise_not(h_grad)

    pil_rgb = Image.fromarray(grad, mode="RGB")
    pil_gray = pil_rgb.convert("L")
    assert dhash64(pil_rgb) == h_grad
    assert dhash64(pil_gray) == h_grad

    with pytest.raises(TypeError, match="Expected numpy.ndarray or PIL.Image.Image"):
        dhash64("not-an-image")  # type: ignore[arg-type]


def test_hamming_matches_python_bitcount() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(0, np.iinfo(np.uint64).max, size=12, dtype=np.uint64)
    b = rng.integers(0, np.iinfo(np.uint64).max, size=12, dtype=np.uint64)

    got = hamming(a, b)
    expected = np.array([bin(int(x ^ y)).count("1") for x, y in zip(a, b, strict=True)])
    assert np.array_equal(got, expected)

    # Broadcasting check (2D matrix)
    mat = hamming(a[:4, None], b[None, :3])
    assert mat.shape == (4, 3)
    for i in range(4):
        for j in range(3):
            assert int(mat[i, j]) == bin(int(a[i] ^ b[j])).count("1")


def test_pixel_sha256_determinism_and_sensitivity() -> None:
    arr = _make_gradient_rgb()
    non_contig = arr[:, ::-1, :]
    assert pixel_sha256(non_contig) == pixel_sha256(non_contig.copy())

    modified = arr.copy()
    modified[0, 0, 0] ^= 1
    assert pixel_sha256(arr) != pixel_sha256(modified)


def test_running_channel_stats_parity_with_numpy() -> None:
    empty = RunningChannelStats()
    assert np.all(np.isnan(empty.mean))
    assert np.all(np.isnan(empty.std))

    # Zero-pixel array is a no-op
    empty.update(np.empty((0, 0, 3), dtype=np.uint8))
    assert empty.count == 0

    with pytest.raises(ValueError, match="Expected array of shape"):
        empty.update(np.zeros((8, 8), dtype=np.uint8))

    rng = np.random.default_rng(99)
    imgs = [rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8) for _ in range(15)]
    stats = RunningChannelStats()
    for im in imgs:
        stats.update(im)

    stacked = np.stack(imgs, axis=0).astype(np.float64) / 255.0
    expected_mean = stacked.mean(axis=(0, 1, 2))
    expected_std = stacked.std(axis=(0, 1, 2), ddof=0)

    assert stats.count == 15 * 32 * 32
    assert stats.num_images == 15
    assert np.allclose(stats.mean, expected_mean, atol=1e-9)
    assert np.allclose(stats.std, expected_std, atol=1e-9)


def test_scan_dataset_quality_and_duplicates(tmp_path: Path) -> None:
    root, _df, classes = _build_synthetic_dataset(tmp_path)
    scan = scan_dataset(root, class_names=classes, progress=True)

    assert scan.corrupt == ["Forest/f_3_corrupt.png"]
    assert scan.wrong_size == ["Forest/f_1_small.png"]
    assert scan.wrong_mode == ["Forest/f_2_gray.png"]
    assert set(scan.constant_images) == {
        "Forest/f_0_const.png",
        "SeaLake/s_0_flat.png",
        "SeaLake/s_1_flat.png",
    }
    assert len(scan.relpaths) == 9

    # Histogram pixel counts must equal total pixels scanned per class and channel
    # AnnualCrop: 4 images of 64x64
    assert np.all(scan.class_hist[0].sum(axis=1) == 4 * 64 * 64)
    # Forest: 1x64x64 + 1x32x32 + 1x64x64 (corrupt skipped)
    assert np.all(scan.class_hist[1].sum(axis=1) == (2 * 64 * 64 + 32 * 32))
    # SeaLake: 2 images of 64x64
    assert np.all(scan.class_hist[2].sum(axis=1) == 2 * 64 * 64)

    # Exact duplicate detection
    exact = find_exact_duplicates(scan.pixel_hash, scan.relpaths)
    assert exact == [["AnnualCrop/a_0.png", "AnnualCrop/a_1_exact.png"]]

    # Near duplicate detection across different chunk sizes must be identical
    near_small_chunk = find_near_duplicates(scan.dhash, max_hamming=2, chunk=2)
    near_big_chunk = find_near_duplicates(scan.dhash, max_hamming=2, chunk=64)
    assert near_small_chunk == near_big_chunk

    img_root = image_dir(root)

    def _loader(idx: int) -> np.ndarray:
        with Image.open(img_root / scan.relpaths[idx]) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    confirmed = confirm_pairs(near_big_chunk, _loader, scan.gray_std, max_mae=4.0, flat_std=2.0)
    confirmed_rel_pairs = {(scan.relpaths[i], scan.relpaths[j]) for i, j, _mae in confirmed}

    # Exact & +1 noise AnnualCrop tiles are confirmed
    assert ("AnnualCrop/a_0.png", "AnnualCrop/a_1_exact.png") in confirmed_rel_pairs
    assert ("AnnualCrop/a_0.png", "AnnualCrop/a_2_near.png") in confirmed_rel_pairs
    assert ("AnnualCrop/a_1_exact.png", "AnnualCrop/a_2_near.png") in confirmed_rel_pairs
    # Flat SeaLake pair is excluded because both have gray_std < flat_std
    assert ("SeaLake/s_0_flat.png", "SeaLake/s_1_flat.png") not in confirmed_rel_pairs

    # Grouping merges the 3 AnnualCrop tiles into one connected component
    idx_groups = group_pairs(confirmed, len(scan.relpaths))
    rel_groups = [[scan.relpaths[i] for i in grp] for grp in idx_groups]
    assert rel_groups == [
        ["AnnualCrop/a_0.png", "AnnualCrop/a_1_exact.png", "AnnualCrop/a_2_near.png"]
    ]


def test_confirm_pairs_blocks_flat_tile_chaining_and_validates_bounds() -> None:
    """Flat tile A must never chain with flat tile C through a textured bridge tile B."""
    flat_a = np.full((64, 64, 3), 40, dtype=np.uint8)
    bridge_b = np.full((64, 64, 3), 40, dtype=np.uint8)
    bridge_b[:32, :, :] = 45  # gray_std == 2.5 >= 2.0
    flat_c = np.full((64, 64, 3), 41, dtype=np.uint8)
    imgs = [flat_a, bridge_b, flat_c]
    gray_std = np.array([0.0, 2.5, 0.0], dtype=np.float64)

    confirmed = confirm_pairs(
        [(0, 1, 0), (1, 2, 0), (0, 2, 0)],
        load_fn=lambda i: imgs[i],
        gray_std=gray_std,
        max_mae=4.0,
        flat_std=2.0,
    )
    assert confirmed == []
    assert group_pairs(confirmed, 3) == []

    # Bounds and non-finite validation
    hashes = np.array([0, 1], dtype=np.uint64)
    with pytest.raises(ValueError, match="max_hamming"):
        find_near_duplicates(hashes, max_hamming=64)
    with pytest.raises(ValueError, match="max_hamming"):
        find_near_duplicates(hashes, max_hamming=255)
    with pytest.raises(ValueError, match="max_mae"):
        confirm_pairs([], lambda i: flat_a, gray_std, max_mae=float("nan"))
    with pytest.raises(ValueError, match="flat_std"):
        confirm_pairs([], lambda i: flat_a, gray_std, flat_std=float("inf"))


def test_scan_dataset_error_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="image directory not found"):
        scan_dataset(tmp_path)

    image_dir(tmp_path).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        scan_dataset(tmp_path)

    df = pd.DataFrame({"relpath": ["AnnualCrop/a.png"], "label": [0]})
    with pytest.raises(ValueError, match="class_names must be non-empty"):
        scan_dataset(tmp_path, manifest=df, class_names=())

    bad_label_df = pd.DataFrame({"relpath": ["AnnualCrop/a.png"], "label": [5]})
    with pytest.raises(ValueError, match="out of range"):
        scan_dataset(tmp_path, manifest=bad_label_df, class_names=("AnnualCrop",))


def test_duplicate_helpers_validation_and_edge_cases() -> None:
    with pytest.raises(ValueError, match="Length mismatch"):
        find_exact_duplicates(["a"], ["p1", "p2"])

    with pytest.raises(ValueError, match="Expected 1D hash array"):
        find_near_duplicates(np.zeros((2, 2), dtype=np.uint64))
    with pytest.raises(ValueError, match="max_hamming must be"):
        find_near_duplicates(np.zeros(2, dtype=np.uint64), max_hamming=-1)
    with pytest.raises(ValueError, match="chunk must be >= 1"):
        find_near_duplicates(np.zeros(2, dtype=np.uint64), chunk=0)

    # confirm_pairs validation & shape-mismatch skip
    gray_std = np.array([10.0, 10.0])
    with pytest.raises(ValueError, match="max_mae must be"):
        confirm_pairs([], lambda _: np.zeros((2, 2, 3)), gray_std, max_mae=-0.1)
    with pytest.raises(ValueError, match="flat_std must be"):
        confirm_pairs([], lambda _: np.zeros((2, 2, 3)), gray_std, flat_std=-0.1)

    shapes = [np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.uint8)]
    assert confirm_pairs([(1, 0, 0)], lambda i: shapes[i], gray_std) == []

    # Reversed pair index order normalizes to (lo, hi)
    same = [np.full((4, 4, 3), 20, dtype=np.uint8), np.full((4, 4, 3), 21, dtype=np.uint8)]
    assert confirm_pairs([(1, 0, 0)], lambda i: same[i], gray_std, max_mae=2.0) == [(0, 1, 1.0)]

    # group_pairs edge cases & validation
    assert group_pairs([], 5) == []
    assert group_pairs([(0, 1, 0.0), (2, 1, 0.0), (4, 3, 0.0)], 5) == [[0, 1, 2], [3, 4]]
    with pytest.raises(ValueError, match="n must be >= 0"):
        group_pairs([], -1)
    with pytest.raises(ValueError, match="out of range"):
        group_pairs([(0, 5, 0.0)], 5)


def test_class_hist_distance_properties() -> None:
    hist = np.zeros((4, 3, 256), dtype=np.int64)
    hist[0, :, 50] = 1000
    hist[1, :, 50] = 2000  # Identical normalized distribution to class 0
    hist[2, :, 200] = 1000  # Disjoint from class 0/1
    # Class 3 intentionally all zeros (empty class)

    dist = class_hist_distance(hist)
    assert dist.shape == (4, 4)
    assert np.allclose(dist, dist.T, atol=0.0)
    assert np.all(np.diag(dist) == 0.0)
    assert np.isclose(dist[0, 1], 0.0, atol=1e-12)
    assert dist[0, 2] > 10.0

    with pytest.raises(ValueError, match="Expected class_hist of shape"):
        class_hist_distance(np.zeros((4, 2, 256), dtype=np.int64))


def test_build_summary_write_json_and_load_duplicate_groups(tmp_path: Path) -> None:
    root, _df, classes = _build_synthetic_dataset(tmp_path)
    scan = scan_dataset(root, class_names=classes)
    exact = find_exact_duplicates(scan.pixel_hash, scan.relpaths)
    near_cand = find_near_duplicates(scan.dhash, max_hamming=2)
    img_root = image_dir(root)
    confirmed = confirm_pairs(
        near_cand,
        load_fn=lambda i: np.asarray(Image.open(img_root / scan.relpaths[i]).convert("RGB")),
        gray_std=scan.gray_std,
    )
    dist = class_hist_distance(scan.class_hist)
    digest = manifest_relpaths_sha256(scan.relpaths)

    # Write a matching split file so cross-split overlap is exercised
    split_file = tmp_path / "split.json"
    write_json(
        {
            "manifest_sha256": digest,
            "split_seed": 42,
            "splits": {
                "train": [0, 3, 4, 5, 6, 7],
                "val": [1, 8],
                "test": [2],
            },
        },
        split_file,
    )

    summary = build_summary(
        scan,
        exact_groups=exact,
        near_candidate_pairs=near_cand,
        confirmed_near_pairs=confirmed,
        dist_matrix=dist,
        class_names=classes,
        manifest_sha256=digest,
        split_path=split_file,
    )
    assert summary["channel_stats"]["scope"] == "full_dataset_eda_only"
    assert summary["duplicates"]["cross_split_overlap"]["groups_spanning_splits"] == 1
    assert summary["duplicates"]["cross_split_overlap"]["exact_groups_spanning_splits"] == 1
    assert summary["duplicates"]["cross_split_overlap"]["groups_by_split_combination"] == {
        "test+train+val": 1
    }

    # Mismatched or missing split file yields None
    summary_missing_split = build_summary(
        scan,
        exact_groups=exact,
        near_candidate_pairs=near_cand,
        confirmed_near_pairs=confirmed,
        dist_matrix=dist,
        class_names=classes,
        manifest_sha256=digest,
        split_path=tmp_path / "does_not_exist.json",
    )
    assert summary_missing_split["duplicates"]["cross_split_overlap"] is None

    bad_split = tmp_path / "bad_split.json"
    write_json({"manifest_sha256": "deadbeef", "splits": {}}, bad_split)
    summary_bad_split = build_summary(
        scan,
        exact_groups=exact,
        near_candidate_pairs=near_cand,
        confirmed_near_pairs=confirmed,
        dist_matrix=dist,
        class_names=classes,
        manifest_sha256=digest,
        split_path=bad_split,
    )
    assert summary_bad_split["duplicates"]["cross_split_overlap"] is None

    # write_json determinism, LF endings, rounding, and -0.0 normalization
    dup_payload = build_duplicate_groups_payload(
        exact_groups=exact,
        confirmed_near_pairs=confirmed,
        relpaths=scan.relpaths,
        manifest_sha256=digest,
    )
    dup_json = write_json(dup_payload, tmp_path / "out" / "duplicate_groups.json")
    raw_bytes = dup_json.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.endswith(b"\n")
    assert load_duplicate_groups(dup_json) == dup_payload["groups"]

    # Roundtrip with numpy types and -0.0
    sample_json = write_json(
        {
            "b": np.float64(-0.0000001),
            "a": np.int64(7),
            "flag": np.bool_(True),
            "arr": np.array([1.12345678, 2.0]),
        },
        tmp_path / "sample.json",
    )
    parsed = json.loads(sample_json.read_text(encoding="utf-8"))
    assert list(parsed.keys()) == ["a", "arr", "b", "flag"]
    assert parsed["b"] == 0.0
    assert parsed["arr"] == [1.123457, 2.0]

    with pytest.raises(ValueError, match="Non-finite float"):
        write_json({"x": float("nan")}, tmp_path / "nan.json")
    with pytest.raises(TypeError, match="Unsupported type"):
        write_json({"x": object()}, tmp_path / "obj.json")

    # load_duplicate_groups error paths
    bad_dup = tmp_path / "bad_dup.json"
    bad_dup.write_text('{"other": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'groups'"):
        load_duplicate_groups(bad_dup)
    bad_dup.write_text('{"groups": "nope"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="'groups' must be a list"):
        load_duplicate_groups(bad_dup)
    bad_dup.write_text('{"groups": [[1, 2]]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected list\\[str\\]"):
        load_duplicate_groups(bad_dup)


def test_all_five_plot_functions_write_valid_pngs_under_1mb(tmp_path: Path) -> None:
    root, df, classes = _build_synthetic_dataset(tmp_path)
    valid_df = df[df["relpath"] != "Forest/f_3_corrupt.png"].reset_index(drop=True)
    scan = scan_dataset(root, manifest=valid_df, class_names=classes)
    dist = class_hist_distance(scan.class_hist)

    out_dist = plot_class_distribution(
        {"AnnualCrop": 4, "Forest": 3, "SeaLake": 2},
        tmp_path / "figs" / "02-class-distribution.png",
    )
    out_grid = plot_sample_grid(
        root,
        valid_df,
        tmp_path / "figs" / "02-sample-grid.png",
        per_class=3,
        seed=0,
        class_names=classes,
    )
    out_hist = plot_channel_histograms(
        scan.class_hist,
        tmp_path / "figs" / "02-channel-histograms.png",
        class_names=classes,
    )
    out_sim = plot_class_similarity(
        dist,
        tmp_path / "figs" / "02-class-similarity.png",
        class_names=classes,
    )
    # Also test similarity plot with real CLASS_NAMES to exercise CONFUSABLE_PAIRS boxes
    full_dist = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.float64)
    full_dist[0, 6] = full_dist[6, 0] = 0.05
    out_sim_full = plot_class_similarity(
        full_dist,
        tmp_path / "figs" / "02-class-similarity-full.png",
        class_names=CLASS_NAMES,
    )
    # Duplicate examples: non-empty (same-class + cross-class) AND empty groups
    out_dup_nonempty = plot_duplicate_examples(
        root,
        [
            ["AnnualCrop/a_0.png", "AnnualCrop/a_1_exact.png", "AnnualCrop/a_2_near.png"],
            ["AnnualCrop/a_0.png", "SeaLake/s_0_flat.png"],
        ],
        tmp_path / "figs" / "02-duplicate-examples.png",
        max_groups=8,
    )
    out_dup_empty = plot_duplicate_examples(
        root,
        [],
        tmp_path / "figs" / "02-duplicate-examples-empty.png",
        max_groups=8,
    )

    for png in (
        out_dist,
        out_grid,
        out_hist,
        out_sim,
        out_sim_full,
        out_dup_nonempty,
        out_dup_empty,
    ):
        assert png.is_file()
        data = png.read_bytes()
        assert data.startswith(_PNG_MAGIC)
        assert len(data) < 1_000_000

    # Validation errors on bad plot inputs
    with pytest.raises(ValueError, match="Expected class_hist"):
        plot_channel_histograms(np.zeros((3, 2, 256)), tmp_path / "bad.png", class_names=classes)
    with pytest.raises(ValueError, match="Expected distance matrix"):
        plot_class_similarity(np.zeros((2, 2)), tmp_path / "bad.png", class_names=classes)
