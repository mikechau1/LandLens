"""Unit tests for scripts/run_eda.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from landlens.data.eda import load_duplicate_groups, manifest_relpaths_sha256, write_json
from landlens.data.eurosat import CLASS_NAMES, ImageRecord, image_dir, manifest_path, write_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run_eda_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "run_eda.py"
    spec = importlib.util.spec_from_file_location("run_eda_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_tiny_eurosat(root: Path) -> list[str]:
    img_root = image_dir(root)
    rng = np.random.default_rng(2026)
    records: list[ImageRecord] = []
    relpaths: list[str] = []

    base_tile = rng.integers(15, 240, size=(64, 64, 3), dtype=np.uint8)
    for cls_idx, cls_name in enumerate(CLASS_NAMES[:2]):
        cls_dir = img_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for sample_idx in range(3):
            rel = f"{cls_name}/{cls_name}_{sample_idx}.jpg"
            if cls_idx == 0 and sample_idx in (0, 1):
                arr = base_tile
            else:
                arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_root / rel, format="JPEG", quality=95)
            records.append(
                ImageRecord(
                    index=len(records),
                    relpath=rel,
                    label=cls_idx,
                    class_name=cls_name,
                    sha256="0" * 64,
                    width=64,
                    height=64,
                    mode="RGB",
                )
            )
            relpaths.append(rel)

    write_manifest(records, manifest_path(root))
    return relpaths


def test_run_eda_full_and_no_figures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root = tmp_path / "data"
    relpaths = _make_tiny_eurosat(data_root)
    digest = manifest_relpaths_sha256(relpaths)

    split_path = tmp_path / "splits.json"
    write_json(
        {
            "manifest_sha256": digest,
            "split_seed": 42,
            "splits": {"train": [0, 2, 3], "val": [1, 4], "test": [5]},
        },
        split_path,
    )

    mod = _load_run_eda_module()

    figs_dir = tmp_path / "figures"
    art_dir = tmp_path / "artifacts"
    rc = mod.main(
        [
            "--root",
            str(data_root),
            "--figures-dir",
            str(figs_dir),
            "--artifacts-dir",
            str(art_dir),
            "--splits",
            str(split_path),
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "EDA complete: 6/6 tiles scanned" in stdout

    summary_path = art_dir / "eda_summary.json"
    dup_path = art_dir / "duplicate_groups.json"
    assert summary_path.is_file()
    assert dup_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["num_images"] == 6
    assert summary["manifest_sha256"] == digest
    assert summary["channel_stats"]["scope"] == "full_dataset_eda_only"
    assert summary["duplicates"]["exact_group_count"] == 1
    assert summary["duplicates"]["cross_split_overlap"]["groups_spanning_splits"] == 1
    assert load_duplicate_groups(dup_path) == [
        ["AnnualCrop/AnnualCrop_0.jpg", "AnnualCrop/AnnualCrop_1.jpg"]
    ]

    expected_figs = (
        "02-class-distribution.png",
        "02-sample-grid.png",
        "02-channel-histograms.png",
        "02-class-similarity.png",
        "02-duplicate-examples.png",
    )
    for name in expected_figs:
        assert (figs_dir / name).is_file()

    # --no-figures writes JSON only
    figs_dir_2 = tmp_path / "figures_skipped"
    art_dir_2 = tmp_path / "artifacts_2"
    rc_no_figs = mod.main(
        [
            "--root",
            str(data_root),
            "--figures-dir",
            str(figs_dir_2),
            "--artifacts-dir",
            str(art_dir_2),
            "--no-figures",
        ]
    )
    assert rc_no_figs == 0
    assert (art_dir_2 / "eda_summary.json").is_file()
    assert (art_dir_2 / "duplicate_groups.json").is_file()
    assert not figs_dir_2.exists()


def test_run_eda_missing_or_invalid_dataset_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_run_eda_module()

    # Missing dataset directory -> exit 1 with download_data.py hint
    rc_missing = mod.main(["--root", str(tmp_path / "missing")])
    assert rc_missing == 1
    err_missing = capsys.readouterr().err
    assert "scripts/download_data.py" in err_missing

    # Empty manifest -> exit 1 with hint
    bad_root = tmp_path / "empty_manifest"
    image_dir(bad_root).mkdir(parents=True)
    write_manifest([], manifest_path(bad_root))
    rc_empty = mod.main(["--root", str(bad_root)])
    assert rc_empty == 1
    err_empty = capsys.readouterr().err
    assert "scripts/download_data.py" in err_empty

    # Invalid CLI thresholds -> exit 2
    assert mod.main(["--max-hamming", "64"]) == 2
    assert mod.main(["--max-mae", "nan"]) == 2
    assert mod.main(["--flat-std", "-1"]) == 2


def test_run_eda_corrupt_early_tile_preserves_split_alignment(tmp_path: Path) -> None:
    """An early corrupt tile must not shift split indices in cross-split overlap reporting."""
    mod = _load_run_eda_module()
    data_root = tmp_path / "data"
    img_root = image_dir(data_root)

    # Index 0 is corrupt; indices 1 and 2 are exact duplicates placed in train (not cross-split)
    rng = np.random.default_rng(7)
    base_tile = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    other_tile = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    corrupt_path = img_root / "AnnualCrop" / "AnnualCrop_0.jpg"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"not-a-jpeg")

    for name, arr in (
        ("AnnualCrop_1.jpg", base_tile),
        ("AnnualCrop_2.jpg", base_tile),
        ("AnnualCrop_3.jpg", other_tile),
    ):
        Image.fromarray(arr).save(img_root / "AnnualCrop" / name, format="JPEG")

    relpaths = [
        "AnnualCrop/AnnualCrop_0.jpg",
        "AnnualCrop/AnnualCrop_1.jpg",
        "AnnualCrop/AnnualCrop_2.jpg",
        "AnnualCrop/AnnualCrop_3.jpg",
    ]
    records = [
        ImageRecord(i, rp, 0, "AnnualCrop", "0" * 64, 64, 64, "RGB")
        for i, rp in enumerate(relpaths)
    ]
    write_manifest(records, manifest_path(data_root))

    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_relpaths_sha256(relpaths),
                "split_seed": 42,
                "splits": {"train": [1, 2], "val": [0], "test": [3]},
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    art_dir = tmp_path / "artifacts"
    figs_dir = tmp_path / "figures"
    rc = mod.main(
        [
            "--root",
            str(data_root),
            "--splits",
            str(split_path),
            "--artifacts-dir",
            str(art_dir),
            "--figures-dir",
            str(figs_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((art_dir / "eda_summary.json").read_text(encoding="utf-8"))
    overlap = summary["duplicates"]["cross_split_overlap"]
    # Both duplicates (indices 1 & 2) are in train, so zero cross-split overlap!
    assert overlap["groups_spanning_splits"] == 0
    assert overlap["holdout_tiles_with_direct_train_match"] == {"test": 0, "val": 0}
