"""Validation tests for committed M2-02 EuroSAT EDA artifacts and figures."""

from __future__ import annotations

import json
from pathlib import Path

from landlens.data.eda import load_duplicate_groups
from landlens.data.eurosat import CLASS_INFO, CLASS_NAMES, NUM_IMAGES

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "docs" / "crisp-dm" / "artifacts"
FIGURES_DIR = REPO_ROOT / "docs" / "crisp-dm" / "figures"
SPLITS_FILE = REPO_ROOT / "splits" / "eurosat_70_15_15.json"

SUMMARY_PATH = ARTIFACTS_DIR / "eda_summary.json"
DUPLICATES_PATH = ARTIFACTS_DIR / "duplicate_groups.json"
EXPECTED_FIGURES: tuple[str, ...] = (
    "02-class-distribution.png",
    "02-sample-grid.png",
    "02-channel-histograms.png",
    "02-class-similarity.png",
    "02-duplicate-examples.png",
)
MAX_FILE_BYTES = 1_000 * 1024
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_committed_eda_json_artifacts_are_valid_and_consistent() -> None:
    assert SUMMARY_PATH.is_file(), f"Missing committed artifact: {SUMMARY_PATH}"
    assert DUPLICATES_PATH.is_file(), f"Missing committed artifact: {DUPLICATES_PATH}"

    for path in (SUMMARY_PATH, DUPLICATES_PATH):
        raw = path.read_bytes()
        assert 0 < len(raw) < MAX_FILE_BYTES
        assert b"\r\n" not in raw, f"{path.name} must use LF line endings"
        assert raw.endswith(b"\n"), f"{path.name} must end with a trailing newline"

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    duplicates = json.loads(DUPLICATES_PATH.read_text(encoding="utf-8"))

    assert summary["num_images"] == NUM_IMAGES
    assert summary["num_scanned"] == NUM_IMAGES
    assert summary["num_classes"] == len(CLASS_NAMES)
    assert summary["class_names"] == list(CLASS_NAMES)
    assert summary["class_counts"] == dict(CLASS_INFO.expected_counts)

    assert summary["channel_stats"]["scope"] == "full_dataset_eda_only"
    assert len(summary["channel_stats"]["mean"]) == 3
    assert len(summary["channel_stats"]["std"]) == 3

    assert summary["quality"]["corrupt_count"] == 0
    assert summary["quality"]["wrong_size_count"] == 0
    assert summary["quality"]["wrong_mode_count"] == 0

    assert summary["manifest_sha256"] == duplicates["manifest_sha256"]
    if SPLITS_FILE.is_file():
        splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
        assert summary["manifest_sha256"] == splits["manifest_sha256"]

    loaded_groups = load_duplicate_groups(DUPLICATES_PATH)
    assert len(loaded_groups) == summary["duplicates"]["combined_group_count"]
    assert sum(len(g) for g in loaded_groups) == summary["duplicates"]["combined_tile_count"]


def test_committed_eda_figures_exist_and_under_size_limit() -> None:
    for fig_name in EXPECTED_FIGURES:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.is_file(), f"Missing committed figure: {fig_path}"
        raw = fig_path.read_bytes()
        assert raw.startswith(_PNG_MAGIC), f"{fig_name} is not a valid PNG"
        assert 1024 < len(raw) < MAX_FILE_BYTES, (
            f"{fig_name} size {len(raw)} bytes outside expected range"
        )
