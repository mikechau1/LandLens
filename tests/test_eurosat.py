"""Unit tests for EuroSAT metadata, verification, and manifest I/O."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torchvision.datasets
from PIL import Image

from landlens.data.eurosat import (
    CLASS_INFO,
    CLASS_NAMES,
    CLASS_TO_IDX,
    CONFUSABLE_PAIRS,
    DATASET,
    IMAGE_SIZE,
    NUM_CHANNELS,
    NUM_CLASSES,
    NUM_IMAGES,
    ClassInfo,
    DatasetVerificationError,
    eurosat_dir,
    image_dir,
    load_class_info,
    manifest_path,
    read_manifest,
    scan_records,
    verify_dataset,
    write_manifest,
)


def _tiny_class_info(per_class: int = 2) -> ClassInfo:
    return ClassInfo(
        names=CLASS_NAMES,
        display_names=CLASS_INFO.display_names,
        expected_counts=dict.fromkeys(CLASS_NAMES, per_class),
    )


def _save_tile(path: Path, *, size: tuple[int, int] = (64, 64), mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    color: int | tuple[int, int, int] = 128 if mode == "L" else (40, 120, 200)
    Image.new(mode, size, color=color).save(path, format="JPEG")


def _make_synthetic_dataset(root: Path, *, per_class: int = 2) -> ClassInfo:
    info = _tiny_class_info(per_class=per_class)
    base = image_dir(root)
    for class_name in info.names:
        for i in range(1, per_class + 1):
            _save_tile(base / class_name / f"{class_name}_{i}.jpg")
    return info


def test_module_constants_and_default_class_info() -> None:
    assert DATASET == "eurosat_rgb"
    assert IMAGE_SIZE == 64
    assert NUM_CHANNELS == 3
    assert NUM_CLASSES == 10
    assert NUM_IMAGES == 27_000
    assert len(CONFUSABLE_PAIRS) == 5
    for left, right in CONFUSABLE_PAIRS:
        assert left in CLASS_TO_IDX
        assert right in CLASS_TO_IDX

    assert len(CLASS_NAMES) == 10
    assert list(CLASS_NAMES) == sorted(CLASS_NAMES)
    expected_map = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    assert expected_map == CLASS_TO_IDX
    assert CLASS_INFO.total_expected == NUM_IMAGES
    assert len(CLASS_INFO.display_names) == NUM_CLASSES


def test_path_helpers(tmp_path: Path) -> None:
    assert eurosat_dir(tmp_path) == tmp_path / "eurosat"
    assert image_dir(tmp_path) == tmp_path / "eurosat" / "2750"
    assert manifest_path(tmp_path) == tmp_path / "eurosat" / "manifest.csv"


def test_load_class_info_explicit_path_and_errors(tmp_path: Path) -> None:
    valid = {
        "schema_version": 1,
        "dataset": "eurosat_rgb",
        "class_names": ["Alpha", "Beta"],
        "display_names": ["Alpha Tile", "Beta Tile"],
        "expected_counts": {"Alpha": 3, "Beta": 4},
    }
    good_path = tmp_path / "good.json"
    good_path.write_text(json.dumps(valid), encoding="utf-8", newline="\n")
    loaded = load_class_info(good_path)
    assert loaded.names == ("Alpha", "Beta")
    assert loaded.class_to_idx == {"Alpha": 0, "Beta": 1}
    assert loaded.total_expected == 7

    bad_payloads: list[tuple[object, str]] = [
        (["not", "a", "dict"], "top level"),
        ({**valid, "schema_version": 2}, "schema_version"),
        ({**valid, "schema_version": True}, "schema_version"),
        ({**valid, "class_names": []}, "non-empty list"),
        ({**valid, "class_names": ["Alpha", "Alpha"]}, "duplicate"),
        ({**valid, "class_names": ["Beta", "Alpha"]}, "sorted"),
        ({**valid, "display_names": ["OnlyOne"]}, "display_names"),
        ({**valid, "expected_counts": [1, 2]}, "expected_counts must be"),
        ({**valid, "expected_counts": {"Alpha": 3}}, "keys must exactly match"),
        ({**valid, "expected_counts": {"Alpha": 0, "Beta": 4}}, "positive integer"),
        ({**valid, "expected_counts": {"Alpha": True, "Beta": 4}}, "positive integer"),
    ]
    for idx, (payload, match) in enumerate(bad_payloads):
        bad_path = tmp_path / f"bad_{idx}.json"
        bad_path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
        with pytest.raises(ValueError, match=match):
            load_class_info(bad_path)


def test_scan_records_canonical_order_and_ignored_files(tmp_path: Path) -> None:
    info = _make_synthetic_dataset(tmp_path, per_class=2)
    # OS metadata files and non-jpg files should be skipped by scan_records.
    (image_dir(tmp_path) / "AnnualCrop" / ".DS_Store").write_bytes(b"junk")
    (image_dir(tmp_path) / "AnnualCrop" / "Thumbs.db").write_bytes(b"junk")
    (image_dir(tmp_path) / "AnnualCrop" / "notes.txt").write_text("hi", encoding="utf-8")

    records = scan_records(tmp_path, class_info=info, hash_files=True)
    assert len(records) == 20
    assert [r.index for r in records] == list(range(20))
    assert all("/" in r.relpath and "\\" not in r.relpath for r in records)
    assert all(len(r.sha256) == 64 for r in records)
    assert all((r.width, r.height, r.mode) == (64, 64, "RGB") for r in records)
    assert records[0].relpath == "AnnualCrop/AnnualCrop_1.jpg"
    assert records[0].label == 0
    assert records[-1].relpath == "SeaLake/SeaLake_2.jpg"
    assert records[-1].label == 9

    no_hash_records = scan_records(tmp_path, class_info=info, hash_files=False)
    assert all(r.sha256 == "" for r in no_hash_records)


def test_scan_records_error_cases(tmp_path: Path) -> None:
    info = _tiny_class_info(per_class=1)
    with pytest.raises(FileNotFoundError, match="image directory"):
        scan_records(tmp_path, class_info=info)

    _make_synthetic_dataset(tmp_path, per_class=1)
    (image_dir(tmp_path) / "SeaLake" / "SeaLake_1.jpg").unlink()
    (image_dir(tmp_path) / "SeaLake").rmdir()
    with pytest.raises(FileNotFoundError, match="Missing EuroSAT class"):
        scan_records(tmp_path, class_info=info)

    # Restore SeaLake and test corrupt, wrong size, wrong mode.
    _save_tile(image_dir(tmp_path) / "SeaLake" / "SeaLake_1.jpg")
    (image_dir(tmp_path) / "Forest" / "Forest_1.jpg").write_bytes(b"not-a-jpeg")
    with pytest.raises(ValueError, match="Corrupt image"):
        scan_records(tmp_path, class_info=info)

    _save_tile(image_dir(tmp_path) / "Forest" / "Forest_1.jpg", size=(32, 32))
    with pytest.raises(ValueError, match="expected \\(64, 64\\)"):
        scan_records(tmp_path, class_info=info)

    _save_tile(image_dir(tmp_path) / "Forest" / "Forest_1.jpg", size=(64, 64), mode="L")
    with pytest.raises(ValueError, match="expected 'RGB'"):
        scan_records(tmp_path, class_info=info)


def test_verify_dataset_ok_and_torchvision_order(tmp_path: Path) -> None:
    info = _make_synthetic_dataset(tmp_path, per_class=2)
    # Ignored OS files should not fail verification.
    (image_dir(tmp_path) / ".DS_Store").write_bytes(b"x")
    (image_dir(tmp_path) / "AnnualCrop" / "Thumbs.db").write_bytes(b"x")

    report = verify_dataset(tmp_path, class_info=info, check_torchvision_order=True)
    assert report.ok is True
    assert report.num_images == 20
    assert report.order_matches_torchvision is True
    assert "OK" in report.summary()

    report_no_tv = verify_dataset(
        tmp_path,
        class_info=info,
        check_torchvision_order=False,
        hash_files=False,
    )
    assert report_no_tv.ok is True
    assert report_no_tv.order_matches_torchvision is None


def test_verify_dataset_missing_root(tmp_path: Path) -> None:
    info = _tiny_class_info(per_class=2)
    report = verify_dataset(tmp_path, class_info=info)
    assert report.ok is False
    assert report.num_images == 0
    assert report.missing_classes == list(CLASS_NAMES)
    assert report.order_matches_torchvision is None
    assert "FAILED" in report.summary()
    assert "missing_classes" in report.summary()


def test_verify_dataset_detects_all_failure_modes(tmp_path: Path) -> None:
    info = _make_synthetic_dataset(tmp_path, per_class=2)
    base = image_dir(tmp_path)

    # 1. Corrupt/truncated JPEG
    (base / "AnnualCrop" / "AnnualCrop_1.jpg").write_bytes(b"\xff\xd8\xff\xe0truncated")
    # 2. Wrong size
    _save_tile(base / "Forest" / "Forest_1.jpg", size=(32, 64))
    # 3. Wrong mode (grayscale)
    _save_tile(base / "Highway" / "Highway_1.jpg", mode="L")
    # 4. Count mismatch (extra jpg in Industrial)
    _save_tile(base / "Industrial" / "Industrial_3.jpg")
    # 5. Missing class (Pasture)
    for f in (base / "Pasture").iterdir():
        f.unlink()
    (base / "Pasture").rmdir()
    # 6. Extra dir at root and inside class dir
    (base / "UnexpectedClass").mkdir()
    (base / "River" / "nested_dir").mkdir()
    # 7. Extra non-jpg files at root and inside class dir
    (base / "README.txt").write_text("extra", encoding="utf-8")
    (base / "River" / "extra.png").write_bytes(b"png")

    report = verify_dataset(tmp_path, class_info=info)
    assert report.ok is False
    assert report.corrupt == ["AnnualCrop/AnnualCrop_1.jpg"]
    assert report.wrong_size == ["Forest/Forest_1.jpg"]
    assert report.wrong_mode == ["Highway/Highway_1.jpg"]
    assert report.missing_classes == ["Pasture"]
    assert "UnexpectedClass" in report.extra_dirs
    assert "River/nested_dir" in report.extra_dirs
    assert "README.txt" in report.extra_files
    assert "River/extra.png" in report.extra_files
    assert report.count_mismatches["Industrial"] == (3, 2)
    assert report.count_mismatches["Pasture"] == (0, 2)
    assert report.order_matches_torchvision is None

    summary = report.summary()
    for token in (
        "FAILED",
        "missing_classes",
        "extra_dirs",
        "extra_files",
        "corrupt",
        "wrong_size",
        "wrong_mode",
        "count_mismatches",
    ):
        assert token in summary

    err = DatasetVerificationError(report)
    assert err.report is report
    assert "FAILED" in str(err)


def test_verify_dataset_empty_class_and_mislabeled_png(tmp_path: Path) -> None:
    """Empty class dir returns structured VerificationReport; PNG with .jpg suffix is rejected."""
    info = _make_synthetic_dataset(tmp_path, per_class=2)
    base = image_dir(tmp_path)

    # Empty class directory (present on disk, zero tiles)
    for f in (base / "Pasture").iterdir():
        f.unlink()

    report_empty = verify_dataset(tmp_path, class_info=info, check_torchvision_order=True)
    assert report_empty.ok is False
    assert report_empty.count_mismatches["Pasture"] == (0, 2)
    assert report_empty.order_matches_torchvision is None

    # Restore Pasture tiles and replace one tile with a PNG saved under a .jpg extension
    for idx in range(1, 3):
        _save_tile(base / "Pasture" / f"Pasture_{idx}.jpg")
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(
        base / "Forest" / "Forest_1.jpg", format="PNG"
    )
    report_png = verify_dataset(tmp_path, class_info=info, check_torchvision_order=True)
    assert report_png.ok is False
    assert report_png.corrupt == ["Forest/Forest_1.jpg"]


def test_verify_manifest_matches_detects_missing_and_drift(tmp_path: Path) -> None:
    from landlens.data.eurosat import verify_manifest_matches

    info = _make_synthetic_dataset(tmp_path, per_class=1)
    records = scan_records(tmp_path, class_info=info, hash_files=True)

    ok, msg = verify_manifest_matches(tmp_path, records, check_hashes=True)
    assert ok is False
    assert "missing" in msg.lower()

    write_manifest(records, manifest_path(tmp_path))
    ok, msg = verify_manifest_matches(tmp_path, records, check_hashes=True)
    assert ok is True
    assert "OK" in msg

    # Corrupt one hash in manifest.csv -> detected when check_hashes=True
    m_path = manifest_path(tmp_path)
    m_path.write_text(
        m_path.read_text(encoding="utf-8").replace(records[0].sha256, "0" * 64),
        encoding="utf-8",
        newline="\n",
    )
    ok_hash, msg_hash = verify_manifest_matches(tmp_path, records, check_hashes=True)
    assert ok_hash is False
    assert "SHA-256" in msg_hash
    ok_no_hash, _ = verify_manifest_matches(tmp_path, records, check_hashes=False)
    assert ok_no_hash is True


def test_verify_dataset_torchvision_order_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = _make_synthetic_dataset(tmp_path, per_class=2)
    real_cls = torchvision.datasets.EuroSAT

    class ReversedEuroSAT(real_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.samples = list(reversed(self.samples))

    monkeypatch.setattr(torchvision.datasets, "EuroSAT", ReversedEuroSAT)
    report = verify_dataset(tmp_path, class_info=info, check_torchvision_order=True)
    assert report.order_matches_torchvision is False
    assert report.ok is False
    assert "order_matches_torchvision: False" in report.summary()


def test_manifest_roundtrip_lf_and_dtypes(tmp_path: Path) -> None:
    info = _make_synthetic_dataset(tmp_path, per_class=2)
    records = scan_records(tmp_path, class_info=info, hash_files=False)
    out = write_manifest(records, manifest_path(tmp_path))

    raw = out.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")

    # Readable via data root, eurosat_dir, and direct CSV path.
    for target in (tmp_path, eurosat_dir(tmp_path), out):
        df = read_manifest(target)
        assert len(df) == 20
        assert df["index"].dtype == pd.Series([0], dtype="int64").dtype
        assert df["label"].dtype == pd.Series([0], dtype="int64").dtype
        assert df["width"].dtype == pd.Series([0], dtype="int64").dtype
        assert df["height"].dtype == pd.Series([0], dtype="int64").dtype
        assert all(val == "" for val in df["sha256"].tolist())
        assert df.loc[0, "relpath"] == "AnnualCrop/AnnualCrop_1.jpg"

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("index,relpath\n0,a.jpg\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="missing required columns"):
        read_manifest(bad_csv)
