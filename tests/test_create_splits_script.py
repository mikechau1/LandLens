"""CLI tests for scripts/create_splits.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from landlens.data.splits import load_split_spec

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_create_splits_module():
    script_path = REPO_ROOT / "scripts" / "create_splits.py"
    spec = importlib.util.spec_from_file_location("create_splits_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_dataset(root: Path) -> Path:
    img_dir = root / "eurosat" / "2750"
    for cls_name, count in [("AnnualCrop", 20), ("Forest", 20), ("Pasture", 20)]:
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (cls_dir / f"{cls_name}_{i:04d}.jpg").write_bytes(b"")
    return img_dir


def test_create_splits_write_and_check_pass(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _make_dataset(tmp_path)
    out_file = tmp_path / "out" / "split.json"
    mod = _load_create_splits_module()

    code = mod.main(["--data-root", str(tmp_path), "--out", str(out_file)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Manifest SHA256:" in out
    assert "train=42, val=9, test=9" in out
    assert "Train subsets:   10%=3, 50%=21, 100%=42" in out
    assert out_file.exists()

    loaded = load_split_spec(out_file)
    assert loaded.num_samples == 60
    assert list(loaded.subsets.keys()) == [10, 50]

    check_code = mod.main(["--data-root", str(tmp_path), "--out", str(out_file), "--check"])
    assert check_code == 0
    check_out = capsys.readouterr().out
    assert "Check passed" in check_out


def test_create_splits_check_detects_drift_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    img_dir = _make_dataset(tmp_path)
    out_file = tmp_path / "split.json"
    mod = _load_create_splits_module()

    assert mod.main(["--image-dir", str(img_dir), "--out", str(out_file)]) == 0
    capsys.readouterr()

    # Tamper with file content (even whitespace/CRLF drift should fail --check)
    out_file.write_bytes(out_file.read_bytes() + b"\n")
    code = mod.main(["--image-dir", str(img_dir), "--out", str(out_file), "--check"])
    assert code == 1
    assert "Drift detected" in capsys.readouterr().err


def test_create_splits_missing_data_or_missing_check_file_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_create_splits_module()
    out_file = tmp_path / "split.json"

    # Missing image directory
    code = mod.main(["--data-root", str(tmp_path / "missing"), "--out", str(out_file)])
    assert code == 2
    assert "SplitError" in capsys.readouterr().err

    # Existing dataset, but --check target does not exist
    img_dir = _make_dataset(tmp_path)
    code_missing_out = mod.main(
        ["--image-dir", str(img_dir), "--out", str(tmp_path / "absent.json"), "--check"]
    )
    assert code_missing_out == 2
    assert "does not exist" in capsys.readouterr().err

    # Invalid ratios
    code_bad_ratios = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--ratios",
            "0.5",
            "0.2",
            "0.2",
            "--out",
            str(out_file),
        ]
    )
    assert code_bad_ratios == 2
    assert "SplitError" in capsys.readouterr().err


def test_create_splits_custom_percents(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    img_dir = _make_dataset(tmp_path)
    out_file = tmp_path / "custom_percents.json"
    mod = _load_create_splits_module()

    code = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--percents",
            "25",
            "100",
            "--out",
            str(out_file),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "25%=" in out
    loaded = load_split_spec(out_file)
    assert list(loaded.subsets.keys()) == [25]

    bad_code = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--percents",
            "0",
            "50",
            "--out",
            str(out_file),
        ]
    )
    assert bad_code == 2
    assert "SplitError" in capsys.readouterr().err
