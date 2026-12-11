"""End-to-end CLI tests for ``scripts/compute_stats.py`` using real ``landlens.data.splits``."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from landlens.data.splits import build_split_spec, save_split_spec, scan_manifest
from landlens.data.stats import load_stats

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compute_stats.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("compute_stats_script", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_real_eurosat_fixture(root: Path) -> tuple[Path, Path]:
    img_dir = root / "eurosat" / "2750"
    rng = np.random.default_rng(123)
    for cls_name in ("AnnualCrop", "Forest"):
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(10):
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"{cls_name}_{i}.jpg", format="JPEG")
    manifest = scan_manifest(img_dir)
    split_spec = build_split_spec(manifest, seed=42)
    split_path = save_split_spec(split_spec, root / "splits.json")
    return img_dir, split_path


def test_compute_stats_cli_write_and_byte_exact_check(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script()
    img_dir, split_path = _make_real_eurosat_fixture(tmp_path)
    out_path = tmp_path / "train_stats.json"

    rc = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--splits",
            str(split_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert "Wrote" in capsys.readouterr().out
    stats = load_stats(out_path)
    assert stats.num_images == 14
    assert stats.train_indices_sha256 is not None

    # --check passes byte-for-byte
    rc_check = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--splits",
            str(split_path),
            "--out",
            str(out_path),
            "--check",
        ]
    )
    assert rc_check == 0
    assert "OK:" in capsys.readouterr().out

    # Mutating provenance (split_seed) while keeping mean/std intact MUST trigger drift (exit 1)!
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["split_seed"] = 99
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    rc_drift = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--splits",
            str(split_path),
            "--out",
            str(out_path),
            "--check",
        ]
    )
    assert rc_drift == 1
    assert "Stats drift detected" in capsys.readouterr().err


def test_compute_stats_cli_error_paths_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script()
    img_dir, split_path = _make_real_eurosat_fixture(tmp_path)

    # Missing image dir -> exit 2
    assert mod.main(["--image-dir", str(tmp_path / "missing"), "--splits", str(split_path)]) == 2
    assert "Error:" in capsys.readouterr().err

    # --check against missing stats file -> exit 2
    rc_missing = mod.main(
        [
            "--image-dir",
            str(img_dir),
            "--splits",
            str(split_path),
            "--out",
            str(tmp_path / "nonexistent.json"),
            "--check",
        ]
    )
    assert rc_missing == 2
    assert "Error:" in capsys.readouterr().err
