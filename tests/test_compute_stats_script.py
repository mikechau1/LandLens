"""Unit tests for scripts/compute_stats.py."""

import hashlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from landlens.data.stats import load_stats

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_compute_stats_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "compute_stats.py"
    spec = importlib.util.spec_from_file_location("compute_stats_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_fake_eurosat(root: Path) -> tuple[Path, Path]:
    """Create a tiny EuroSAT-like directory of 64x64 images and a split JSON."""
    image_dir = root / "eurosat" / "2750"
    rng = np.random.default_rng(2025)
    relpaths: list[str] = []
    for cls_name in ("AnnualCrop", "Forest"):
        cls_dir = image_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(3):
            rel = f"{cls_name}/{cls_name}_{idx}.png"
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(image_dir / rel)
            relpaths.append(rel)

    relpaths.sort()
    manifest_sha = hashlib.sha256("\n".join(relpaths).encode("utf-8")).hexdigest()
    splits_path = root / "splits" / "eurosat_70_15_15.json"
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_payload = {
        "dataset": "eurosat_rgb",
        "split_seed": 42,
        "manifest_sha256": manifest_sha,
        "splits": {
            "train": [0, 1, 3, 4],
            "val": [2],
            "test": [5],
        },
    }
    splits_path.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")
    return image_dir, splits_path


def _install_fake_splits_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a minimal protocol-compatible landlens.data.splits stub."""
    fake_mod = ModuleType("landlens.data.splits")

    def default_image_dir(data_root: str | Path) -> Path:
        return Path(data_root) / "eurosat" / "2750"

    def scan_manifest(image_dir: str | Path) -> SimpleNamespace:
        base = Path(image_dir)
        if not base.is_dir():
            raise FileNotFoundError(f"missing image dir: {base}")
        paths = sorted(p.relative_to(base).as_posix() for p in base.rglob("*.png"))
        sha = hashlib.sha256("\n".join(paths).encode("utf-8")).hexdigest()
        return SimpleNamespace(paths=paths, sha256=sha)

    def load_split_spec(path: str | Path) -> SimpleNamespace:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        splits_dict: dict[str, list[int]] = data["splits"]

        def indices(split: str) -> Sequence[int]:
            return splits_dict[split]

        def verify_manifest(manifest: SimpleNamespace) -> None:
            if manifest.sha256 != data["manifest_sha256"]:
                raise ValueError("manifest sha256 mismatch")

        return SimpleNamespace(
            dataset=data["dataset"],
            split_seed=data["split_seed"],
            manifest_sha256=data["manifest_sha256"],
            indices=indices,
            verify_manifest=verify_manifest,
        )

    fake_mod.default_image_dir = default_image_dir  # type: ignore[attr-defined]
    fake_mod.scan_manifest = scan_manifest  # type: ignore[attr-defined]
    fake_mod.load_split_spec = load_split_spec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "landlens.data.splits", fake_mod)


def test_compute_stats_write_and_check_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_fake_splits_module(monkeypatch)
    _image_dir, splits_path = _make_fake_eurosat(tmp_path)
    out_path = tmp_path / "out" / "eurosat_train_stats.json"

    mod = _load_compute_stats_module()

    # Write mode using --data-root (resolves default_image_dir)
    rc_write = mod.main(
        [
            "--data-root",
            str(tmp_path),
            "--splits",
            str(splits_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc_write == 0
    assert out_path.exists()
    out_text = capsys.readouterr().out
    assert "Wrote" in out_text

    loaded = load_stats(out_path)
    assert loaded.num_images == 4
    assert loaded.image_size == 64

    # --check mode passes (exit 0)
    rc_check = mod.main(
        [
            "--image-dir",
            str(tmp_path / "eurosat" / "2750"),
            "--splits",
            str(splits_path),
            "--out",
            str(out_path),
            "--check",
        ]
    )
    assert rc_check == 0
    assert "OK:" in capsys.readouterr().out


def test_compute_stats_check_drift_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_fake_splits_module(monkeypatch)
    image_dir, splits_path = _make_fake_eurosat(tmp_path)
    out_path = tmp_path / "stats.json"

    mod = _load_compute_stats_module()
    assert (
        mod.main(
            ["--image-dir", str(image_dir), "--splits", str(splits_path), "--out", str(out_path)]
        )
        == 0
    )
    capsys.readouterr()

    # Modify one training image (keeps manifest paths & sha256 identical, changes pixel values -> drift)
    first_train = image_dir / "AnnualCrop" / "AnnualCrop_0.png"
    Image.fromarray(np.full((64, 64, 3), 255, dtype=np.uint8), mode="RGB").save(first_train)

    rc_drift = mod.main(
        [
            "--image-dir",
            str(image_dir),
            "--splits",
            str(splits_path),
            "--out",
            str(out_path),
            "--check",
        ]
    )
    assert rc_drift == 1
    assert "drift" in capsys.readouterr().err.lower()


def test_compute_stats_errors_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_fake_splits_module(monkeypatch)
    image_dir, splits_path = _make_fake_eurosat(tmp_path)
    mod = _load_compute_stats_module()

    # Missing image directory -> exit 2
    rc_missing_dir = mod.main(
        [
            "--image-dir",
            str(tmp_path / "nope"),
            "--splits",
            str(splits_path),
            "--out",
            str(tmp_path / "stats.json"),
        ]
    )
    assert rc_missing_dir == 2
    assert "Error:" in capsys.readouterr().err

    # --check against missing stats file -> exit 2
    rc_missing_out = mod.main(
        [
            "--image-dir",
            str(image_dir),
            "--splits",
            str(splits_path),
            "--out",
            str(tmp_path / "missing_stats.json"),
            "--check",
        ]
    )
    assert rc_missing_out == 2
    assert "Error:" in capsys.readouterr().err

    # Manifest mismatch -> exit 2
    extra = image_dir / "Forest" / "Forest_extra.png"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8), mode="RGB").save(extra)
    rc_mismatch = mod.main(
        [
            "--image-dir",
            str(image_dir),
            "--splits",
            str(splits_path),
            "--out",
            str(tmp_path / "stats.json"),
        ]
    )
    assert rc_mismatch == 2
    assert "Error:" in capsys.readouterr().err
