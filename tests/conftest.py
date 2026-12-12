import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from landlens.data.eurosat import CLASS_NAMES
from landlens.data.splits import build_split_spec, default_image_dir, save_split_spec, scan_manifest
from landlens.data.stats import compute_train_stats, save_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
_ENV_KEYS = ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")


@pytest.fixture
def configs_dir() -> Path:
    return REPO_ROOT / "configs"


@pytest.fixture(autouse=True)
def _restore_global_torch_state():
    det = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_det = torch.backends.cudnn.deterministic
    cudnn_bench = torch.backends.cudnn.benchmark
    env = {k: os.environ.get(k) for k in _ENV_KEYS}
    yield
    torch.use_deterministic_algorithms(det, warn_only=warn)
    torch.backends.cudnn.deterministic = cudnn_det
    torch.backends.cudnn.benchmark = cudnn_bench
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """10 classes x 20 tiles of class-specific colour + asymmetric block (140/30/30 split)."""
    root = tmp_path_factory.mktemp("eurosat")
    data_root = root / "data"
    img_dir = default_image_dir(data_root)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True)
        for i in range(20):
            arr = np.empty((64, 64, 3), dtype=np.uint8)
            arr[...] = (
                (25 * cls_idx + 20 + i) % 230,
                (40 * cls_idx + 50) % 230,
                (60 * cls_idx) % 230,
            )
            arr[:16, :12, :] = 250
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"{cls_name}_{i:04d}.jpg", quality=95)
    manifest = scan_manifest(img_dir)
    spec = build_split_spec(manifest, seed=42)
    split_path = root / "split.json"
    save_split_spec(spec, split_path)
    stats_path = root / "stats.json"
    save_stats(
        compute_train_stats(spec, manifest, img_dir, split_file=split_path.as_posix()), stats_path
    )
    return data_root, split_path, stats_path
