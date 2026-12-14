"""Unit tests for EuroSATDataset, Sample, DataError, and landlens.data lazy exports."""

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import landlens.data as data_pkg
from landlens.config import AugmentationConfig, DataConfig
from landlens.data.dataset import DataError, EuroSATDataset, Sample
from landlens.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NormalizationStats,
    build_train_transform,
)


def _write_rgb_jpg(path: Path, color: tuple[int, int, int], size: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size, size, 3), color, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=95)


def test_dataset_basic_properties_and_default_transform(tmp_path: Path) -> None:
    _write_rgb_jpg(tmp_path / "AnnualCrop" / "a0.jpg", (200, 50, 20))
    _write_rgb_jpg(tmp_path / "Forest" / "f0.jpg", (20, 180, 40))
    _write_rgb_jpg(tmp_path / "River" / "r0.jpg", (10, 60, 220))

    samples = [
        Sample("AnnualCrop/a0.jpg", 0),
        Sample("Forest/f0.jpg", 1),
        Sample("River/r0.jpg", 7),
    ]
    ds = EuroSATDataset(tmp_path, samples)

    assert len(ds) == 3
    assert ds.sample_ids == ("AnnualCrop/a0.jpg", "Forest/f0.jpg", "River/r0.jpg")
    assert ds.targets == (0, 1, 7)

    tensor, label = ds[0]
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert label == 0

    # Negative indexing works cleanly
    last_tensor, last_label = ds[-1]
    assert last_tensor.shape == (3, 64, 64)
    assert last_label == 7


def test_dataset_flat_relpath_without_subdirectory(tmp_path: Path) -> None:
    _write_rgb_jpg(tmp_path / "tile.jpg", (100, 120, 140))
    ds = EuroSATDataset(tmp_path, [Sample("tile.jpg", 0)], check_files=True)
    tensor, label = ds[0]
    assert tensor.shape == (3, 64, 64)
    assert label == 0


def test_dataset_pickle_roundtrip_with_and_without_transform(tmp_path: Path) -> None:
    _write_rgb_jpg(tmp_path / "Forest" / "f0.jpg", (40, 160, 60))
    samples = [Sample("Forest/f0.jpg", 1)]

    ds_plain = EuroSATDataset(tmp_path, samples)
    ds_plain_rt = pickle.loads(pickle.dumps(ds_plain))
    t1, y1 = ds_plain[0]
    t2, y2 = ds_plain_rt[0]
    assert y1 == y2 == 1
    assert torch.equal(t1, t2)

    norm = NormalizationStats(mean=IMAGENET_MEAN, std=IMAGENET_STD, source="imagenet")
    tf = build_train_transform(
        DataConfig(image_size=64),
        AugmentationConfig(enabled=True, hflip=True, vflip=True, rot90=True),
        norm,
    )
    ds_tf = EuroSATDataset(tmp_path, samples, transform=tf)
    ds_tf_rt = pickle.loads(pickle.dumps(ds_tf))
    assert ds_tf_rt.sample_ids == ds_tf.sample_ids
    assert ds_tf_rt.targets == ds_tf.targets
    out, lbl = ds_tf_rt[0]
    assert out.shape == (3, 64, 64)
    assert out.dtype == torch.float32
    assert lbl == 1


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_dataset_converts_non_rgb_modes_to_rgb(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "ClassA" / f"img_{mode}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fill = 128 if mode == "L" else (64, 128, 192, 255)
    Image.new(mode, (32, 32), color=fill).save(path)

    ds = EuroSATDataset(tmp_path, [Sample(f"ClassA/img_{mode}.png", 2)])
    tensor, label = ds[0]
    assert tensor.shape == (3, 32, 32)
    assert tensor.dtype == torch.float32
    assert label == 2


def test_dataset_empty_samples_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="at least one sample"):
        EuroSATDataset(tmp_path, [])


def test_dataset_missing_image_dir_raises_with_download_hint(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(DataError, match=r"download_data\.py"):
        EuroSATDataset(missing_dir, [Sample("Forest/f0.jpg", 0)], check_files=True)


def test_dataset_missing_files_check_files_true_and_false(tmp_path: Path) -> None:
    _write_rgb_jpg(tmp_path / "Forest" / "present.jpg", (10, 200, 10))
    samples = [
        Sample("Forest/present.jpg", 0),
        Sample("Forest/missing_a.jpg", 0),
        Sample("MissingClass/missing_b.jpg", 1),
        Sample("MissingClass/missing_c.jpg", 1),
        Sample("MissingClass/missing_d.jpg", 1),
        Sample("MissingClass/missing_e.jpg", 1),
        Sample("MissingClass/missing_f.jpg", 1),
    ]

    with pytest.raises(DataError, match=r"Missing 6 image file\(s\).*\.\.\..*download_data\.py"):
        EuroSATDataset(tmp_path, samples, check_files=True)

    # Fewer than 6 missing -> no ellipsis
    with pytest.raises(DataError, match=r"Missing 1 image file\(s\).*missing_a\.jpg"):
        EuroSATDataset(tmp_path, samples[:2], check_files=True)

    # check_files=False defers error until __getitem__
    ds = EuroSATDataset(tmp_path, samples[:2], check_files=False)
    tensor, label = ds[0]
    assert tensor.shape == (3, 64, 64)
    assert label == 0
    with pytest.raises(DataError, match=r"missing_a\.jpg"):
        _ = ds[1]


def test_dataset_corrupt_jpeg_raises_data_error_with_path(tmp_path: Path) -> None:
    bad_path = tmp_path / "Forest" / "corrupt.jpg"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"not a valid jpeg payload")

    ds = EuroSATDataset(tmp_path, [Sample("Forest/corrupt.jpg", 1)], check_files=True)
    with pytest.raises(DataError, match=r"corrupt\.jpg"):
        _ = ds[0]


@pytest.mark.parametrize("bad_index", [2, 100, -3])
def test_dataset_out_of_range_raises_index_error(tmp_path: Path, bad_index: int) -> None:
    _write_rgb_jpg(tmp_path / "Forest" / "a.jpg", (10, 100, 10))
    _write_rgb_jpg(tmp_path / "Forest" / "b.jpg", (20, 110, 20))
    ds = EuroSATDataset(tmp_path, [Sample("Forest/a.jpg", 0), Sample("Forest/b.jpg", 0)])

    with pytest.raises(IndexError):
        _ = ds[bad_index]


def test_data_package_lazy_exports() -> None:
    assert "EuroSATDataset" in dir(data_pkg)
    assert data_pkg.EuroSATDataset is EuroSATDataset
    assert data_pkg.Sample is Sample
    assert data_pkg.DataError is DataError
    assert data_pkg.NUM_CLASSES == 10
    with pytest.raises(AttributeError, match="no attribute"):
        _ = data_pkg.nonexistent_symbol_xyz
