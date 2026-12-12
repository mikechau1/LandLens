"""Tests for the EuroSAT data pipeline (src/data.py).

Split logic is tested on synthetic labels (no download needed). Tests marked
`needs_data` / `needs_splits` run against the real dataset and committed split files
and are skipped if those are not available.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src import data

# Real EuroSAT RGB class counts, in CLASS_NAMES order.
EUROSAT_COUNTS = [3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000]


def _has_data() -> bool:
    try:
        data.find_image_root()
        return True
    except FileNotFoundError:
        return False


def _has_splits() -> bool:
    d = data.default_splits_dir()
    return all((d / f).exists() for f in
               ("train.csv", "val.csv", "test.csv", "train_10.csv", "train_50.csv",
                data.NORM_STATS_FILE))


needs_data = pytest.mark.skipif(not _has_data(), reason="EuroSAT not downloaded")
needs_splits = pytest.mark.skipif(not _has_splits(), reason="split files not generated")


@pytest.fixture(scope="module")
def synthetic_labels():
    return np.repeat(np.arange(10), EUROSAT_COUNTS)


@pytest.fixture
def asymmetric_image():
    """64x64 RGB image that changes under any flip or rotation."""
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :] * 4      # left-right gradient
    arr[:, :, 1] = np.arange(64, dtype=np.uint8)[:, None] * 2      # top-bottom gradient
    arr[:8, :16, 2] = 255                                          # corner marker
    return Image.fromarray(arr)


# ------------------------------------------------------------------ class mapping
def test_class_mapping():
    assert data.NUM_CLASSES == 10
    assert len(set(data.CLASS_NAMES)) == 10
    assert data.CLASS_NAMES == sorted(data.CLASS_NAMES)  # matches ImageFolder ordering
    assert all(data.CLASS_TO_IDX[n] == i for i, n in enumerate(data.CLASS_NAMES))
    assert set(data.DISPLAY_NAMES) == set(data.CLASS_NAMES)
    assert data.DISPLAY_NAMES["SeaLake"] == "Sea/Lake"


# ---------------------------------------------------------- split logic (synthetic)
def test_split_sizes_and_disjoint(synthetic_labels):
    tr, va, te = data.stratified_split(synthetic_labels, seed=42)
    assert (len(tr), len(va), len(te)) == (18900, 4050, 4050)
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert len(set(tr) | set(va) | set(te)) == 27000


def test_split_is_stratified(synthetic_labels):
    tr, va, te = data.stratified_split(synthetic_labels, seed=42)
    full = np.bincount(synthetic_labels) / len(synthetic_labels)
    for idx in (tr, va, te):
        frac = np.bincount(synthetic_labels[idx], minlength=10) / len(idx)
        assert np.abs(frac - full).max() < 0.002


def test_split_is_deterministic(synthetic_labels):
    a = data.stratified_split(synthetic_labels, seed=42)
    b = data.stratified_split(synthetic_labels, seed=42)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_nested_subsets(synthetic_labels):
    tr, _, _ = data.stratified_split(synthetic_labels, seed=42)
    subs = data.nested_train_subsets(tr, synthetic_labels, seed=42)
    assert {k: len(v) for k, v in subs.items()} == {10: 1890, 50: 9450, 100: 18900}
    assert set(subs[10]) <= set(subs[50]) <= set(subs[100]) == set(tr)
    full = np.bincount(synthetic_labels[tr]) / len(tr)
    for idx in subs.values():
        frac = np.bincount(synthetic_labels[idx], minlength=10) / len(idx)
        assert np.abs(frac - full).max() < 0.002


# ------------------------------------------------------------------ normalization
def test_compute_norm_stats_matches_numpy(tmp_path):
    rng = np.random.default_rng(0)
    arrays = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(3)]
    for i, a in enumerate(arrays):
        Image.fromarray(a).save(tmp_path / f"{i}.png")
    stats = data.compute_norm_stats(tmp_path, [f"{i}.png" for i in range(3)])
    stacked = np.stack(arrays).astype(np.float64) / 255.0
    assert np.allclose(stats["mean"], stacked.mean(axis=(0, 1, 2)), atol=1e-5)
    assert np.allclose(stats["std"], stacked.std(axis=(0, 1, 2)), atol=1e-5)
    assert stats["n_images"] == 3


def test_resnet_uses_imagenet_normalization():
    assert data.get_normalization("resnet18") == (data.IMAGENET_MEAN, data.IMAGENET_STD)


# --------------------------------------------------------------------- transforms
@needs_splits
@pytest.mark.parametrize("model,size", [("cnn", 64), ("resnet18", 224)])
@pytest.mark.parametrize("augment", [False, True])
def test_transform_output_shape(asymmetric_image, model, size, augment):
    x = data.build_transform(model, augment=augment)(asymmetric_image)
    assert x.shape == (3, size, size) and x.dtype == torch.float32


@needs_splits
def test_preprocess_image_handles_any_size_upload():
    img = Image.new("RGBA", (300, 200), (10, 120, 200, 255))
    assert data.preprocess_image(img, "cnn").shape == (1, 3, 64, 64)
    assert data.preprocess_image(img, "resnet18").shape == (1, 3, 224, 224)


@needs_splits
@pytest.mark.parametrize("model", ["cnn", "resnet18"])
def test_eval_transform_is_deterministic(asymmetric_image, model):
    t = data.build_transform(model, augment=False)
    outs = [t(asymmetric_image) for _ in range(10)]
    assert all(torch.equal(outs[0], o) for o in outs)


@needs_splits
def test_train_augmentation_varies_output(asymmetric_image):
    torch.manual_seed(0)
    t = data.build_transform("cnn", augment=True)
    outs = {tuple(t(asymmetric_image).flatten()[:200].tolist()) for _ in range(30)}
    assert len(outs) > 1


@needs_splits
def test_augmentation_is_a_dihedral_transform(asymmetric_image):
    """Augmented output must equal the eval output under some flip/rotation (no other change)."""
    torch.manual_seed(1)
    base = data.build_transform("cnn", augment=False)(asymmetric_image)
    aug = data.build_transform("cnn", augment=True)(asymmetric_image)
    candidates = [torch.rot90(b, k, dims=(-2, -1))
                  for b in (base, base.flip(-1)) for k in range(4)]
    assert any(torch.allclose(aug, c) for c in candidates)


# ----------------------------------------------------------- real dataset / splits
@needs_data
def test_dataset_loading():
    ds = data.load_eurosat(download=False)
    assert len(ds) == 27000
    assert ds.classes == data.CLASS_NAMES
    img, label = ds[0]
    assert img.size == (64, 64) and img.mode == "RGB" and 0 <= label < 10


@needs_splits
def test_split_files_sizes_and_disjoint():
    tr, va, te = (data.read_split(s) for s in ("train", "val", "test"))
    assert (len(tr), len(va), len(te)) == (18900, 4050, 4050)
    sets = [set(df["filename"]) for df in (tr, va, te)]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert len(sets[0] | sets[1] | sets[2]) == 27000


@needs_splits
def test_split_files_labels_consistent():
    for split in ("train", "val", "test"):
        df = data.read_split(split)
        assert (df["class_name"].map(data.CLASS_TO_IDX) == df["label"]).all()
        assert (df["filename"].str.split("/").str[0] == df["class_name"]).all()


@needs_splits
def test_split_files_nested_subsets():
    subs = {f: set(data.read_split("train", f)["filename"]) for f in (10, 50, 100)}
    assert [len(subs[f]) for f in (10, 50, 100)] == [1890, 9450, 18900]
    assert subs[10] <= subs[50] <= subs[100]
    held_out = set(data.read_split("val")["filename"]) | set(data.read_split("test")["filename"])
    assert not subs[100] & held_out


@needs_splits
def test_norm_stats_file():
    stats = json.loads((data.default_splits_dir() / data.NORM_STATS_FILE).read_text())
    assert stats["n_images"] == 18900
    mean, std = data.get_normalization("cnn")
    assert len(mean) == len(std) == 3
    assert all(0 < m < 1 for m in mean) and all(0 < s < 1 for s in std)


@needs_data
@needs_splits
def test_build_dataset_items_and_train_only_augmentation():
    train = data.build_dataset("train", "cnn", augment=True, fraction=10)
    val = data.build_dataset("val", "resnet18")
    assert len(train) == 1890 and len(val) == 4050
    x, y = train[0]
    assert x.shape == (3, 64, 64) and isinstance(y, int)
    x, y = val[0]
    assert x.shape == (3, 224, 224)
    assert any(isinstance(t, data.RandomRot90) for t in train.transform.transforms)
    assert not any(isinstance(t, data.RandomRot90) for t in val.transform.transforms)


@needs_splits
@pytest.mark.parametrize("split", ["val", "test"])
def test_augmentation_rejected_for_eval_splits(split):
    with pytest.raises(ValueError):
        data.build_dataset(split, "cnn", augment=True)
    with pytest.raises(ValueError):
        data.build_dataset(split, "cnn", fraction=10)
