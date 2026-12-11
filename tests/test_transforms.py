"""Unit tests for normalization resolution and torchvision v2 train/eval transforms."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2

from landlens.config import AugmentationConfig, Config, DataConfig
from landlens.data.stats import StatsError, accumulate_channel_stats, save_stats
from landlens.data.transforms import (
    EUROSAT_NATIVE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NormalizationStats,
    RandomRot90,
    build_eval_transform,
    build_train_transform,
    build_transforms,
    resolve_normalization,
)


def _asymmetric_rgb_uint8(size: int = 8) -> np.ndarray:
    """Create a uint8 (H, W, 3) array whose 8 dihedral D4 symmetries are pairwise distinct."""
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    # Break both rotational and reflectional symmetries with distinct pixels in an L-shape.
    arr[0, 1] = [255, 10, 20]
    arr[0, 2] = [10, 240, 30]
    arr[1, 1] = [20, 30, 230]
    arr[2, 3] = [180, 90, 45]
    return arr


def _d4_symmetries(img: np.ndarray) -> set[bytes]:
    """Return the exact 8 dihedral symmetries of a uint8 (H, W, 3) array."""
    variants: set[bytes] = set()
    for flip in (False, True):
        base = np.flip(img, axis=1) if flip else img
        for k in range(4):
            variants.add(np.ascontiguousarray(np.rot90(base, k=k, axes=(0, 1))).tobytes())
    assert len(variants) == 8
    return variants


def _tensor_to_uint8_hwc(tensor: torch.Tensor, norm: NormalizationStats) -> np.ndarray:
    mean = torch.tensor(norm.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(norm.std, dtype=torch.float32).view(3, 1, 1)
    unnorm = tensor * std + mean
    uint8_chw = torch.round(unnorm * 255.0).clamp(0, 255).to(torch.uint8)
    return np.ascontiguousarray(uint8_chw.permute(1, 2, 0).numpy())


def _write_dummy_stats(path: Path, *, manifest_sha256: str = "sha-test") -> Path:
    rng = np.random.default_rng(42)
    imgs = [rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8) for _ in range(4)]
    base = accumulate_channel_stats(imgs, image_size=8)
    from dataclasses import replace

    stats = replace(base, manifest_sha256=manifest_sha256, split_seed=42)
    return save_stats(stats, path)


def test_d4_full_dihedral_symmetries() -> None:
    arr = _asymmetric_rgb_uint8(8)
    pil_img = Image.fromarray(arr, mode="RGB")
    expected_d4 = _d4_symmetries(arr)

    norm = NormalizationStats(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25), source="train_stats")
    data_cfg = DataConfig(image_size=EUROSAT_NATIVE_SIZE)
    aug_cfg = AugmentationConfig(enabled=True, hflip=True, vflip=True, rot90=True)
    tf = build_train_transform(data_cfg, aug_cfg, norm)

    seen: set[bytes] = set()
    for seed in range(200):
        torch.manual_seed(seed)
        out = tf(pil_img)
        recovered = _tensor_to_uint8_hwc(out, norm).tobytes()
        assert recovered in expected_d4
        seen.add(recovered)

    assert len(seen) == 8


@pytest.mark.parametrize(
    ("hflip", "vflip", "rot90", "expected_count"),
    [
        (True, False, False, 2),
        (False, True, False, 2),
        (False, False, True, 4),
        (False, False, False, 1),
    ],
)
def test_individual_augmentation_flags(
    hflip: bool,
    vflip: bool,
    rot90: bool,
    expected_count: int,
) -> None:
    arr = _asymmetric_rgb_uint8(8)
    pil_img = Image.fromarray(arr, mode="RGB")
    expected_d4 = _d4_symmetries(arr)

    norm = NormalizationStats(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), source="train_stats")
    data_cfg = DataConfig(image_size=EUROSAT_NATIVE_SIZE)
    aug_cfg = AugmentationConfig(enabled=True, hflip=hflip, vflip=vflip, rot90=rot90)
    tf = build_train_transform(data_cfg, aug_cfg, norm)

    seen: set[bytes] = set()
    for seed in range(120):
        torch.manual_seed(seed)
        out = tf(pil_img)
        recovered = _tensor_to_uint8_hwc(out, norm).tobytes()
        assert recovered in expected_d4
        seen.add(recovered)

    assert len(seen) == expected_count


def test_augmentation_disabled_matches_eval_across_seeds() -> None:
    arr = _asymmetric_rgb_uint8(16)
    pil_img = Image.fromarray(arr, mode="RGB")
    norm = NormalizationStats(mean=IMAGENET_MEAN, std=IMAGENET_STD, source="imagenet")
    data_cfg = DataConfig(image_size=EUROSAT_NATIVE_SIZE, normalization="imagenet")
    aug_cfg = AugmentationConfig(enabled=False, hflip=True, vflip=True, rot90=True)

    train_tf = build_train_transform(data_cfg, aug_cfg, norm)
    eval_tf = build_eval_transform(data_cfg, norm)

    ref = eval_tf(pil_img)
    for seed in range(25):
        torch.manual_seed(seed)
        assert torch.equal(train_tf(pil_img), ref)


def test_eval_transform_deterministic_no_random_and_exact_formula() -> None:
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    norm = NormalizationStats(mean=(0.3, 0.4, 0.5), std=(0.15, 0.2, 0.25), source="train_stats")
    data_cfg = DataConfig(image_size=EUROSAT_NATIVE_SIZE)

    eval_tf = build_eval_transform(data_cfg, norm)
    for op in eval_tf.transforms:
        assert not isinstance(op, RandomRot90)
        assert not type(op).__name__.startswith("Random")

    outputs = []
    for seed in range(10):
        torch.manual_seed(seed)
        outputs.append(eval_tf(pil_img))

    for out in outputs[1:]:
        assert torch.equal(out, outputs[0])

    # Exact formula check: (x / 255.0 - mean) / std within 1e-6.
    x = torch.from_numpy(arr).permute(2, 0, 1).to(torch.float32) / 255.0
    mean = torch.tensor(norm.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(norm.std, dtype=torch.float32).view(3, 1, 1)
    expected = (x - mean) / std
    assert torch.allclose(outputs[0], expected, atol=1e-6, rtol=1e-6)


def test_resize_included_only_when_image_size_differs_from_native() -> None:
    norm = NormalizationStats(mean=IMAGENET_MEAN, std=IMAGENET_STD, source="imagenet")
    aug_cfg = AugmentationConfig(enabled=True, hflip=True, vflip=True, rot90=True)

    cfg_64 = DataConfig(image_size=64, normalization="imagenet")
    train_64 = build_train_transform(cfg_64, aug_cfg, norm)
    eval_64 = build_eval_transform(cfg_64, norm)
    assert not any(isinstance(op, v2.Resize) for op in train_64.transforms)
    assert not any(isinstance(op, v2.Resize) for op in eval_64.transforms)

    cfg_224 = DataConfig(image_size=224, normalization="imagenet")
    train_224 = build_train_transform(cfg_224, aug_cfg, norm)
    eval_224 = build_eval_transform(cfg_224, norm)
    assert any(isinstance(op, v2.Resize) for op in train_224.transforms)
    assert any(isinstance(op, v2.Resize) for op in eval_224.transforms)

    pil_img = Image.fromarray(_asymmetric_rgb_uint8(64), mode="RGB")
    assert tuple(train_224(pil_img).shape) == (3, 224, 224)
    assert tuple(eval_224(pil_img).shape) == (3, 224, 224)


def test_resolve_normalization_and_build_transforms(tmp_path: Path) -> None:
    # ImageNet mode
    imgnet_cfg = DataConfig(normalization="imagenet")
    norm_imagenet = resolve_normalization(imgnet_cfg)
    assert norm_imagenet == NormalizationStats(IMAGENET_MEAN, IMAGENET_STD, "imagenet")
    assert norm_imagenet.to_dict() == {
        "source": "imagenet",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
    }

    # train_stats mode
    fake_sha = "a" * 64
    stats_file = _write_dummy_stats(tmp_path / "train_stats.json", manifest_sha256=fake_sha)
    ts_cfg = DataConfig(normalization="train_stats")
    norm_ts = resolve_normalization(ts_cfg, stats_file, expected_manifest_sha256=fake_sha)
    assert norm_ts.source == "train_stats"
    assert len(norm_ts.mean) == 3
    assert len(norm_ts.std) == 3
    assert norm_ts.to_dict() == {
        "source": "train_stats",
        "mean": list(norm_ts.mean),
        "std": list(norm_ts.std),
    }

    # Missing stats file raises StatsError
    with pytest.raises(StatsError, match="cannot read stats file"):
        resolve_normalization(ts_cfg, tmp_path / "missing.json")

    # Unsupported normalization mode raises ValueError
    with pytest.raises(ValueError, match="unsupported normalization mode"):
        resolve_normalization(SimpleNamespace(normalization="invalid"))  # type: ignore[arg-type]

    # build_transforms end-to-end
    cfg = Config().with_overrides("data.normalization=train_stats", "data.image_size=64")
    train_tf, eval_tf = build_transforms(cfg, stats_file, expected_manifest_sha256=fake_sha)
    pil_img = Image.fromarray(_asymmetric_rgb_uint8(64), mode="RGB")
    assert tuple(train_tf(pil_img).shape) == (3, 64, 64)
    assert tuple(eval_tf(pil_img).shape) == (3, 64, 64)


def test_random_rot90_picklable_and_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    rot = RandomRot90()
    unpickled = pickle.loads(pickle.dumps(rot))
    assert isinstance(unpickled, RandomRot90)

    arr = _asymmetric_rgb_uint8(6)
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    tv_img = tv_tensors.Image(tensor)

    for k in range(4):
        monkeypatch.setattr(
            torch,
            "randint",
            lambda _low, _high, _size, _k=k: torch.tensor([_k]),
        )
        out_tensor = unpickled(tensor)
        out_tv = unpickled(tv_img)
        expected = tensor if k == 0 else torch.rot90(tensor, k, dims=(-2, -1))
        assert type(out_tensor) is torch.Tensor
        assert isinstance(out_tv, tv_tensors.Image)
        assert torch.equal(out_tensor, expected)
        assert torch.equal(out_tv, expected)


def test_d4_exact_two_to_one_uniformity_over_16_combinations() -> None:
    """All 16 (hflip, vflip, rot90) combinations map exactly 2-to-1 onto the 8 D4 symmetries."""
    from collections import Counter

    arr = _asymmetric_rgb_uint8(6)
    base = torch.from_numpy(arr).permute(2, 0, 1)
    counts: Counter[bytes] = Counter()
    for do_h in (False, True):
        for do_v in (False, True):
            for k in range(4):
                x = base
                if do_h:
                    x = x.flip(-1)
                if do_v:
                    x = x.flip(-2)
                if k:
                    x = torch.rot90(x, k, dims=(-2, -1))
                counts[x.contiguous().numpy().tobytes()] += 1
    assert len(counts) == 8
    assert set(counts.values()) == {2}
