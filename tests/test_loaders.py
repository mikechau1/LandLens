"""Unit and integration tests for build_datasets and build_dataloaders."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from landlens.config import AugmentationConfig, Config, DataConfig, TrainConfig
from landlens.data.dataset import DataError, EuroSATDataset
from landlens.data.eurosat import CLASS_NAMES
from landlens.data.loaders import DataLoaders, build_dataloaders, build_datasets
from landlens.data.splits import (
    build_split_spec,
    default_image_dir,
    save_split_spec,
    scan_manifest,
)
from landlens.data.stats import compute_train_stats, save_stats
from landlens.seed import set_seed


def _build_synthetic_eurosat(
    tmp_path: Path,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    per_class: int = 20,
    split_seed: int = 42,
) -> tuple[Path, Path, Path]:
    """Create a real on-disk synthetic EuroSAT tree + SplitSpec + train ChannelStats."""
    data_root = tmp_path / "data"
    img_dir = default_image_dir(data_root)

    for cls_idx, cls_name in enumerate(class_names):
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        base_r = (25 * cls_idx + 20) % 230
        base_g = (40 * cls_idx + 50) % 230
        base_b = (55 * cls_idx + 80) % 230
        for i in range(per_class):
            arr = np.empty((64, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = (base_r + i) % 256
            arr[:, :, 1] = (base_g + 2 * i) % 256
            arr[:, :, 2] = (base_b + 3 * i) % 256
            # Asymmetric bright block in top-left corner so flips/rotations are distinguishable
            arr[:16, :12, :] = 250
            Image.fromarray(arr, mode="RGB").save(
                cls_dir / f"{cls_name}_{i:04d}.jpg",
                format="JPEG",
                quality=95,
            )

    manifest = scan_manifest(img_dir)
    spec = build_split_spec(manifest, seed=split_seed)
    split_path = tmp_path / "splits" / "synthetic_split.json"
    save_split_spec(spec, split_path)

    stats = compute_train_stats(
        spec,
        manifest,
        img_dir,
        split_file=split_path.as_posix(),
    )
    stats_path = tmp_path / "splits" / "synthetic_stats.json"
    save_stats(stats, stats_path)
    return data_root, split_path, stats_path


@pytest.fixture
def synthetic_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    return _build_synthetic_eurosat(tmp_path)


def _make_cfg(
    data_root: Path,
    *,
    seed: int = 0,
    train_fraction: float = 1.0,
    normalization: str = "train_stats",
    image_size: int = 64,
    num_workers: int = 0,
    batch_size: int = 16,
    device: str = "cpu",
    aug_enabled: bool = True,
    hflip: bool = True,
    vflip: bool = True,
    rot90: bool = True,
) -> Config:
    return Config(
        seed=seed,
        data=DataConfig(
            root=str(data_root),
            image_size=image_size,
            train_fraction=train_fraction,
            normalization=normalization,  # type: ignore[arg-type]
            num_workers=num_workers,
        ),
        augmentation=AugmentationConfig(
            enabled=aug_enabled,
            hflip=hflip,
            vflip=vflip,
            rot90=rot90,
        ),
        train=TrainConfig(batch_size=batch_size, device=device),
    )


def test_fractions_nested_stratified_and_val_test_unchanged(
    synthetic_env: tuple[Path, Path, Path],
) -> None:
    data_root, split_path, stats_path = synthetic_env

    # 10 classes * 20 images = 200 total -> per class: 14 train, 3 val, 3 test
    # 10% of 14 = round_half_up(1.4) = 1 -> 10 train
    # 50% of 14 = 7 -> 70 train
    # 100% of 14 = 14 -> 140 train
    by_frac: dict[float, DataLoaders] = {}
    for frac in (0.1, 0.5, 1.0):
        cfg = _make_cfg(data_root, train_fraction=frac)
        by_frac[frac] = build_dataloaders(
            cfg,
            include_test=True,
            split_path=split_path,
            stats_path=stats_path,
        )

    assert by_frac[0.1].sizes() == {"train": 10, "val": 30, "test": 30}
    assert by_frac[0.5].sizes() == {"train": 70, "val": 30, "test": 30}
    assert by_frac[1.0].sizes() == {"train": 140, "val": 30, "test": 30}

    ids_10 = set(by_frac[0.1].train.dataset.sample_ids)  # type: ignore[attr-defined]
    ids_50 = set(by_frac[0.5].train.dataset.sample_ids)  # type: ignore[attr-defined]
    ids_100 = set(by_frac[1.0].train.dataset.sample_ids)  # type: ignore[attr-defined]
    assert ids_10 < ids_50 < ids_100

    # Stratified counts per class
    for frac, expected_per_cls in ((0.1, 1), (0.5, 7), (1.0, 14)):
        targets = by_frac[frac].train.dataset.targets  # type: ignore[attr-defined]
        counts = [targets.count(c) for c in range(10)]
        assert counts == [expected_per_cls] * 10

    # Val and test remain bit-for-bit identical across train_fraction values
    ref_val = by_frac[1.0].val.dataset.sample_ids  # type: ignore[attr-defined]
    ref_test = by_frac[1.0].test.dataset.sample_ids  # type: ignore[union-attr]
    for frac in (0.1, 0.5):
        assert by_frac[frac].val.dataset.sample_ids == ref_val  # type: ignore[attr-defined]
        assert by_frac[frac].test.dataset.sample_ids == ref_test  # type: ignore[union-attr]


def test_include_test_flag_controls_test_loader(
    synthetic_env: tuple[Path, Path, Path],
) -> None:
    data_root, split_path, stats_path = synthetic_env
    cfg = _make_cfg(data_root)

    no_test = build_dataloaders(
        cfg, include_test=False, split_path=split_path, stats_path=stats_path
    )
    assert no_test.test is None
    assert no_test.sizes() == {"train": 140, "val": 30}

    with_test = build_dataloaders(
        cfg, include_test=True, split_path=split_path, stats_path=stats_path
    )
    assert with_test.test is not None
    assert with_test.sizes() == {"train": 140, "val": 30, "test": 30}


def _first_two_batches(
    loader: torch.utils.data.DataLoader,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    it = iter(loader)
    return [next(it), next(it)]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_determinism_same_seed_and_spawn_workers(
    synthetic_env: tuple[Path, Path, Path],
    num_workers: int,
) -> None:
    data_root, split_path, stats_path = synthetic_env
    cfg = _make_cfg(data_root, seed=7, num_workers=num_workers, batch_size=8)

    set_seed(cfg.seed)
    loaders_a = build_dataloaders(cfg, split_path=split_path, stats_path=stats_path)
    batches_a = _first_two_batches(loaders_a.train)

    set_seed(cfg.seed)
    loaders_b = build_dataloaders(cfg, split_path=split_path, stats_path=stats_path)
    batches_b = _first_two_batches(loaders_b.train)

    for (imgs_a, lbls_a), (imgs_b, lbls_b) in zip(batches_a, batches_b, strict=True):
        assert torch.equal(imgs_a, imgs_b)
        assert torch.equal(lbls_a, lbls_b)


def test_different_seed_changes_train_order_and_val_preserves_rng(
    synthetic_env: tuple[Path, Path, Path],
) -> None:
    data_root, split_path, stats_path = synthetic_env
    cfg_a = _make_cfg(data_root, seed=10, num_workers=0, batch_size=10)
    cfg_b = _make_cfg(data_root, seed=11, num_workers=0, batch_size=10)

    set_seed(cfg_a.seed)
    la = build_dataloaders(cfg_a, split_path=split_path, stats_path=stats_path)
    ba = _first_two_batches(la.train)

    set_seed(cfg_b.seed)
    lb = build_dataloaders(cfg_b, split_path=split_path, stats_path=stats_path)
    bb = _first_two_batches(lb.train)

    assert not (torch.equal(ba[0][1], bb[0][1]) and torch.equal(ba[1][1], bb[1][1]))

    # Val order equals manifest order (strictly increasing by class label)
    val_ds = la.val.dataset
    assert isinstance(val_ds, EuroSATDataset)
    val_labels = torch.cat([y for _, y in la.val]).tolist()
    assert val_labels == list(val_ds.targets)

    # Iterating val must NOT mutate torch's global RNG state (with both 0 and 2 workers!)
    for workers in (0, 2):
        cfg_w = _make_cfg(data_root, seed=10, num_workers=workers, batch_size=10)
        lw = build_dataloaders(cfg_w, split_path=split_path, stats_path=stats_path)
        set_seed(999)
        rng_before = torch.get_rng_state().clone()
        for _ in lw.val:
            pass
        rng_after = torch.get_rng_state()
        assert torch.equal(rng_before, rng_after)


def test_augmentation_flags_normalization_and_resizing(
    synthetic_env: tuple[Path, Path, Path],
) -> None:
    data_root, split_path, stats_path = synthetic_env

    # Augmentation OFF vs ON on the same underlying sample
    cfg_off = _make_cfg(data_root, aug_enabled=False)
    ds_off, norm_ts, _ = build_datasets(cfg_off, split_path=split_path, stats_path=stats_path)
    assert norm_ts.source == "train_stats"
    t0_a, _ = ds_off["train"][0]
    t0_b, _ = ds_off["train"][0]
    assert torch.equal(t0_a, t0_b)

    # Augmentation ON with only rot90 / hflip / vflip sub-flags produces distinct orientations
    cfg_on = _make_cfg(data_root, aug_enabled=True, hflip=True, vflip=False, rot90=True)
    ds_on, _, _ = build_datasets(cfg_on, split_path=split_path, stats_path=stats_path)
    set_seed(0)
    draws = [ds_on["train"][0][0] for _ in range(12)]
    assert any(not torch.equal(draws[0], d) for d in draws[1:])

    # ImageNet vs train_stats normalization + resizing to 96
    cfg_im = _make_cfg(
        data_root,
        normalization="imagenet",
        image_size=96,
        aug_enabled=False,
        batch_size=8,
    )
    loaders_im = build_dataloaders(cfg_im, split_path=split_path, stats_path=stats_path)
    assert loaders_im.normalization.source == "imagenet"
    imgs_im, _ = next(iter(loaders_im.val))
    assert imgs_im.shape == (8, 3, 96, 96)

    cfg_ts96 = _make_cfg(
        data_root,
        normalization="train_stats",
        image_size=96,
        aug_enabled=False,
        batch_size=8,
    )
    loaders_ts = build_dataloaders(cfg_ts96, split_path=split_path, stats_path=stats_path)
    assert loaders_ts.normalization.source == "train_stats"
    imgs_ts, _ = next(iter(loaders_ts.val))
    assert imgs_ts.shape == (8, 3, 96, 96)
    assert not torch.allclose(imgs_im, imgs_ts)


def test_loader_kwargs_pin_memory_workers_drop_last_and_provenance(
    synthetic_env: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, split_path, stats_path = synthetic_env

    # CPU, num_workers=0, len(train)=140 -> batch_size=139 => 140 % 139 == 1 => drop_last=True
    cfg_drop = _make_cfg(data_root, batch_size=139, num_workers=0, device="cpu")
    loaders_drop = build_dataloaders(
        cfg_drop,
        include_test=True,
        eval_batch_size=15,
        split_path=split_path,
        stats_path=stats_path,
    )
    assert loaders_drop.train.drop_last is True
    assert loaders_drop.val.drop_last is False
    assert loaders_drop.test is not None
    assert loaders_drop.test.drop_last is False
    assert loaders_drop.val.batch_size == 15
    assert loaders_drop.test.batch_size == 15
    assert loaders_drop.train.pin_memory is False
    assert loaders_drop.train.persistent_workers is False
    assert loaders_drop.train.multiprocessing_context is None

    # Normal batch_size=16 -> 140 % 16 == 12 != 1 -> drop_last=False
    # num_workers=2 -> spawn + persistent_workers=True (train/val), False (test)
    # Explicit device="cuda" -> pin_memory=True only when CUDA is available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cfg_w = _make_cfg(data_root, batch_size=16, num_workers=2, device="cpu")
    loaders_w = build_dataloaders(
        cfg_w,
        include_test=True,
        device="cuda",
        split_path=split_path,
        stats_path=stats_path,
    )
    assert loaders_w.train.drop_last is False
    assert loaders_w.train.pin_memory is True
    assert loaders_w.val.pin_memory is True
    assert loaders_w.test is not None
    assert loaders_w.test.pin_memory is True
    assert loaders_w.train.persistent_workers is True
    assert loaders_w.val.persistent_workers is True
    assert loaders_w.test.persistent_workers is False
    assert loaders_w.train.multiprocessing_context is not None
    assert loaders_w.train.multiprocessing_context._name == "spawn"  # type: ignore[union-attr]

    # device=torch.device("cuda", 0) and cfg.train.device="auto"
    loaders_td = build_dataloaders(
        cfg_drop,
        device=torch.device("cuda", 0),
        split_path=split_path,
        stats_path=stats_path,
    )
    assert loaders_td.train.pin_memory is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg_auto = _make_cfg(data_root, device="auto")
    loaders_auto = build_dataloaders(cfg_auto, split_path=split_path, stats_path=stats_path)
    assert loaders_auto.train.pin_memory is False
    loaders_cuda_on_cpu = build_dataloaders(
        cfg_drop, device="cuda", split_path=split_path, stats_path=stats_path
    )
    assert loaders_cuda_on_cpu.train.pin_memory is False

    # Provenance dict is JSON-serializable, portable (no local absolute path), and complete
    prov = loaders_w.provenance()
    encoded = json.dumps(prov)
    decoded = json.loads(encoded)
    assert decoded["sizes"] == {"train": 140, "val": 30, "test": 30}
    assert decoded["class_names"] == list(CLASS_NAMES)
    assert decoded["normalization"]["source"] == "train_stats"
    assert decoded["manifest_sha256"] == loaders_w.manifest_sha256
    assert decoded["train_indices_sha256"] == loaders_w.train_indices_sha256
    assert decoded["split_seed"] == cfg_w.data.split_seed
    assert decoded["train_fraction"] == cfg_w.data.train_fraction
    assert decoded["image_size"] == cfg_w.data.image_size
    assert not Path(decoded["split_path"]).is_absolute()
    assert decoded["split_path"].endswith(split_path.name)


def test_error_paths_raise_data_error(
    synthetic_env: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    data_root, split_path, stats_path = synthetic_env

    # 1. Missing image dir
    cfg_missing_root = _make_cfg(tmp_path / "no_such_data")
    with pytest.raises(DataError, match=r"download_data\.py"):
        build_datasets(cfg_missing_root, split_path=split_path, stats_path=stats_path)

    # 2. Missing split file
    cfg_ok = _make_cfg(data_root)
    with pytest.raises(DataError, match="Cannot read split file"):
        build_datasets(cfg_ok, split_path=tmp_path / "missing_split.json", stats_path=stats_path)

    # 2b. Different split seed over the SAME manifest must reject seed-42 stats (zero leakage!)
    manifest = scan_manifest(default_image_dir(data_root))
    spec_alt = build_split_spec(manifest, seed=43)
    alt_split_path = save_split_spec(spec_alt, tmp_path / "split_seed43.json")
    cfg_alt = _make_cfg(data_root).with_overrides("data.split_seed=43")
    with pytest.raises(DataError, match="train_indices_sha256 mismatch"):
        build_datasets(cfg_alt, split_path=alt_split_path, stats_path=stats_path)

    # 3. Missing stats file
    with pytest.raises(DataError, match="cannot read stats file"):
        build_datasets(cfg_ok, split_path=split_path, stats_path=tmp_path / "missing_stats.json")

    # 4. Stats manifest_sha256 mismatch
    bad_stats_path = tmp_path / "bad_stats.json"
    raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    raw_stats["manifest_sha256"] = "0" * 64
    bad_stats_path.write_text(json.dumps(raw_stats), encoding="utf-8")
    with pytest.raises(DataError, match="manifest_sha256 mismatch"):
        build_datasets(cfg_ok, split_path=split_path, stats_path=bad_stats_path)

    # 5. Config split_seed mismatch
    cfg_wrong_seed = replace(cfg_ok, data=replace(cfg_ok.data, split_seed=99))
    with pytest.raises(DataError, match="Split seed"):
        build_datasets(cfg_wrong_seed, split_path=split_path, stats_path=stats_path)

    # 6. num_classes mismatch (dataset with 5 classes vs config num_classes=10)
    small_root, small_split, small_stats = _build_synthetic_eurosat(
        tmp_path / "five_classes",
        class_names=CLASS_NAMES[:5],
        per_class=20,
    )
    cfg_five = _make_cfg(small_root)
    with pytest.raises(DataError, match="model.num_classes=10"):
        build_datasets(cfg_five, split_path=small_split, stats_path=small_stats)

    # 7. Invalid eval_batch_size
    with pytest.raises(DataError, match="eval_batch_size"):
        build_dataloaders(cfg_ok, eval_batch_size=0, split_path=split_path, stats_path=stats_path)
    with pytest.raises(DataError, match="eval_batch_size"):
        build_dataloaders(
            cfg_ok, eval_batch_size=True, split_path=split_path, stats_path=stats_path
        )


@pytest.mark.data
@pytest.mark.skipif(
    not default_image_dir(Config().data.root).is_dir(),
    reason="Real EuroSAT dataset not present under data/eurosat/2750",
)
def test_real_eurosat_sizes_subsets_and_batch() -> None:
    cfg_full = Config(
        data=DataConfig(train_fraction=1.0, num_workers=0),
        train=TrainConfig(batch_size=32, device="cpu"),
    )
    loaders_full = build_dataloaders(cfg_full, include_test=True)
    assert loaders_full.sizes() == {"train": 18_900, "val": 4_050, "test": 4_050}

    images, labels = next(iter(loaders_full.train))
    assert images.shape == (32, 3, 64, 64)
    assert images.dtype == torch.float32
    assert labels.shape == (32,)

    cfg_10 = replace(cfg_full, data=replace(cfg_full.data, train_fraction=0.1))
    assert build_dataloaders(cfg_10).sizes() == {"train": 1_890, "val": 4_050}

    cfg_50 = replace(cfg_full, data=replace(cfg_full.data, train_fraction=0.5))
    assert build_dataloaders(cfg_50).sizes() == {"train": 9_450, "val": 4_050}
