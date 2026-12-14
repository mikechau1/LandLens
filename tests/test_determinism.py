from pathlib import Path

import pytest
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from landlens.config import Config, load_config
from landlens.data.synthetic import SyntheticImageDataset
from landlens.seed import seeded_loader_kwargs, set_seed


def _tiny_model(num_classes: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, num_classes),
    )


def _run(
    cfg: Config,
    num_workers: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, float]:
    """Mimics the start of a training run: seed -> model -> loader -> first batch -> 1 step."""
    set_seed(cfg.seed, cfg.deterministic)
    model = _tiny_model(cfg.model.num_classes)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    dataset = SyntheticImageDataset(
        length=64,
        num_classes=cfg.model.num_classes,
        image_size=cfg.data.image_size,
        augment=cfg.augmentation.enabled,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers > 0 else None,
        **seeded_loader_kwargs(cfg.seed),
    )
    images, labels = next(iter(loader))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = nn.functional.cross_entropy(model(images), labels)
    loss.backward()
    optimizer.step()
    return init_state, images, labels, loss.item()


@pytest.fixture
def cfg(configs_dir: Path) -> Config:
    return load_config(configs_dir / "smoke.yaml", overrides=["seed=123", "train.batch_size=8"])


@pytest.mark.parametrize("num_workers", [0, 2])
def test_same_config_and_seed_identical_first_batch_and_weights(
    cfg: Config,
    num_workers: int,
) -> None:
    a, b = _run(cfg, num_workers), _run(cfg, num_workers)
    assert a[0].keys() == b[0].keys()
    for key in a[0]:
        assert torch.equal(a[0][key], b[0][key]), key
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])
    # Exact scalar equality holds on CPU; CUDA runs may require a tight tolerance.
    assert a[3] == b[3]


def test_different_seed_changes_batch_and_weights(cfg: Config) -> None:
    a = _run(cfg, 0)
    c = _run(cfg.with_overrides("seed=124"), 0)
    assert not torch.equal(a[1], c[1])
    assert any(not torch.equal(a[0][k], c[0][k]) for k in a[0])


def test_resnet18_initial_weights_reproducible(configs_dir: Path) -> None:
    cfg = load_config(configs_dir / "resnet18.yaml", overrides=["seed=7"])

    def build() -> dict[str, torch.Tensor]:
        set_seed(cfg.seed, cfg.deterministic)
        m = torchvision.models.resnet18(weights=None, num_classes=cfg.model.num_classes)
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    w1, w2 = build(), build()
    assert all(torch.equal(w1[k], w2[k]) for k in w1)
