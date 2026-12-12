"""Model registry and ``build_model`` factory keyed by ``model.name`` in the config."""

import pickle
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import NamedTuple

import torch
from torch import nn

from landlens.config import Config, ModelConfig
from landlens.models.resnet import IMAGENET_WEIGHTS, build_resnet18
from landlens.models.smallcnn import SmallCNN

ModelBuilder = Callable[[ModelConfig], nn.Module]

_WEIGHTS_FILE = PurePosixPath(IMAGENET_WEIGHTS.url).name


class ModelError(ValueError):
    """Raised when a model cannot be built from the given configuration."""


def _build_smallcnn(cfg: ModelConfig) -> nn.Module:
    return SmallCNN(num_classes=cfg.num_classes, dropout=cfg.dropout)


def _build_resnet18(cfg: ModelConfig) -> nn.Module:
    try:
        return build_resnet18(
            num_classes=cfg.num_classes, pretrained=cfg.pretrained, dropout=cfg.dropout
        )
    except OSError as exc:  # includes urllib.error.URLError when offline
        raise ModelError(
            f"could not download the ImageNet ResNet-18 weights ({exc}). Check the network "
            "connection or proxy (SSL_CERT_FILE), or pre-populate the torch hub cache "
            f"(TORCH_HOME) with {_WEIGHTS_FILE}."
        ) from exc
    except (RuntimeError, pickle.UnpicklingError) as exc:  # truncated/corrupt/hash mismatch
        raise ModelError(
            f"the cached ImageNet ResNet-18 weights could not be loaded ({exc}). Delete "
            f"{_WEIGHTS_FILE} from the torch hub cache ({torch.hub.get_dir()}/checkpoints) "
            "and retry."
        ) from exc


MODEL_BUILDERS: dict[str, ModelBuilder] = {
    "smallcnn": _build_smallcnn,
    "resnet18": _build_resnet18,
}


def build_model(cfg: Config | ModelConfig) -> nn.Module:
    """Build the model named by ``cfg.model.name`` (or ``cfg.name`` for a ``ModelConfig``).

    Weights are initialized from PyTorch's global RNG, so call ``landlens.seed.set_seed``
    first for reproducible initialization.
    """
    if isinstance(cfg, Config):
        cfg = cfg.model
    if not isinstance(cfg, ModelConfig):
        raise ModelError(f"expected a Config or ModelConfig, got {type(cfg).__name__}")
    builder = MODEL_BUILDERS.get(cfg.name)
    if builder is None:
        raise ModelError(
            f"model {cfg.name!r} is not implemented yet; available models: {sorted(MODEL_BUILDERS)}"
        )
    return builder(cfg)


class ParameterCount(NamedTuple):
    """Total and trainable parameter counts of a model."""

    total: int
    trainable: int


def count_parameters(model: nn.Module) -> ParameterCount:
    """Count parameters (shared parameters are counted once)."""
    params = list(model.parameters())
    return ParameterCount(
        total=sum(p.numel() for p in params),
        trainable=sum(p.numel() for p in params if p.requires_grad),
    )
