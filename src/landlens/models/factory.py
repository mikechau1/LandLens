"""Model registry and ``build_model`` factory keyed by ``model.name`` in the config."""

from collections.abc import Callable
from typing import NamedTuple

from torch import nn

from landlens.config import Config, ModelConfig
from landlens.models.smallcnn import SmallCNN

ModelBuilder = Callable[[ModelConfig], nn.Module]


class ModelError(ValueError):
    """Raised when a model cannot be built from the given configuration."""


def _build_smallcnn(cfg: ModelConfig) -> nn.Module:
    return SmallCNN(num_classes=cfg.num_classes, dropout=cfg.dropout)


# `resnet18` is a valid config name but is registered by M3-02.
MODEL_BUILDERS: dict[str, ModelBuilder] = {
    "smallcnn": _build_smallcnn,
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
