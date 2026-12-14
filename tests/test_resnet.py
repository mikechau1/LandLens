"""Tests for the ResNet-18 transfer-learning model (no network access needed)."""

import importlib.util
import pickle
import sys
import urllib.error
from pathlib import Path

import pytest
import torch
import torchvision.models
from torch import nn

import landlens.models.resnet as resnet_module
from landlens.config import load_config
from landlens.models import ModelError, build_model, build_resnet18, count_parameters
from landlens.models.resnet import IMAGENET_WEIGHTS
from landlens.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
RESNET18_PARAMS = 11_181_642  # 11,689,512 ImageNet params - 513,000 (1000-way fc) + 5,130


@pytest.fixture
def weight_calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Replace torchvision's resnet18 so no weights are downloaded; record `weights`."""
    calls: list[object] = []
    real = torchvision.models.resnet18

    def fake(*, weights: object = None) -> torchvision.models.ResNet:
        calls.append(weights)
        return real(weights=None)

    monkeypatch.setattr(resnet_module, "resnet18", fake)
    return calls


@pytest.mark.parametrize(("size", "layer4"), [(64, 2), (224, 7)])
def test_output_shape_and_layer4_map(size: int, layer4: int) -> None:
    model = build_resnet18(pretrained=False).eval()
    maps: list[torch.Size] = []
    model.layer4.register_forward_hook(lambda _m, _i, out: maps.append(out.shape))
    with torch.no_grad():
        out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 10)
    assert maps[0] == (2, 512, layer4, layer4)


def test_head_replaced_and_every_parameter_trainable() -> None:
    model = build_resnet18(num_classes=7, pretrained=False, dropout=0.2)

    assert isinstance(model.fc, nn.Sequential)
    assert model.fc.dropout.p == 0.2
    assert (model.fc.linear.in_features, model.fc.linear.out_features) == (512, 7)
    assert "fc.linear.weight" in model.state_dict()
    counts = count_parameters(build_resnet18(pretrained=False))
    assert counts.total == counts.trainable == RESNET18_PARAMS


def test_build_model_uses_imagenet_weights_from_config(
    configs_dir: Path, weight_calls: list[object]
) -> None:
    cfg = load_config(configs_dir / "resnet18.yaml")

    model = build_model(cfg)

    assert weight_calls == [IMAGENET_WEIGHTS]
    assert model.fc.linear.out_features == cfg.model.num_classes
    assert model.fc.dropout.p == cfg.model.dropout == 0.0


def test_scratch_control_uses_random_init(configs_dir: Path, weight_calls: list[object]) -> None:
    cfg = load_config(configs_dir / "resnet18.yaml", overrides=["model.pretrained=false"])
    build_model(cfg)
    assert weight_calls == [None]


def test_same_seed_gives_identical_initial_weights() -> None:
    set_seed(5)
    a = build_resnet18(pretrained=False).state_dict()
    set_seed(5)
    b = build_resnet18(pretrained=False).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_download_failure_becomes_model_error(
    configs_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(*, weights: object = None) -> None:
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(resnet_module, "resnet18", offline)
    with pytest.raises(ModelError, match="TORCH_HOME"):
        build_model(load_config(configs_dir / "resnet18.yaml"))


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("PytorchStreamReader failed reading zip archive"),
        pickle.UnpicklingError("invalid load key"),
    ],
)
def test_corrupt_cached_weights_become_model_error(
    configs_dir: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def corrupt(*, weights: object = None) -> None:
        raise error

    monkeypatch.setattr(resnet_module, "resnet18", corrupt)
    with pytest.raises(ModelError, match="resnet18-f37072fd.pth"):
        build_model(load_config(configs_dir / "resnet18.yaml"))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_classes": 1}, "num_classes"),
        ({"pretrained": 1}, "pretrained"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_rejects_bad_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_resnet18(**{"pretrained": False, **kwargs})


_CHECKPOINT = Path(torch.hub.get_dir()) / "checkpoints" / Path(IMAGENET_WEIGHTS.url).name


@pytest.mark.skipif(not _CHECKPOINT.is_file(), reason="ImageNet ResNet-18 weights not cached")
def test_pretrained_backbone_matches_imagenet_checkpoint() -> None:
    model = build_resnet18(pretrained=True)
    reference = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)

    backbone = {
        k: v
        for k, v in model.state_dict().items()
        if not k.startswith("fc.") and not k.endswith("num_batches_tracked")
    }
    assert set(backbone) == {k for k in reference if not k.startswith("fc.")}
    assert all(torch.equal(v, reference[k]) for k, v in backbone.items())


def test_print_model_reports_resnet18(
    configs_dir: Path, capsys: pytest.CaptureFixture[str], weight_calls: list[object]
) -> None:
    spec = importlib.util.spec_from_file_location(
        "print_model_script_resnet", REPO_ROOT / "scripts" / "print_model.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    assert mod.main(["--config", str(configs_dir / "resnet18.yaml"), "--summary-only"]) == 0
    out = capsys.readouterr().out
    assert f"# parameters: {RESNET18_PARAMS:,} total, {RESNET18_PARAMS:,} trainable" in out
    assert "# input: (N, 3, 128, 128) -> output: (N, 10)" in out
