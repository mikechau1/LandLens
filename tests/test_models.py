"""Tests for model definitions (src/models.py). CPU only; no training."""
import pytest
import torch

from src import models
from src.utils import get_device


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_cnn_output_shape_cpu():
    model = models.build_model("cnn").eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 64, 64))
    assert out.shape == (4, 10) and out.device.type == "cpu"


def test_resnet_output_shape_cpu():
    # pretrained=False keeps the test offline; architecture is identical.
    model = models.build_model("resnet18", pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 10) and out.device.type == "cpu"


@pytest.mark.parametrize("name,size", [("cnn", 64), ("resnet18", 224)])
def test_backward_pass_cpu(name, size):
    model = models.build_model(name, pretrained=False).train()
    loss = torch.nn.functional.cross_entropy(model(torch.randn(2, 3, size, size)),
                                             torch.tensor([0, 9]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_cnn_architecture():
    model = models.build_model("cnn")
    assert len(model.features) == 4
    layers = [type(m) for m in model.modules()]
    for layer in (torch.nn.BatchNorm2d, torch.nn.ReLU, torch.nn.MaxPool2d,
                  torch.nn.AdaptiveAvgPool2d, torch.nn.Dropout):
        assert layer in layers
    assert model.fc.out_features == 10


def test_resnet_fine_tuning_modes():
    full = models.build_model("resnet18", pretrained=False)
    total, trainable = models.count_parameters(full)
    assert trainable == total and full.fc.out_features == 10

    frozen = models.build_model("resnet18", pretrained=False, freeze_backbone=True)
    _, trainable = models.count_parameters(frozen)
    assert trainable == 512 * 10 + 10  # only the new FC head


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        models.build_model("vgg")


def test_get_device_returns_device():
    assert isinstance(get_device(), torch.device)
