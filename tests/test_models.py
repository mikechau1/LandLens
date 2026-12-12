"""Tests for the SmallCNN baseline, the build_model factory, and scripts/print_model.py."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from landlens.config import ModelConfig, load_config
from landlens.models import (
    MODEL_BUILDERS,
    ModelError,
    SmallCNN,
    build_model,
    count_parameters,
)
from landlens.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALLCNN_PARAMS = 1_175_786


def _smallcnn_cfg(**overrides: object) -> ModelConfig:
    return ModelConfig(name="smallcnn", pretrained=False, **overrides)  # type: ignore[arg-type]


@pytest.mark.parametrize("batch", [1, 4])
def test_smallcnn_output_shape_on_native_tiles(batch: int) -> None:
    model = SmallCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(batch, 3, 64, 64))
    assert out.shape == (batch, 10)
    assert out.dtype == torch.float32


def test_smallcnn_feature_map_is_8x8_at_64_and_accepts_224() -> None:
    model = SmallCNN().eval()
    with torch.no_grad():
        assert model.features(torch.zeros(2, 3, 64, 64)).shape == (2, 256, 8, 8)
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 10)
    assert list(dict(model.features.named_children())) == ["block1", "block2", "block3", "block4"]


def test_build_model_from_smallcnn_config(configs_dir: Path) -> None:
    cfg = load_config(configs_dir / "smallcnn.yaml")

    model = build_model(cfg)

    assert isinstance(model, SmallCNN)
    assert model.classifier.out_features == cfg.model.num_classes == 10
    assert model.dropout.p == cfg.model.dropout == 0.3
    assert isinstance(build_model(cfg.model), SmallCNN)

    custom = build_model(_smallcnn_cfg(num_classes=5, dropout=0.1))
    assert custom.classifier.out_features == 5
    assert custom.dropout.p == 0.1


def test_parameter_count_is_pinned_and_all_trainable() -> None:
    model = build_model(_smallcnn_cfg())
    counts = count_parameters(model)

    assert counts.total == counts.trainable == SMALLCNN_PARAMS
    assert counts.total == sum(p.numel() for p in model.parameters())
    for p in model.classifier.parameters():
        p.requires_grad_(False)
    assert count_parameters(model).trainable == SMALLCNN_PARAMS - (256 * 10 + 10)


def test_same_seed_gives_identical_initial_weights() -> None:
    set_seed(3)
    a = build_model(_smallcnn_cfg()).state_dict()
    set_seed(3)
    b = build_model(_smallcnn_cfg()).state_dict()
    set_seed(4)
    c = build_model(_smallcnn_cfg()).state_dict()

    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["features.block1.0.weight"], c["features.block1.0.weight"])


def test_dropout_active_only_in_train_mode() -> None:
    torch.manual_seed(0)
    model = SmallCNN(dropout=0.5)
    nn.init.normal_(model.classifier.weight)  # make dropout's effect on logits visible
    x = torch.randn(4, 3, 64, 64)

    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x), model(x))
    model.train()
    with torch.no_grad():
        assert not torch.equal(model(x), model(x))


def test_all_parameters_receive_gradients() -> None:
    model = SmallCNN(dropout=0.3).train()
    loss = nn.functional.cross_entropy(model(torch.randn(4, 3, 64, 64)), torch.tensor([0, 1, 2, 3]))
    loss.backward()

    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert missing == []


def test_can_overfit_a_tiny_batch() -> None:
    torch.manual_seed(0)
    model = SmallCNN().train()
    x = torch.randn(8, 3, 32, 32)
    y = torch.arange(8) % 10
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    first = None
    for _ in range(40):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < 0.05 < first


def test_build_model_rejects_unregistered_and_bad_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(MODEL_BUILDERS, "smallcnn")
    with pytest.raises(ModelError, match="'smallcnn' is not implemented yet"):
        build_model(_smallcnn_cfg())
    with pytest.raises(ModelError, match="Config or ModelConfig"):
        build_model("smallcnn")  # type: ignore[arg-type]


def test_block_layout_and_initialization() -> None:
    model = SmallCNN()
    conv_bn_relu = [nn.Conv2d, nn.BatchNorm2d, nn.ReLU] * 2
    for name, block in model.features.named_children():
        expected = conv_bn_relu + ([] if name == "block4" else [nn.MaxPool2d])
        assert [type(m) for m in block] == expected, name
    assert not any(getattr(m, "inplace", False) for m in model.modules())

    conv = model.features.block3[0]
    fan_out = conv.out_channels * 9
    assert conv.weight.std().item() == pytest.approx((2 / fan_out) ** 0.5, rel=0.1)
    assert torch.equal(model.features.block1[1].weight, torch.ones(32))
    assert torch.equal(model.features.block1[1].bias, torch.zeros(32))
    assert model.classifier.weight.std().item() == pytest.approx(0.01, rel=0.2)
    assert torch.equal(model.classifier.bias, torch.zeros(10))


def test_eval_predictions_do_not_depend_on_batch_composition() -> None:
    model = SmallCNN()
    model.train()
    with torch.no_grad():  # populate BatchNorm running statistics
        for _ in range(3):
            model(torch.randn(16, 3, 64, 64))
    model.eval()
    x = torch.randn(6, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(x[:1]), model(x)[:1])


def test_gradcam_style_hooks_work_on_inner_layers() -> None:
    model = SmallCNN().eval()
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []
    bn = model.features.block4[4]
    bn.register_forward_hook(lambda _m, _i, out: acts.append(out.detach().clone()))
    bn.register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0]))

    out = model(torch.randn(2, 3, 64, 64))
    out[:, 3].sum().backward()

    assert acts[0].shape == grads[0].shape == (2, 256, 8, 8)
    assert (acts[0] < 0).any()  # pre-ReLU values were not overwritten in place


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_classes": 1}, "num_classes"),
        ({"num_classes": True}, "num_classes"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
    ],
)
def test_smallcnn_rejects_bad_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SmallCNN(**kwargs)


def _load_print_model():
    spec = importlib.util.spec_from_file_location(
        "print_model_script", REPO_ROOT / "scripts" / "print_model.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_print_model_reports_parameter_count_and_shape(
    configs_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_print_model()

    assert mod.main(["--config", str(configs_dir / "smallcnn.yaml")]) == 0
    out = capsys.readouterr().out
    assert "SmallCNN(" in out
    assert f"# parameters: {SMALLCNN_PARAMS:,} total, {SMALLCNN_PARAMS:,} trainable" in out
    assert "# input: (N, 3, 64, 64) -> output: (N, 10)" in out

    assert (
        mod.main(
            [
                "--config",
                str(configs_dir / "smallcnn.yaml"),
                "-o",
                "data.image_size=224",
                "--summary-only",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "SmallCNN(" not in out
    assert "# input: (N, 3, 224, 224) -> output: (N, 10)" in out


def test_print_model_exits_2_on_config_or_model_error(
    configs_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_print_model()

    with monkeypatch.context() as m:
        m.delitem(MODEL_BUILDERS, "smallcnn")
        assert mod.main(["--config", str(configs_dir / "smallcnn.yaml")]) == 2
    assert "ModelError" in capsys.readouterr().err
    assert mod.main(["--config", str(configs_dir / "smallcnn.yaml"), "-o", "nope=1"]) == 2
    assert "ConfigError" in capsys.readouterr().err
