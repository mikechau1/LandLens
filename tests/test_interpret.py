"""Tests for landlens.interpret (synthetic inputs, CPU)."""

import numpy as np
import pandas as pd
import pytest
import torch

from landlens import interpret as it
from landlens.data.eurosat import CLASS_NAMES
from landlens.models.resnet import build_resnet18


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_resnet18(pretrained=False).eval()


def _npz(labels: list[int], preds: list[int], scale: float = 5.0) -> dict[str, np.ndarray]:
    logits = np.zeros((len(labels), 10), dtype=np.float32)
    logits[np.arange(len(labels)), preds] = scale
    return {
        "sample_ids": np.array([f"{CLASS_NAMES[y]}/{i}.jpg" for i, y in enumerate(labels)]),
        "labels": np.array(labels),
        "logits": logits,
        "class_names": np.array(CLASS_NAMES),
    }


def test_grad_cam_matches_closed_form_and_leaves_model_untouched(model: torch.nn.Module) -> None:
    x = torch.randn(3, 3, 128, 128)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    logits, maps = it.grad_cam(model, x, [1, 4, 7], ("layer4", "layer3"))
    assert maps["layer4"].shape == (3, 4, 4)
    assert maps["layer3"].shape == (3, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(logits, model(x))
        features = torch.nn.Sequential(*list(model.children())[:-2])(x)
        # Average pooling + linear head: Grad-CAM at layer4 is the class weights times features.
        weights = model.fc.linear.weight[[1, 4, 7]] / 16
        expected = torch.einsum("nc,nchw->nhw", weights, features).relu()
    torch.testing.assert_close(maps["layer4"], expected, atol=1e-5, rtol=1e-4)
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert not model.layer4._forward_hooks


def test_grad_cam_rejects_train_mode() -> None:
    with pytest.raises(it.InterpretError, match="eval"):
        it.grad_cam(build_resnet18(pretrained=False), torch.zeros(1, 3, 64, 64), [0])


def test_scale_cam_handles_peak_and_flat_maps() -> None:
    cam = torch.zeros(4, 4)
    assert it.scale_cam(cam, 64).max() == 0
    cam[0, 3] = 2.0
    up = it.scale_cam(cam, 64)
    assert up.shape == (64, 64)
    assert up.max() == pytest.approx(1.0)
    assert np.unravel_index(up.argmax(), up.shape) == (0, 56)


def test_center_bias_counts_central_peaks() -> None:
    maps = torch.zeros(2, 4, 4)
    maps[0, 1, 2] = 1.0
    maps[1, 0, 0] = 1.0
    assert it.center_bias(maps)["peak_in_central_quarter"] == 0.5


def test_prediction_table_applies_temperature_and_threshold() -> None:
    table = it.prediction_table(_npz([0, 1], [0, 2]), temperature=2.0, tau=0.9)
    assert table.correct.tolist() == [True, False]
    assert table.confidence.iloc[0] == pytest.approx(np.exp(2.5) / (np.exp(2.5) + 9))
    assert (table.confidence < table.confidence_raw).all()
    assert table.flagged_unsure.all()
    assert table.true_class_rank.tolist() == [1, 2]


def test_error_tables_count_each_error_once() -> None:
    # AnnualCrop->PermanentCrop, PermanentCrop->AnnualCrop (documented), Forest->SeaLake (not).
    test = it.prediction_table(_npz([0, 6, 1, 2, 3], [6, 0, 9, 2, 3]), 1.0, 0.5)
    val = it.prediction_table(_npz([0, 0], [6, 0]), 1.0, 0.5)
    distance = np.abs(np.subtract.outer(np.arange(10.0), np.arange(10.0)))
    pairs = it.pair_table(test, val, CLASS_NAMES, distance)
    assert len(pairs) == 45
    assert pairs.test_errors.sum() == 3
    top = pairs.iloc[0]
    assert (top.pair, top.a_predicted_as_b, top.b_predicted_as_a, top.val_errors) == (
        "AnnualCrop / PermanentCrop",
        1,
        1,
        1,
    )
    classes = it.class_table(test, val, CLASS_NAMES).set_index("class")
    assert classes.missed.sum() == classes.false_alarms.sum() == 3
    assert classes.loc["Forest", "missed_as"] == "SeaLake (1)"

    documented = it.similarity_summary(test[~test.correct], pairs)[0]
    assert documented["errors"] == 2
    # One documented partner each for AnnualCrop, PermanentCrop and Forest, out of 9 classes.
    assert documented["expected_share"] == pytest.approx((1 + 1 + 1) / 9 / 3)


def test_selection_is_deterministic_and_covers_both_directions() -> None:
    labels = [c for c in range(10) for _ in range(3)]
    test = it.prediction_table(_npz(labels, labels), 1.0, 0.5)
    test["confidence"] = np.tile([0.9, 0.5, 0.7], 10)
    picks = it.select_correct(test, CLASS_NAMES)
    assert picks.confidence.tolist() == [0.7, 0.5] * 10

    errors = pd.DataFrame(
        {
            "true": ["A", "A", "B"],
            "pair": ["A / B"] * 3,
            "confidence": [0.9, 0.8, 0.6],
        }
    )
    pairs = pd.DataFrame({"pair": ["A / B", "A / C"], "test_errors": [3, 0]})
    assert it.select_error_examples(errors, pairs).true.tolist() == ["A", "B"]
