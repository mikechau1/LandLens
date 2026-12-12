"""Unit tests for landlens.metrics, cross-checked against scikit-learn."""

import dataclasses
import json

import numpy as np
import pytest
import sklearn.metrics as skm
import torch

from landlens.metrics import (
    DEFAULT_ECE_BINS,
    METRICS_SCHEMA_VERSION,
    ClassificationMetrics,
    MetricsError,
    accuracy,
    compute_metrics,
    confusion_matrix,
    expected_calibration_error,
    macro_f1,
    reliability_bins,
    scores_from_confusion,
)

NAMES3 = ("a", "b", "c")
NAMES10 = tuple(f"class{i}" for i in range(10))


def _random_case(seed: int, n: int, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, num_classes)) * rng.uniform(0.5, 4.0)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    y_true = rng.integers(0, num_classes, size=n)
    # Make predictions informative so per-class scores are non-trivial.
    hit = rng.random(n) < 0.7
    probs[hit] = 0.3 * probs[hit] + 0.7 * np.eye(num_classes)[y_true[hit]]
    return y_true, probs


def _reference_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int) -> float:
    """Straightforward loop implementation of top-label ECE with (lo, hi] bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    total = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return total


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("num_classes", [2, 3, 10])
def test_matches_sklearn_on_random_predictions(seed: int, num_classes: int) -> None:
    y_true, probs = _random_case(seed, n=257, num_classes=num_classes)
    y_pred = probs.argmax(axis=1)
    labels = list(range(num_classes))
    names = tuple(f"c{i}" for i in range(num_classes))

    m = compute_metrics(y_true, class_names=names, probs=probs)

    p, r, f, s = skm.precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    assert m.accuracy == pytest.approx(skm.accuracy_score(y_true, y_pred), abs=1e-12)
    assert m.macro_f1 == pytest.approx(
        skm.f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        abs=1e-12,
    )
    assert m.macro_precision == pytest.approx(p.mean(), abs=1e-12)
    assert m.macro_recall == pytest.approx(r.mean(), abs=1e-12)
    np.testing.assert_allclose([c.precision for c in m.per_class], p, atol=1e-12)
    np.testing.assert_allclose([c.recall for c in m.per_class], r, atol=1e-12)
    np.testing.assert_allclose([c.f1 for c in m.per_class], f, atol=1e-12)
    assert [c.support for c in m.per_class] == s.tolist()
    np.testing.assert_array_equal(
        np.array(m.confusion_matrix), skm.confusion_matrix(y_true, y_pred, labels=labels)
    )
    assert m.ece == pytest.approx(_reference_ece(y_true, probs, DEFAULT_ECE_BINS), abs=1e-12)
    assert m.ece_bins == DEFAULT_ECE_BINS

    assert accuracy(y_true, y_pred, num_classes) == m.accuracy
    assert macro_f1(y_true, y_pred, num_classes) == m.macro_f1


def test_missing_classes_follow_zero_division_zero_like_sklearn() -> None:
    # Class 2 never appears in y_true; class 3 is absent from both y_true and y_pred.
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 2, 1, 1, 0])
    labels = [0, 1, 2, 3]
    names = ("a", "b", "c", "d")

    m = compute_metrics(y_true, class_names=names, y_pred=y_pred)

    assert m.macro_f1 == pytest.approx(
        skm.f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    by_name = {c.name: c for c in m.per_class}
    assert by_name["c"].precision == 0.0  # predicted once, never correct
    assert by_name["c"].support == 0
    assert (by_name["d"].precision, by_name["d"].recall, by_name["d"].f1) == (0.0, 0.0, 0.0)
    assert m.macro_f1 == pytest.approx((by_name["a"].f1 + by_name["b"].f1) / 4)


def test_hand_computed_toy_example() -> None:
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]

    m = compute_metrics(y_true, class_names=NAMES3, y_pred=y_pred)

    assert m.confusion_matrix == ((2, 1, 0), (0, 1, 1), (0, 0, 1))
    assert m.accuracy == pytest.approx(4 / 6)
    a, b, c = m.per_class
    assert (a.precision, a.recall, a.f1, a.support) == pytest.approx((1.0, 2 / 3, 0.8, 3))
    assert (b.precision, b.recall, b.f1, b.support) == pytest.approx((0.5, 0.5, 0.5, 2))
    assert (c.precision, c.recall, c.f1, c.support) == pytest.approx((0.5, 1.0, 2 / 3, 1))
    assert m.macro_f1 == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert m.worst_class.name == "b"
    assert m.ece is None
    assert m.ece_bins is None


def test_ece_hand_computed_two_bins() -> None:
    # n_bins=2 -> bins [0, 0.5] and (0.5, 1].
    probs = np.array(
        [
            [0.5, 0.5],  # conf 0.5 -> bin 0 (right-closed), pred 0, correct
            [0.6, 0.4],  # conf 0.6 -> bin 1, pred 0, wrong
            [0.1, 0.9],  # conf 0.9 -> bin 1, pred 1, correct
            [0.0, 1.0],  # conf 1.0 -> bin 1, pred 1, correct
        ]
    )
    y_true = np.array([0, 1, 1, 1])

    bins = reliability_bins(y_true, probs, n_bins=2)

    assert bins.edges == (0.0, 0.5, 1.0)
    assert bins.counts == (1, 3)
    assert bins.mean_confidence == pytest.approx((0.5, (0.6 + 0.9 + 1.0) / 3))
    assert bins.accuracy == pytest.approx((1.0, 2 / 3))
    expected = 0.25 * abs(1.0 - 0.5) + 0.75 * abs(2 / 3 - 2.5 / 3)
    assert bins.ece == pytest.approx(expected)
    assert expected_calibration_error(y_true, probs, n_bins=2) == pytest.approx(expected)


def test_ece_is_zero_when_perfectly_calibrated_and_bins_handle_empties() -> None:
    probs = np.eye(3)[[0, 1, 2, 0]]
    y_true = np.array([0, 1, 2, 0])

    bins = reliability_bins(y_true, probs)

    assert bins.ece == 0.0
    assert bins.counts[-1] == 4
    assert sum(bins.counts) == bins.num_samples == 4
    assert bins.mean_confidence[0] == 0.0  # empty bin reported as 0.0
    assert len(bins.edges) == DEFAULT_ECE_BINS + 1


def test_ece_single_bin_is_gap_between_accuracy_and_mean_confidence() -> None:
    y_true, probs = _random_case(7, n=100, num_classes=4)
    acc = float((probs.argmax(axis=1) == y_true).mean())
    conf = float(probs.max(axis=1).mean())

    assert expected_calibration_error(y_true, probs, n_bins=1) == pytest.approx(abs(acc - conf))


def test_float32_softmax_and_torch_tensors_are_accepted() -> None:
    torch.manual_seed(0)
    logits = torch.randn(64, 10, requires_grad=True)
    probs = torch.softmax(logits, dim=1)  # float32, requires grad
    y_true = torch.randint(0, 10, (64,))

    from_torch = compute_metrics(y_true, class_names=NAMES10, probs=probs)
    from_numpy = compute_metrics(y_true.numpy(), class_names=NAMES10, probs=probs.detach().numpy())

    assert from_torch == from_numpy
    assert from_torch.num_samples == 64


def test_probs_predictions_use_argmax_first_index_on_ties() -> None:
    probs = np.array([[0.4, 0.4, 0.2], [0.2, 0.4, 0.4]])
    m = compute_metrics([0, 1], class_names=NAMES3, probs=probs)
    assert m.confusion_matrix == ((1, 0, 0), (0, 1, 0), (0, 0, 0))
    assert m.accuracy == 1.0


def test_to_dict_is_json_serializable_with_stable_schema() -> None:
    y_true, probs = _random_case(3, n=50, num_classes=10)
    m = compute_metrics(y_true, class_names=NAMES10, probs=probs)

    d = json.loads(json.dumps(m.to_dict(), allow_nan=False))

    assert list(d) == [
        "schema_version",
        "num_samples",
        "num_classes",
        "class_names",
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "worst_class_recall",
        "ece",
        "ece_bins",
        "per_class",
        "confusion_matrix",
    ]
    assert d["schema_version"] == METRICS_SCHEMA_VERSION
    assert d["num_samples"] == 50
    assert d["num_classes"] == 10
    assert d["class_names"] == list(NAMES10)
    assert list(d["per_class"][0]) == ["index", "name", "precision", "recall", "f1", "support"]
    assert [c["name"] for c in d["per_class"]] == list(NAMES10)
    assert d["worst_class_recall"] == {"name": m.worst_class.name, "recall": m.worst_class.recall}
    assert np.array(d["confusion_matrix"]).sum() == 50

    no_probs = compute_metrics(y_true, class_names=NAMES10, y_pred=probs.argmax(axis=1)).to_dict()
    assert no_probs["ece"] is None
    assert no_probs["ece_bins"] is None


def test_metrics_are_immutable() -> None:
    m = compute_metrics([0, 1], class_names=NAMES3, y_pred=[0, 1])
    assert isinstance(m, ClassificationMetrics)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.macro_f1 = 1.0  # type: ignore[misc]


def test_scores_from_confusion_matches_label_path() -> None:
    y_true, probs = _random_case(11, n=300, num_classes=5)
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, 5)

    _, _, f1, support = scores_from_confusion(cm)

    assert float(f1.mean()) == macro_f1(y_true, y_pred, 5)
    assert support.tolist() == np.bincount(y_true, minlength=5).tolist()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"y_true": [0, 1], "y_pred": [0, 1], "probs": np.eye(3)[[0, 1]]}, "exactly one"),
        ({"y_true": [0, 1]}, "exactly one"),
        ({"y_true": [0.0, 1.0], "y_pred": [0, 1]}, "integer class indices"),
        ({"y_true": [True, False], "y_pred": [0, 1]}, "integer class indices"),
        ({"y_true": [[0, 1]], "y_pred": [[0, 1]]}, "1-D"),
        ({"y_true": np.array([], dtype=int), "y_pred": np.array([], dtype=int)}, "empty"),
        ({"y_true": [0, 3], "y_pred": [0, 1]}, r"\[0, 3\)"),
        ({"y_true": [0, -1], "y_pred": [0, 1]}, r"\[0, 3\)"),
        ({"y_true": [0, 1, 2], "y_pred": [0, 1]}, "same length"),
        ({"y_true": [0, 1], "probs": np.array([[2.0, -1.0, 0.0], [0.0, 1.0, 0.0]])}, "lie in"),
        ({"y_true": [0, 1], "probs": np.array([[0.2, 0.2, 0.2], [0.0, 1.0, 0.0]])}, "sum to 1"),
        ({"y_true": [0, 1], "probs": np.array([[np.nan, 0.5, 0.5], [0, 1.0, 0]])}, "finite"),
        ({"y_true": [0, 1], "probs": np.eye(2)}, "3 columns"),
        ({"y_true": [0, 1], "probs": np.eye(3, dtype=int)[[0, 1]]}, "floating point"),
        ({"y_true": [0, 1], "probs": np.array([0.5, 0.5])}, "2-D"),
        ({"y_true": [0], "probs": np.zeros((0, 3))}, "probs must not be empty"),
        ({"y_true": [0, 0], "probs": np.ones((2, 1))}, "at least 2 classes"),
        ({"y_true": [[0, 1], [0]], "y_pred": [0, 1]}, "could not be converted"),
        ({"y_true": [0, 1, 2], "probs": np.eye(3)[[0, 1]]}, "same number of samples"),
        ({"y_true": [0, 1], "probs": np.eye(3)[[0, 1]], "n_bins": 0}, "n_bins"),
        ({"y_true": [0, 1], "probs": np.eye(3)[[0, 1]], "n_bins": True}, "n_bins"),
    ],
)
def test_compute_metrics_rejects_bad_inputs(kwargs: dict, match: str) -> None:
    with pytest.raises(MetricsError, match=match):
        compute_metrics(class_names=NAMES3, **kwargs)


@pytest.mark.parametrize(
    ("class_names", "match"),
    [
        ("abc", "sequence of strings"),
        (["only"], "at least 2"),
        (["a", ""], "non-empty strings"),
        (["a", 1], "non-empty strings"),
        (["a", "a"], "unique"),
    ],
)
def test_compute_metrics_rejects_bad_class_names(class_names: object, match: str) -> None:
    with pytest.raises(MetricsError, match=match):
        compute_metrics([0, 1], class_names=class_names, y_pred=[0, 1])  # type: ignore[arg-type]


@pytest.mark.parametrize("num_classes", [1, 0, True, 2.0])
def test_label_functions_reject_bad_num_classes(num_classes: object) -> None:
    with pytest.raises(MetricsError, match="num_classes"):
        confusion_matrix([0, 1], [0, 1], num_classes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cm", "match"),
    [
        (np.zeros((2, 3), dtype=int), "square"),
        (np.zeros((1, 1), dtype=int), "square"),
        (np.zeros((2, 2)), "integer counts"),
        (np.array([[1, -1], [0, 1]]), "non-negative"),
    ],
)
def test_scores_from_confusion_rejects_bad_matrices(cm: np.ndarray, match: str) -> None:
    with pytest.raises(MetricsError, match=match):
        scores_from_confusion(cm)


def test_worst_class_is_lowest_recall_not_lowest_f1() -> None:
    # a: recall 0.5, F1 0.667; b: recall 1.0, F1 0.571; c: recall 0.75, F1 0.857.
    y_true = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2]
    y_pred = [0, 0, 1, 1, 1, 1, 2, 2, 2, 1]

    m = compute_metrics(y_true, class_names=NAMES3, y_pred=y_pred)

    assert min(m.per_class, key=lambda c: c.f1).name == "b"
    assert m.worst_class.name == "a"
    assert m.to_dict()["worst_class_recall"] == {"name": "a", "recall": 0.5}


def test_numpy_integers_accepted_for_num_classes_and_n_bins() -> None:
    y_true, probs = _random_case(5, n=80, num_classes=3)
    y_pred = probs.argmax(axis=1)

    assert macro_f1(y_true, y_pred, np.int64(3)) == macro_f1(y_true, y_pred, 3)
    assert expected_calibration_error(
        y_true, probs, n_bins=np.int64(15)
    ) == expected_calibration_error(y_true, probs, n_bins=15)
    with pytest.raises(MetricsError, match="num_classes"):
        macro_f1(y_true, y_pred, np.bool_(True))  # type: ignore[arg-type]


def test_narrow_label_dtypes_do_not_overflow_flat_index() -> None:
    # 19 * 20 + 19 overflows uint8; the confusion matrix must still be exact.
    y_true = np.array([19, 19, 0], dtype=np.uint8)
    y_pred = np.array([19, 0, 0], dtype=np.uint8)

    cm = confusion_matrix(y_true, y_pred, 20)

    assert cm[19, 19] == 1
    assert cm[19, 0] == 1
    assert cm[0, 0] == 1
    assert cm.sum() == 3


def test_probability_row_sum_tolerance_is_tight() -> None:
    ok = np.array([[0.5005, 0.4995 + 0.0005, 0.0], [0.0, 1.0, 0.0]])
    bad = np.array([[0.502, 0.5, 0.0], [0.0, 1.0, 0.0]])

    assert compute_metrics([0, 1], class_names=NAMES3, probs=ok).accuracy == 1.0
    with pytest.raises(MetricsError, match="sum to 1"):
        compute_metrics([0, 1], class_names=NAMES3, probs=bad)


def test_unconvertible_tensor_dtype_raises_metrics_error() -> None:
    probs = torch.softmax(torch.randn(4, 3), dim=1).to(torch.bfloat16)
    with pytest.raises(MetricsError, match="could not be converted"):
        compute_metrics([0, 1, 2, 0], class_names=NAMES3, probs=probs)
