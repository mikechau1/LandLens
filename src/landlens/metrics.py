"""Classification and calibration metrics shared by training, evaluation, and analysis.

Torch-free (NumPy only) so the trainer, evaluation script, ablation analysis, and web app
all compute every metric the same way. Inputs may be NumPy arrays, sequences, or CPU/CUDA
``torch.Tensor`` objects (converted via ``.detach().cpu().numpy()`` without importing torch).

Conventions:
    * Labels are integer class indices in ``[0, num_classes)``.
    * The confusion matrix has rows = true class and columns = predicted class.
    * Precision, recall, and F1 use ``zero_division = 0``: a class with no predictions has
      precision 0, a class with no true samples has recall 0, and a class absent from both
      ``y_true`` and ``y_pred`` has F1 0. Macro averages always span all ``num_classes``
      classes (matching scikit-learn with ``labels=range(num_classes), zero_division=0``).
    * ECE is top-label expected calibration error over ``n_bins`` equal-width confidence
      bins (Guo et al., 2017). Bin ``i`` holds confidences in ``(i/n, (i+1)/n]``; the first
      bin also holds confidence ``0``. Binning is done in float64 on the stored value, so a
      float32 confidence that rounds to just above an edge ``k/n`` lands in the upper bin; a
      float32 torch implementation (e.g. torchmetrics) may bin such values one lower, with a
      negligible effect on ECE.
"""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

METRICS_SCHEMA_VERSION = 1
DEFAULT_ECE_BINS = 15
_PROB_ATOL = 1e-3


class MetricsError(ValueError):
    """Raised when metric inputs are malformed or inconsistent."""


def _to_numpy(values: Any, name: str) -> np.ndarray:
    try:
        if hasattr(values, "detach") and hasattr(values, "cpu"):
            values = values.detach().cpu().numpy()
        return np.asarray(values)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise MetricsError(f"{name} could not be converted to an array: {exc}") from exc


def _check_int(value: Any, name: str, min_value: int) -> int:
    """Accept Python or NumPy integers (not bools) that are ``>= min_value``."""
    if isinstance(value, bool | np.bool_):
        raise MetricsError(f"{name} must be an int >= {min_value}, got {value!r}")
    try:
        result = operator.index(value)
    except TypeError:
        raise MetricsError(f"{name} must be an int >= {min_value}, got {value!r}") from None
    if result < min_value:
        raise MetricsError(f"{name} must be an int >= {min_value}, got {value!r}")
    return result


def _check_num_classes(num_classes: Any) -> int:
    return _check_int(num_classes, "num_classes", 2)


def _check_labels(values: Any, name: str, num_classes: int) -> np.ndarray:
    arr = _to_numpy(values, name)
    if arr.ndim != 1:
        raise MetricsError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise MetricsError(f"{name} must not be empty")
    if arr.dtype.kind not in "iu":
        raise MetricsError(f"{name} must contain integer class indices, got dtype {arr.dtype}")
    lo, hi = int(arr.min()), int(arr.max())
    if lo < 0 or hi >= num_classes:
        raise MetricsError(f"{name} values must be in [0, {num_classes}), got range [{lo}, {hi}]")
    return arr.astype(np.int64, copy=False)


def _check_pair(y_true: Any, y_pred: Any, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    true = _check_labels(y_true, "y_true", num_classes)
    pred = _check_labels(y_pred, "y_pred", num_classes)
    if true.shape != pred.shape:
        raise MetricsError(
            f"y_true and y_pred must have the same length, got {true.size} and {pred.size}"
        )
    return true, pred


def _check_probs(probs: Any, num_classes: int | None = None) -> np.ndarray:
    arr = _to_numpy(probs, "probs")
    if arr.ndim != 2:
        raise MetricsError(f"probs must be 2-D (num_samples, num_classes), got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise MetricsError("probs must not be empty")
    if arr.shape[1] < 2:
        raise MetricsError(f"probs must have at least 2 classes, got shape {arr.shape}")
    if num_classes is not None and arr.shape[1] != num_classes:
        raise MetricsError(f"probs must have {num_classes} columns, got shape {arr.shape}")
    if arr.dtype.kind != "f":
        raise MetricsError(f"probs must be floating point, got dtype {arr.dtype}")
    arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise MetricsError("probs must be finite")
    if arr.min() < -_PROB_ATOL or arr.max() > 1.0 + _PROB_ATOL:
        raise MetricsError(
            f"probs must lie in [0, 1], got range [{arr.min():.6g}, {arr.max():.6g}]"
        )
    row_sums = arr.sum(axis=1)
    worst = int(np.argmax(np.abs(row_sums - 1.0)))
    if abs(row_sums[worst] - 1.0) > _PROB_ATOL:
        raise MetricsError(
            f"probs rows must sum to 1 (softmax outputs, not logits); "
            f"row {worst} sums to {row_sums[worst]:.6g}"
        )
    return np.clip(arr, 0.0, 1.0)


def _check_n_bins(n_bins: Any) -> int:
    return _check_int(n_bins, "n_bins", 1)


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros(num.shape, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def confusion_matrix(y_true: Any, y_pred: Any, num_classes: int) -> np.ndarray:
    """Return the ``(num_classes, num_classes)`` int64 confusion matrix (rows = true class)."""
    num_classes = _check_num_classes(num_classes)
    true, pred = _check_pair(y_true, y_pred, num_classes)
    flat = np.bincount(true * num_classes + pred, minlength=num_classes * num_classes)
    return flat.reshape(num_classes, num_classes).astype(np.int64, copy=False)


def scores_from_confusion(
    cm: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-class ``(precision, recall, f1, support)`` arrays from a confusion matrix.

    Accepts any square non-negative integer matrix, so callers such as the paired bootstrap
    can build many confusion matrices cheaply and reuse one scoring rule.
    """
    arr = _to_numpy(cm, "confusion matrix")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise MetricsError(f"confusion matrix must be square with >= 2 classes, got {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise MetricsError(f"confusion matrix must be integer counts, got dtype {arr.dtype}")
    if arr.min() < 0:
        raise MetricsError("confusion matrix counts must be non-negative")
    arr = arr.astype(np.int64, copy=False)
    tp = np.diag(arr).astype(np.float64)
    support = arr.sum(axis=1)
    predicted = arr.sum(axis=0)
    precision = _safe_divide(tp, predicted.astype(np.float64))
    recall = _safe_divide(tp, support.astype(np.float64))
    f1 = _safe_divide(2.0 * tp, (support + predicted).astype(np.float64))
    return precision, recall, f1, support


def accuracy(y_true: Any, y_pred: Any, num_classes: int) -> float:
    """Fraction of samples whose predicted class equals the true class."""
    num_classes = _check_num_classes(num_classes)
    true, pred = _check_pair(y_true, y_pred, num_classes)
    return float(np.mean(true == pred))


def macro_f1(y_true: Any, y_pred: Any, num_classes: int) -> float:
    """Unweighted mean of per-class F1 over all ``num_classes`` classes (primary metric)."""
    _, _, f1, _ = scores_from_confusion(confusion_matrix(y_true, y_pred, num_classes))
    return float(f1.mean())


@dataclass(frozen=True)
class ReliabilityBins:
    """Per-bin top-label calibration summary (input to ECE and reliability diagrams).

    Empty bins have ``count == 0`` and report ``0.0`` for both mean confidence and accuracy;
    use ``counts`` to mask them when plotting.
    """

    edges: tuple[float, ...]
    counts: tuple[int, ...]
    mean_confidence: tuple[float, ...]
    accuracy: tuple[float, ...]

    @property
    def num_samples(self) -> int:
        return sum(self.counts)

    @property
    def ece(self) -> float:
        n = self.num_samples
        return float(
            sum(
                (count / n) * abs(acc - conf)
                for count, conf, acc in zip(
                    self.counts, self.mean_confidence, self.accuracy, strict=True
                )
            )
        )


def reliability_bins(
    y_true: Any,
    probs: Any,
    n_bins: int = DEFAULT_ECE_BINS,
) -> ReliabilityBins:
    """Bin samples by top-label confidence (``max(probs)``) into equal-width bins."""
    n_bins = _check_n_bins(n_bins)
    p = _check_probs(probs)
    true = _check_labels(y_true, "y_true", p.shape[1])
    if true.size != p.shape[0]:
        raise MetricsError(
            f"y_true and probs must have the same number of samples, "
            f"got {true.size} and {p.shape[0]}"
        )
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-closed bins (lo, hi]; confidence 0 falls into bin 0.
    idx = np.searchsorted(edges[1:-1], confidence, side="left")
    counts = np.bincount(idx, minlength=n_bins)
    conf_sum = np.bincount(idx, weights=confidence, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct, minlength=n_bins)
    return ReliabilityBins(
        edges=tuple(float(e) for e in edges),
        counts=tuple(int(c) for c in counts),
        mean_confidence=tuple(float(v) for v in _safe_divide(conf_sum, counts)),
        accuracy=tuple(float(v) for v in _safe_divide(acc_sum, counts)),
    )


def expected_calibration_error(
    y_true: Any,
    probs: Any,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Top-label expected calibration error over ``n_bins`` equal-width bins (default 15)."""
    return reliability_bins(y_true, probs, n_bins).ece


@dataclass(frozen=True)
class ClassScore:
    """Precision, recall, F1, and support for one class."""

    index: int
    name: str
    precision: float
    recall: float
    f1: float
    support: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "support": self.support,
        }


@dataclass(frozen=True)
class ClassificationMetrics:
    """Full metric report for one set of predictions (serialized by ``to_dict``)."""

    num_samples: int
    class_names: tuple[str, ...]
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    per_class: tuple[ClassScore, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    ece: float | None = None
    ece_bins: int | None = None

    @property
    def worst_class(self) -> ClassScore:
        """Class with the lowest recall (ties broken by lowest class index)."""
        return min(self.per_class, key=lambda s: (s.recall, s.index))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict with a stable, versioned schema."""
        worst = self.worst_class
        return {
            "schema_version": METRICS_SCHEMA_VERSION,
            "num_samples": self.num_samples,
            "num_classes": len(self.class_names),
            "class_names": list(self.class_names),
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "worst_class_recall": {"name": worst.name, "recall": worst.recall},
            "ece": self.ece,
            "ece_bins": self.ece_bins,
            "per_class": [score.to_dict() for score in self.per_class],
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
        }


def _check_class_names(class_names: Any) -> tuple[str, ...]:
    if isinstance(class_names, str) or not isinstance(class_names, Sequence):
        raise MetricsError(f"class_names must be a sequence of strings, got {class_names!r}")
    names = tuple(class_names)
    if len(names) < 2:
        raise MetricsError(f"class_names must contain at least 2 classes, got {len(names)}")
    for name in names:
        if not isinstance(name, str) or not name:
            raise MetricsError(f"class_names must be non-empty strings, got {name!r}")
    if len(set(names)) != len(names):
        raise MetricsError(f"class_names must be unique, got {list(names)}")
    return names


def compute_metrics(
    y_true: Any,
    *,
    class_names: Sequence[str],
    y_pred: Any = None,
    probs: Any = None,
    n_bins: int = DEFAULT_ECE_BINS,
) -> ClassificationMetrics:
    """Compute every LandLens classification metric for one set of predictions.

    Pass exactly one of ``probs`` (softmax probabilities, shape ``(N, C)``; predictions are
    their argmax and ECE is included) or ``y_pred`` (class indices; ECE is ``None`` and
    ``n_bins`` is unused).
    """
    names = _check_class_names(class_names)
    num_classes = len(names)
    if (probs is None) == (y_pred is None):
        raise MetricsError("pass exactly one of `probs` or `y_pred`")

    ece: float | None = None
    ece_bins: int | None = None
    if probs is not None:
        p = _check_probs(probs, num_classes)
        bins = reliability_bins(y_true, p, n_bins)
        pred = p.argmax(axis=1)
        ece, ece_bins = bins.ece, n_bins
    else:
        pred = y_pred

    cm = confusion_matrix(y_true, pred, num_classes)
    precision, recall, f1, support = scores_from_confusion(cm)
    num_samples = int(cm.sum())
    per_class = tuple(
        ClassScore(
            index=i,
            name=names[i],
            precision=float(precision[i]),
            recall=float(recall[i]),
            f1=float(f1[i]),
            support=int(support[i]),
        )
        for i in range(num_classes)
    )
    acc = float(np.trace(cm) / num_samples)
    return ClassificationMetrics(
        num_samples=num_samples,
        class_names=names,
        accuracy=acc,
        macro_f1=float(f1.mean()),
        macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),
        per_class=per_class,
        confusion_matrix=tuple(tuple(int(v) for v in row) for row in cm),
        ece=ece,
        ece_bins=ece_bins,
    )
