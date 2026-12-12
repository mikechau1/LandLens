"""Evaluate a trained checkpoint on the validation or held-out test split.

:func:`evaluate_checkpoint` writes four files to the output directory (by default
``runs/<experiment>/<run_name>/eval/<split>/``):

* ``metrics.json``: the stable, versioned report consumed by ablation aggregation (M4-03):
  run identity (model, augmentation, train fraction, seed, tag), checkpoint provenance, data
  provenance, mean NLL, and the full :class:`landlens.metrics.ClassificationMetrics` dict.
* ``confusion_matrix.csv`` / ``confusion_matrix.png``: rows = true class, columns = predicted.
* ``predictions.csv``: one row per tile (sample id, label, prediction, confidence, all class
  probabilities rounded to 6 decimals) for failure analysis; calibration code must read the
  exact logits from ``predictions.npz`` instead.
* ``predictions.npz``: ``sample_ids``, ``labels`` and float32 ``logits`` (exact values for
  temperature scaling in M5-02 and the paired bootstrap over tile IDs in M4-04).

The test split is only ever touched when ``split="test"`` is requested explicitly. Before
evaluating, the checkpoint's recorded data provenance (manifest and training-index
fingerprints, split seed, normalization) must match the current split files, so a model is
never scored against a different split or normalization than it was trained with.
"""

import csv
import hashlib
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from landlens.config import Config
from landlens.data.dataset import EuroSATDataset
from landlens.data.loaders import _make_dataloader, _portable_path, build_datasets
from landlens.metrics import ClassificationMetrics, compute_metrics
from landlens.training import TrainingError, load_checkpoint, model_from_checkpoint, resolve_device

EVAL_SCHEMA_VERSION = 1
METRICS_FILE = "metrics.json"
CONFUSION_CSV = "confusion_matrix.csv"
CONFUSION_PNG = "confusion_matrix.png"
PREDICTIONS_CSV = "predictions.csv"
PREDICTIONS_NPZ = "predictions.npz"
OUTPUT_FILES = (METRICS_FILE, CONFUSION_CSV, CONFUSION_PNG, PREDICTIONS_CSV, PREDICTIONS_NPZ)

Split = Literal["val", "test"]


class EvaluationError(RuntimeError):
    """Raised when a checkpoint cannot be evaluated consistently."""


@dataclass(frozen=True)
class EvaluationResult:
    """Paths and headline numbers of one evaluation."""

    out_dir: Path
    split: Split
    metrics: ClassificationMetrics
    nll: float

    @property
    def metrics_path(self) -> Path:
        return self.out_dir / METRICS_FILE


def default_eval_dir(cfg: Config, split: Split, checkpoint_kind: str = "best") -> Path:
    """``runs/<experiment>/<run_name>/eval/<split>`` (suffixed for non-best checkpoints)."""
    name = split if checkpoint_kind == "best" else f"{split}-{checkpoint_kind}"
    return cfg.run_dir / "eval" / name


def _sha256_lines(values: tuple[str, ...]) -> str:
    return hashlib.sha256("".join(v + "\n" for v in values).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_provenance(ckpt: dict[str, Any], spec: Any, norm: Any) -> None:
    recorded = ckpt["data"]
    current = {
        "manifest_sha256": spec.manifest_sha256,
        "train_indices_sha256": spec.train_indices_sha256,
        "split_seed": spec.split_seed,
    }
    for key, value in current.items():
        if recorded.get(key) != value:
            raise EvaluationError(
                f"checkpoint was trained with {key}={recorded.get(key)!r} but the current split "
                f"has {value!r}; evaluate against the split files it was trained with"
            )
    if ckpt["normalization"] != norm.to_dict():
        raise EvaluationError(
            f"checkpoint normalization {ckpt['normalization']} differs from the current "
            f"resolution {norm.to_dict()}"
        )
    if list(spec.classes) != list(ckpt["class_names"]):
        raise EvaluationError("checkpoint class names differ from the split's classes")


@torch.no_grad()
def _predict(
    model: nn.Module, dataset: EuroSATDataset, *, cfg: Config, device: torch.device, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    loader = _make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.data.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        seed=cfg.seed,
    )
    model.eval().to(device)
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy().astype(np.int64)


def _write_confusion(cm: tuple[tuple[int, ...], ...], names: tuple[str, ...], out: Path) -> None:
    with (out / CONFUSION_CSV).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\pred", *names])
        for name, row in zip(names, cm, strict=True):
            writer.writerow([name, *row])

    from matplotlib.figure import Figure  # no pyplot: never switches the global backend

    counts = np.asarray(cm, dtype=np.int64)
    support = counts.sum(axis=1, keepdims=True)
    share = np.divide(counts, support, out=np.zeros(counts.shape), where=support > 0)
    fig = Figure(figsize=(8, 7), dpi=120)
    ax = fig.add_subplot()
    ax.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(len(names)):
        for j in range(len(names)):
            if counts[i, j]:
                ax.text(
                    j,
                    i,
                    str(counts[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if share[i, j] > 0.5 else "black",
                )
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix (counts; shading = share of true class)")
    fig.tight_layout()
    fig.savefig(out / CONFUSION_PNG)


def _write_predictions(
    out: Path,
    sample_ids: tuple[str, ...],
    labels: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    names: tuple[str, ...],
) -> None:
    np.savez_compressed(
        out / PREDICTIONS_NPZ,
        sample_ids=np.asarray(sample_ids),
        labels=labels,
        logits=logits.astype(np.float32),
        class_names=np.asarray(names),
    )
    preds = probs.argmax(axis=1)
    with (out / PREDICTIONS_CSV).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sample_id",
                "label",
                "label_name",
                "pred",
                "pred_name",
                "confidence",
                "correct",
                *(f"prob_{n}" for n in names),
            ]
        )
        for sid, y, p, row in zip(sample_ids, labels, preds, probs, strict=True):
            writer.writerow(
                [
                    sid,
                    int(y),
                    names[y],
                    int(p),
                    names[p],
                    f"{row[p]:.6f}",
                    int(y == p),
                    *(f"{v:.6f}" for v in row),
                ]
            )


def evaluate_checkpoint(
    checkpoint: str | Path,
    *,
    split: Split = "val",
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    device: str = "auto",
    batch_size: int | None = None,
    data_root: str | Path | None = None,
    split_path: str | Path | None = None,
    stats_path: str | Path | None = None,
) -> EvaluationResult:
    """Evaluate ``checkpoint`` on ``split`` and write the files listed in the module docstring."""
    if split not in ("val", "test"):
        raise EvaluationError(f"split must be 'val' or 'test', got {split!r}")
    if batch_size is not None and (isinstance(batch_size, bool) or batch_size < 1):
        raise EvaluationError(f"batch_size must be an int >= 1, got {batch_size!r}")
    checkpoint = Path(checkpoint)
    try:
        ckpt = load_checkpoint(checkpoint)
        model, cfg = model_from_checkpoint(ckpt)
        torch_device = resolve_device(device)
    except TrainingError as exc:
        raise EvaluationError(str(exc)) from exc
    if data_root is not None:
        cfg = replace(cfg, data=replace(cfg.data, root=str(data_root)))

    out = Path(out_dir) if out_dir is not None else default_eval_dir(cfg, split, ckpt["kind"])
    existing = [name for name in OUTPUT_FILES if (out / name).exists()]
    if existing and not overwrite:
        raise EvaluationError(f"{out} already has {existing}; pass overwrite=True to replace them")

    datasets, norm, spec = build_datasets(
        cfg, include_test=split == "test", split_path=split_path, stats_path=stats_path
    )
    _check_provenance(ckpt, spec, norm)
    dataset = datasets[split]
    names = tuple(ckpt["class_names"])
    logits, labels = _predict(
        model, dataset, cfg=cfg, device=torch_device, batch_size=batch_size or cfg.train.batch_size
    )
    logits_t = torch.from_numpy(logits).double()
    probs = torch.softmax(logits_t, dim=1).numpy()
    nll = float(nn.functional.cross_entropy(logits_t, torch.from_numpy(labels)).item())
    metrics = compute_metrics(labels, class_names=names, probs=probs)

    out.mkdir(parents=True, exist_ok=True)
    # Remove the completion marker first, so a crash below never leaves an old metrics.json
    # next to new predictions.
    (out / METRICS_FILE).unlink(missing_ok=True)
    _write_predictions(out, dataset.sample_ids, labels, logits, probs, names)
    _write_confusion(metrics.confusion_matrix, names, out)
    report = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "split": split,
        "num_samples": metrics.num_samples,
        # Ordered fingerprint of the evaluated tile IDs: equal across runs <=> paired samples.
        "sample_ids_sha256": _sha256_lines(dataset.sample_ids),
        "run": {
            "run_name": cfg.run_name,
            "experiment": cfg.logging.experiment,
            "model": cfg.model.name,
            "pretrained": cfg.model.pretrained,
            "augmentation": cfg.augmentation.enabled,
            "train_fraction": cfg.data.train_fraction,
            "seed": cfg.seed,
            "tag": cfg.logging.tag,
            "image_size": cfg.data.image_size,
        },
        "checkpoint": {
            "path": _portable_path(checkpoint),
            "sha256": _sha256_file(checkpoint),
            "kind": ckpt["kind"],
            "epoch": ckpt["epoch"],
            "global_step": ckpt["global_step"],
            "git_commit": ckpt["metadata"].get("git_commit"),
        },
        "data": ckpt["data"],
        "nll": nll,
        "metrics": metrics.to_dict(),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    # metrics.json last: its presence marks a complete evaluation (M4-01 skips such runs).
    tmp = out / f".{METRICS_FILE}.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out / METRICS_FILE)
    return EvaluationResult(out_dir=out, split=split, metrics=metrics, nll=nll)
