"""Config-driven training loop with validation-based checkpointing, early stopping, and resume.

One call to :func:`train` runs a single experiment end to end:

* seeds everything (``set_seed``), builds the train/val loaders (the test split is never
  built here), the model, optimizer, per-epoch LR schedule, and optional CUDA AMP;
* after every epoch evaluates the validation split, logs train/val loss, accuracy, macro F1,
  ECE, and LR to TensorBoard (x-axis = optimizer step), and appends a row to
  ``history.jsonl`` (x-axis = epoch);
* keeps ``best.pt`` (highest validation macro F1; ties keep the earlier epoch) and
  ``last.pt`` (full training state), stops early after ``early_stopping_patience`` epochs
  without improvement, and writes ``summary.json`` plus TensorBoard HParams at the end.

``resume=True`` continues from ``last.pt`` with identical optimizer, scheduler, AMP scaler,
global RNG, and DataLoader-generator state. The shuffle order is always restored; with
``data.num_workers = 0`` on CPU a resumed run reproduces the weights of an uninterrupted
one exactly, while with worker processes the (still seeded) augmentation draws after the
resume point differ. Checkpoints load with ``torch.load(..., weights_only=True)``.
"""

import json
import logging
import math
import os
import pickle
import random
import shutil
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

import landlens
from landlens.config import Config, OptimizerConfig
from landlens.data import DataLoaders, build_dataloaders
from landlens.metrics import ClassificationMetrics, compute_metrics
from landlens.models import build_model, count_parameters
from landlens.seed import set_seed
from landlens.tracking import (
    TAG_LR,
    TAG_TRAIN_ACC,
    TAG_TRAIN_LOSS,
    TAG_TRAIN_MACRO_F1,
    TAG_VAL_ACC,
    TAG_VAL_ECE,
    TAG_VAL_LOSS,
    TAG_VAL_MACRO_F1,
    ExperimentLogger,
    collect_run_metadata,
)

logger = logging.getLogger(__name__)

CHECKPOINT_SCHEMA_VERSION = 1
BEST_CHECKPOINT = "best.pt"
LAST_CHECKPOINT = "last.pt"
HISTORY_FILE = "history.jsonl"
SUMMARY_FILE = "summary.json"
TAG_TRAIN_LOSS_STEP = "train/loss_step"
STEP_SCHEDULER_DECAYS = 3
STEP_SCHEDULER_GAMMA = 0.1


class TrainingError(RuntimeError):
    """Raised when a run cannot be started, resumed, or loaded."""


@dataclass(frozen=True)
class TrainResult:
    """Outcome of :func:`train` (also serialized into ``summary.json``)."""

    run_dir: Path
    checkpoint_dir: Path
    best_epoch: int
    best_val_macro_f1: float
    epochs_completed: int
    stopped_early: bool
    global_step: int

    @property
    def best_checkpoint(self) -> Path:
        return self.checkpoint_dir / BEST_CHECKPOINT

    @property
    def last_checkpoint(self) -> Path:
        return self.checkpoint_dir / LAST_CHECKPOINT


# ----------------------------------------------------------------------------- building blocks


def resolve_device(spec: str) -> torch.device:
    """Map ``train.device`` (``auto``, ``cpu``, ``cuda``, ``cuda:N``) to a usable device."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise TrainingError(f"train.device={spec!r} but CUDA is not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise TrainingError(
                f"train.device={spec!r} but only {torch.cuda.device_count()} CUDA device(s)"
            )
    return device


def build_optimizer(params: Iterable[nn.Parameter], cfg: OptimizerConfig) -> torch.optim.Optimizer:
    """Build the optimizer named by ``optimizer.name`` (``adamw``, ``adam``, or ``sgd``)."""
    params = list(params)
    if cfg.name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    if cfg.name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    if cfg.name == "sgd":
        return torch.optim.SGD(
            params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
        )
    raise TrainingError(f"unsupported optimizer: {cfg.name!r}")


def lr_factor(epoch: int, *, epochs: int, warmup_epochs: int, scheduler: str) -> float:
    """Multiplier on the base LR for 0-based ``epoch`` (the schedule is stepped per epoch).

    * Warm-up: linear ramp ``(epoch + 1) / (warmup_epochs + 1)`` for the first epochs.
    * ``none``: constant ``1`` afterwards.
    * ``cosine``: ``0.5 * (1 + cos(pi * t))`` with ``t = (epoch - warmup) / (epochs - warmup)``,
      so the first post-warm-up epoch uses the full LR and the last stays above zero.
    * ``step``: multiply by ``0.1`` three times, evenly spaced over the post-warm-up epochs.
    """
    if epoch < warmup_epochs:
        return (epoch + 1) / (warmup_epochs + 1)
    span = epochs - warmup_epochs
    progress = epoch - warmup_epochs
    if scheduler == "none":
        return 1.0
    if scheduler == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress / span))
    if scheduler == "step":
        step_size = max(1, math.ceil(span / (STEP_SCHEDULER_DECAYS + 1)))
        return STEP_SCHEDULER_GAMMA ** min(progress // step_size, STEP_SCHEDULER_DECAYS)
    raise TrainingError(f"unsupported scheduler: {scheduler!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config) -> LambdaLR:
    """Per-epoch ``LambdaLR`` implementing :func:`lr_factor` for ``cfg.train``."""
    train_cfg = cfg.train

    def factor(epoch: int) -> float:
        return lr_factor(
            epoch,
            epochs=train_cfg.epochs,
            warmup_epochs=train_cfg.warmup_epochs,
            scheduler=train_cfg.scheduler,
        )

    return LambdaLR(optimizer, lr_lambda=factor)


@dataclass(frozen=True)
class EpochResult:
    loss: float
    metrics: ClassificationMetrics
    steps: int


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    class_names: tuple[str, ...],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    on_step: Callable[[float], None] | None = None,
) -> EpochResult:
    """Run one pass over ``loader``: training if ``optimizer`` is given, else evaluation.

    Evaluation computes softmax probabilities, so its metrics include ECE.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, total = 0.0, 0
    targets: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    steps = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            if training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                steps += 1
            loss_value = loss.item()
            if on_step is not None:
                on_step(loss_value)
            batch = y.shape[0]
            total_loss += loss_value * batch
            total += batch
            targets.append(y.detach().cpu())
            logits = logits.detach().float()
            outputs.append(
                logits.argmax(dim=1).cpu() if training else torch.softmax(logits, dim=1).cpu()
            )
    if total == 0:
        raise TrainingError("loader yielded no samples")
    y_true = torch.cat(targets)
    if training:
        metrics = compute_metrics(y_true, class_names=class_names, y_pred=torch.cat(outputs))
    else:
        metrics = compute_metrics(y_true, class_names=class_names, probs=torch.cat(outputs))
    return EpochResult(loss=total_loss / total, metrics=metrics, steps=steps)


# ----------------------------------------------------------------------------- checkpoints


def _atomic_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state() -> dict[str, Any]:
    np_state = np.random.get_state()  # noqa: NPY002
    return {
        "python": random.getstate(),
        "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))  # noqa: NPY002
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a LandLens checkpoint safely (``weights_only=True``) and check its schema."""
    path = Path(path)
    if not path.is_file():
        raise TrainingError(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise TrainingError(
            f"{path} is not a LandLens checkpoint with schema_version {CHECKPOINT_SCHEMA_VERSION}"
        )
    return ckpt


def model_from_checkpoint(
    ckpt: dict[str, Any], map_location: str | torch.device = "cpu"
) -> tuple[nn.Module, Config]:
    """Rebuild the model stored in a checkpoint (no pretrained-weight download)."""
    cfg = Config.from_dict(ckpt["config"])
    model = build_model(replace(cfg.model, pretrained=False))
    model.load_state_dict(ckpt["model_state"])
    return model.to(map_location), cfg


def _inference_payload(
    *,
    cfg: Config,
    model: nn.Module,
    loaders: DataLoaders,
    epoch: int,
    global_step: int,
    val_metrics: ClassificationMetrics,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "landlens_version": landlens.__version__,
        "run_name": cfg.run_name,
        "epoch": epoch,
        "global_step": global_step,
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "class_names": list(loaders.class_names),
        "normalization": loaders.normalization.to_dict(),
        "image_size": cfg.data.image_size,
        "data": loaders.provenance(),
        "val_metrics": val_metrics.to_dict(),
        "metadata": metadata,
    }


# ----------------------------------------------------------------------------- train

_INFERENCE_KEYS = (
    "schema_version",
    "landlens_version",
    "run_name",
    "epoch",
    "global_step",
    "model_state",
    "config",
    "class_names",
    "normalization",
    "image_size",
    "data",
    "val_metrics",
    "metadata",
)


def _result_fields(result: TrainResult) -> dict[str, Any]:
    return {
        "best_epoch": result.best_epoch,
        "best_val_macro_f1": result.best_val_macro_f1,
        "epochs_completed": result.epochs_completed,
        "stopped_early": result.stopped_early,
        "global_step": result.global_step,
    }


def _check_run_flags(cfg: Config, *, resume: bool, overwrite: bool) -> None:
    if resume and overwrite:
        raise TrainingError("resume and overwrite are mutually exclusive")
    ckpt_dir = cfg.checkpoint_dir
    if resume:
        if not (ckpt_dir / LAST_CHECKPOINT).is_file():
            raise TrainingError(f"cannot resume: {ckpt_dir / LAST_CHECKPOINT} not found")
    elif (ckpt_dir.exists() or cfg.run_dir.exists()) and not overwrite:
        raise TrainingError(
            f"run {cfg.run_name!r} already exists ({cfg.run_dir} / {ckpt_dir}); "
            "pass resume=True (--resume) to continue it or overwrite=True (--overwrite)"
        )


def _open_logger(
    cfg: Config, *, overwrite: bool, resume: bool, purge_step: int | None
) -> ExperimentLogger:
    """Claim the run (exclusive lock) before anything on disk is modified."""
    try:
        return ExperimentLogger.from_config(
            cfg, overwrite=overwrite, resume=resume, purge_step=purge_step
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise TrainingError(str(exc)) from exc


def _repair_best_checkpoint(ckpt_dir: Path, state: dict[str, Any]) -> None:
    """Make ``best.pt`` agree with ``last.pt`` after a crash between the two saves.

    ``last.pt`` is always written first, so a stale or missing ``best.pt`` can only mean the
    crash hit the epoch that set the new best, whose weights ``last.pt`` itself holds.
    """
    best_path = ckpt_dir / BEST_CHECKPOINT
    try:
        if load_checkpoint(best_path)["epoch"] == state["best_epoch"]:
            return
    except (TrainingError, RuntimeError, OSError, pickle.UnpicklingError):
        pass
    if state["best_epoch"] != state["epoch"]:
        raise TrainingError(
            f"{best_path} does not match epoch {state['best_epoch']} recorded in last.pt "
            "and cannot be rebuilt; retrain with --overwrite"
        )
    _atomic_save({**{k: state[k] for k in _INFERENCE_KEYS}, "kind": "best"}, best_path)
    logger.info("rebuilt %s from last.pt (epoch %d)", best_path.name, state["epoch"])


def train(
    cfg: Config,
    *,
    resume: bool = False,
    overwrite: bool = False,
    split_path: str | Path | None = None,
    stats_path: str | Path | None = None,
) -> TrainResult:
    """Train one configured run; see the module docstring for outputs and guarantees."""
    _check_run_flags(cfg, resume=resume, overwrite=overwrite)
    run_dir, ckpt_dir = cfg.run_dir, cfg.checkpoint_dir
    state: dict[str, Any] | None = None
    if resume:
        state = load_checkpoint(ckpt_dir / LAST_CHECKPOINT)
        if state.get("kind") != "last":
            raise TrainingError(f"{ckpt_dir / LAST_CHECKPOINT} is not a resumable checkpoint")
        if Config.from_dict(state["config"]) != cfg:
            raise TrainingError("cannot resume: the checkpoint was trained with a different config")
        if state["finished"]:
            logger.info("run %s already finished; nothing to do", cfg.run_name)
            return TrainResult(run_dir=run_dir, checkpoint_dir=ckpt_dir, **state["result"])

    set_seed(cfg.seed, cfg.deterministic)
    device = resolve_device(cfg.train.device)
    use_amp = cfg.train.amp and device.type == "cuda"
    if cfg.train.amp and not use_amp:
        warnings.warn("train.amp=true ignored: mixed precision requires CUDA", stacklevel=2)

    loaders = build_dataloaders(cfg, device=device, split_path=split_path, stats_path=stats_path)
    # On resume the weights come from last.pt, so skip the ImageNet download.
    model = build_model(replace(cfg.model, pretrained=False) if resume else cfg.model).to(device)
    optimizer = build_optimizer(model.parameters(), cfg.optimizer)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()
    params = count_parameters(model)

    start_epoch, global_step = 0, 0
    best_epoch, best_f1, stale = 0, -math.inf, 0
    history: list[dict[str, Any]] = []
    result: TrainResult | None = None
    last: dict[str, Any] | None = None
    training_done = False
    if state is None:
        # Plain JSON types only (torch.__version__ is a str subclass) so weights_only loads work.
        metadata = json.loads(json.dumps(collect_run_metadata(), default=str))
    else:
        metadata = state["metadata"]  # keep the original provenance (git SHA) across resumes
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        if scaler is not None and state["scaler_state"] is not None:
            scaler.load_state_dict(state["scaler_state"])
        start_epoch, global_step = state["epoch"], state["global_step"]
        best_epoch, best_f1, stale = state["best_epoch"], state["best_val_macro_f1"], state["stale"]
        history = list(state["history"])
        _set_rng_state(state["rng"])
        loaders.train.generator.set_state(state["train_generator"])
        result = TrainResult(run_dir=run_dir, checkpoint_dir=ckpt_dir, **state["result"])
        last = state
        training_done = result.stopped_early or start_epoch >= cfg.train.epochs

    tb = _open_logger(
        cfg, overwrite=overwrite, resume=resume, purge_step=global_step + 1 if resume else None
    )
    with tb:
        # Destructive steps happen only now that this process holds the run lock.
        if overwrite and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        if state is not None:
            _repair_best_checkpoint(ckpt_dir, state)
        history_path = run_dir / HISTORY_FILE
        history_path.write_text(
            "".join(json.dumps(row) + "\n" for row in history), encoding="utf-8"
        )
        if not resume:
            tb.log_text(
                "model",
                f"{cfg.model.name}: {params.total:,} parameters ({params.trainable:,} trainable); "
                f"device={device}; amp={use_amp}; sizes={loaders.sizes()}",
            )
        logger.info(
            "%s: %s params on %s, %s, epochs %d-%d",
            cfg.run_name,
            f"{params.total:,}",
            device,
            loaders.sizes(),
            start_epoch + 1,
            cfg.train.epochs,
        )

        def on_step(loss: float) -> None:
            nonlocal global_step
            global_step += 1
            if global_step % cfg.logging.log_every_n_steps == 0:
                tb.log_scalar(TAG_TRAIN_LOSS_STEP, loss, global_step)

        epochs = range(start_epoch + 1, cfg.train.epochs + 1) if not training_done else range(0)
        for epoch in epochs:
            lr = optimizer.param_groups[0]["lr"]
            started = time.perf_counter()
            train_out = run_epoch(
                model,
                loaders.train,
                device=device,
                class_names=loaders.class_names,
                loss_fn=train_loss_fn,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                on_step=on_step,
            )
            val_out = run_epoch(
                model,
                loaders.val,
                device=device,
                class_names=loaders.class_names,
                loss_fn=eval_loss_fn,
                use_amp=use_amp,
            )
            scheduler.step()
            seconds = time.perf_counter() - started

            val_f1 = val_out.metrics.macro_f1
            improved = val_f1 > best_f1
            if improved:
                best_epoch, best_f1, stale = epoch, val_f1, 0
            else:
                stale += 1
            patience = cfg.train.early_stopping_patience
            stopped_early = patience is not None and stale >= patience and epoch < cfg.train.epochs

            row = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": lr,
                "train_loss": train_out.loss,
                "train_accuracy": train_out.metrics.accuracy,
                "train_macro_f1": train_out.metrics.macro_f1,
                "val_loss": val_out.loss,
                "val_accuracy": val_out.metrics.accuracy,
                "val_macro_f1": val_f1,
                "val_ece": val_out.metrics.ece,
                "seconds": round(seconds, 3),
                "best": improved,
            }
            history.append(row)
            tb.log_scalars(
                {
                    TAG_TRAIN_LOSS: train_out.loss,
                    TAG_TRAIN_ACC: train_out.metrics.accuracy,
                    TAG_TRAIN_MACRO_F1: train_out.metrics.macro_f1,
                    TAG_VAL_LOSS: val_out.loss,
                    TAG_VAL_ACC: val_out.metrics.accuracy,
                    TAG_VAL_MACRO_F1: val_f1,
                    TAG_VAL_ECE: float(val_out.metrics.ece or 0.0),
                    TAG_LR: lr,
                    "epoch": float(epoch),
                },
                step=global_step,
            )
            tb.flush()
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            logger.info(
                "epoch %d/%d  train_loss=%.4f  val_loss=%.4f  val_macro_f1=%.4f%s  (%.1fs)",
                epoch,
                cfg.train.epochs,
                train_out.loss,
                val_out.loss,
                val_f1,
                " *" if improved else "",
                seconds,
            )

            result = TrainResult(
                run_dir=run_dir,
                checkpoint_dir=ckpt_dir,
                best_epoch=best_epoch,
                best_val_macro_f1=best_f1,
                epochs_completed=epoch,
                stopped_early=stopped_early,
                global_step=global_step,
            )
            last = _inference_payload(
                cfg=cfg,
                model=model,
                loaders=loaders,
                epoch=epoch,
                global_step=global_step,
                val_metrics=val_out.metrics,
                metadata=metadata,
            )
            last.update(
                kind="last",
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                scaler_state=scaler.state_dict() if scaler is not None else None,
                rng=_rng_state(),
                train_generator=loaders.train.generator.get_state(),
                best_epoch=best_epoch,
                best_val_macro_f1=best_f1,
                stale=stale,
                history=history,
                finished=False,
                result=_result_fields(result),
            )
            # last.pt first: a crash before best.pt is rewritten is repaired on resume.
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _atomic_save(last, ckpt_dir / LAST_CHECKPOINT)
            if improved:
                best = {k: last[k] for k in _INFERENCE_KEYS}
                _atomic_save({**best, "kind": "best"}, ckpt_dir / BEST_CHECKPOINT)
            if stopped_early:
                logger.info("early stopping: no improvement for %d epoch(s)", stale)
                break

        assert result is not None
        assert last is not None
        best_ckpt = load_checkpoint(ckpt_dir / BEST_CHECKPOINT)
        tb.log_hparams(
            cfg,
            {
                "best_val_macro_f1": best_f1,
                "best_val_accuracy": best_ckpt["val_metrics"]["accuracy"],
                "best_epoch": float(best_epoch),
            },
        )
        summary = {
            **_result_fields(result),
            "best_checkpoint": result.best_checkpoint.as_posix(),
            "last_checkpoint": result.last_checkpoint.as_posix(),
            "run_name": cfg.run_name,
            "device": str(device),
            "amp": use_amp,
            "parameters": params.total,
            "data": loaders.provenance(),
            "best_val_metrics": best_ckpt["val_metrics"],
            "total_seconds": round(sum(row["seconds"] for row in history), 3),
        }
        (run_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        # Only now is the run complete; a crash before this point is finished by --resume.
        _atomic_save({**last, "finished": True}, ckpt_dir / LAST_CHECKPOINT)
    return result
