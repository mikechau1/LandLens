"""Ablation sweep: plan, run (resumably), and estimate the 36-run grid plus the pretraining control.

The plan follows Phase 1 (``docs/crisp-dm/01-business-understanding.md`` §6-7):

* **Grid (36 runs):** ``model x augmentation x train_fraction x seed`` from
  :func:`landlens.naming.iter_ablation_grid`, logged under ``logging.experiment: ablation``.
  Each model starts from its own base config (``configs/smallcnn.yaml`` /
  ``configs/resnet18.yaml``), so ResNet-18 always trains at 128 px (ADR 0001).
* **Matched pretraining control (6 runs):** ``resnet18`` with ``model.pretrained: false``,
  ``aug-on``, ``10%`` and ``100%``, seeds ``0-2``, logged under
  ``logging.experiment: ablation_control`` with ``logging.tag: scratch`` (H1b / H3a-ctrl).

A run counts as **done** when training finished with the planned settings and its validation
``metrics.json`` scores the current ``best.pt`` (see :func:`run_status`). Re-running the sweep
skips done runs, resumes or restarts interrupted ones, (re-)evaluates trained ones, and
records failures without stopping the remaining runs. ``-o`` overrides may not change design
settings (pretrained, input size, experiment/tag). The test split is only evaluated with
``eval_test=True``, which requires every planned run to be done first.
"""

import fnmatch
import json
import logging
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from landlens.config import Config, load_config
from landlens.evaluation import (
    METRICS_FILE,
    _sha256_file,
    default_eval_dir,
    evaluate_checkpoint,
)
from landlens.naming import ABLATION_SEEDS, iter_ablation_grid
from landlens.training import (
    BEST_CHECKPOINT,
    LAST_CHECKPOINT,
    SUMMARY_FILE,
    TrainingError,
    load_checkpoint,
    train,
)

logger = logging.getLogger(__name__)

GRID_EXPERIMENT = "ablation"
CONTROL_EXPERIMENT = "ablation_control"
CONTROL_TAG = "scratch"
CONTROL_FRACTIONS: tuple[float, ...] = (0.1, 1.0)
SWEEP_LOG = "sweep_log.jsonl"
VAL_SPLIT_SIZE = 4050
TRAIN_SPLIT_SIZE = 18900

# Images processed per second (training + validation) measured on CPU (i7-11800H, 16 threads)
# for the dry-run estimate; replaced by throughput measured from finished runs when available.
DEFAULT_THROUGHPUT: dict[str, float] = {"smallcnn": 310.0, "resnet18": 80.0}

Status = Literal["done", "evaluate", "resume", "restart", "new", "conflict"]

# Settings an -o override may change without altering the experiment design. train() still
# requires an identical config to resume, so keep them the same until a run has finished.
RUNTIME_KEYS: frozenset[str] = frozenset(
    {
        "train.device",
        "train.amp",
        "data.num_workers",
        "data.root",
        "logging.runs_dir",
        "logging.checkpoints_dir",
        "logging.log_every_n_steps",
    }
)
# Settings fixed by the design for each group; -o must not change them.
_DESIGN_KEYS = (
    "model.name",
    "model.pretrained",
    "data.image_size",
    "logging.experiment",
    "logging.tag",
)


class SweepError(RuntimeError):
    """Raised when the sweep plan is inconsistent."""


@dataclass(frozen=True)
class PlannedRun:
    """One run of the sweep: its config plus how it was derived."""

    group: Literal["grid", "control"]
    base_config: Path
    overrides: tuple[str, ...]
    config: Config

    @property
    def name(self) -> str:
        return f"{self.config.logging.experiment}/{self.config.run_name}"


def _fraction_text(fraction: float) -> str:
    return repr(float(fraction))


def _flat(cfg: Config) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        else:
            out[prefix] = value

    walk("", cfg.to_dict())
    return out


def design_differences(a: Config, b: Config) -> list[str]:
    """Config keys (outside ``RUNTIME_KEYS``) whose values differ between ``a`` and ``b``."""
    fa, fb = _flat(a), _flat(b)
    return sorted(
        k for k in fa.keys() | fb.keys() if k not in RUNTIME_KEYS and fa.get(k) != fb.get(k)
    )


def _make_run(
    group: Literal["grid", "control"], base: Path, design: tuple[str, ...], extra: Sequence[str]
) -> "PlannedRun":
    reference = load_config(base, design)
    overrides = (*design, *extra)
    cfg = load_config(base, overrides)
    flat_ref, flat_cfg = _flat(reference), _flat(cfg)
    changed = [k for k in _DESIGN_KEYS if flat_ref[k] != flat_cfg[k]]
    if changed or cfg.run_name != reference.run_name:
        raise SweepError(
            f"override(s) {list(extra)} change design setting(s) {changed or ['run name']} of "
            f"{reference.logging.experiment}/{reference.run_name}; -o may only change other "
            f"settings, e.g. {sorted(RUNTIME_KEYS)}"
        )
    return PlannedRun(group, base, overrides, cfg)


def build_plan(
    configs_dir: str | Path,
    *,
    include_control: bool = True,
    extra_overrides: Sequence[str] = (),
) -> list[PlannedRun]:
    """Return the 36 grid runs (and 6 control runs) in a deterministic order."""
    configs_dir = Path(configs_dir)
    plan: list[PlannedRun] = []
    for spec in iter_ablation_grid():
        base = configs_dir / f"{spec.model}.yaml"
        design = (
            f"seed={spec.seed}",
            f"augmentation.enabled={str(spec.augment).lower()}",
            f"data.train_fraction={_fraction_text(spec.data_fraction)}",
            f"logging.experiment={GRID_EXPERIMENT}",
        )
        run = _make_run("grid", base, design, extra_overrides)
        cfg = run.config
        if (
            cfg.run_name != spec.run_name
            or cfg.model.name != spec.model
            or cfg.model.pretrained is not (spec.model == "resnet18")
        ):
            raise SweepError(f"{base} does not produce the planned run {spec.run_name}")
        plan.append(run)
    if include_control:
        base = configs_dir / "resnet18.yaml"
        for fraction in CONTROL_FRACTIONS:
            for seed in ABLATION_SEEDS:
                design = (
                    f"seed={seed}",
                    "model.pretrained=false",
                    "augmentation.enabled=true",
                    f"data.train_fraction={_fraction_text(fraction)}",
                    f"logging.experiment={CONTROL_EXPERIMENT}",
                    f"logging.tag={CONTROL_TAG}",
                )
                plan.append(_make_run("control", base, design, extra_overrides))
    names = [run.name for run in plan]
    if len(set(names)) != len(names):
        raise SweepError("sweep plan has duplicate run names")
    return plan


def filter_plan(plan: Iterable[PlannedRun], patterns: Sequence[str]) -> list[PlannedRun]:
    """Keep runs whose ``experiment/run_name`` matches any glob pattern (all if none given)."""
    runs = list(plan)
    if not patterns:
        return runs
    return [r for r in runs if any(fnmatch.fnmatchcase(r.name, p) for p in patterns)]


def run_status(cfg: Config) -> tuple[Status, str]:
    """Classify a planned run from what is on disk; returns ``(status, reason)``.

    * ``new``: nothing on disk.
    * ``restart``: run/checkpoint directories exist but no ``last.pt`` (crashed in epoch 1).
    * ``resume``: unfinished ``last.pt``.
    * ``evaluate``: training finished but the validation ``metrics.json`` is missing or was
      produced from a different ``best.pt`` (stale).
    * ``done``: finished, and ``metrics.json`` scores the current ``best.pt``.
    * ``conflict``: the checkpoint was trained with a different design than planned (e.g. a
      smoke run written to the same directories); reported, never overwritten automatically.
    """
    last_path = cfg.checkpoint_dir / LAST_CHECKPOINT
    if not last_path.is_file():
        if cfg.run_dir.exists() or cfg.checkpoint_dir.exists():
            return "restart", "run started but has no last.pt"
        return "new", ""
    try:
        last = load_checkpoint(last_path)
        trained = Config.from_dict(last["config"])
    except Exception as exc:  # unreadable last.pt: surface it instead of guessing
        return "conflict", f"unreadable {LAST_CHECKPOINT}: {exc}"
    diff = design_differences(trained, cfg)
    if diff:
        return "conflict", f"checkpoint trained with different settings: {diff}"
    if not last.get("finished"):
        return "resume", ""
    metrics_path = default_eval_dir(cfg, "val") / METRICS_FILE
    if not metrics_path.is_file():
        return "evaluate", "no validation metrics.json"
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    best = cfg.checkpoint_dir / BEST_CHECKPOINT
    if not best.is_file() or report["checkpoint"].get("sha256") != _sha256_file(best):
        return "evaluate", "metrics.json is stale for the current best.pt"
    return "done", ""


def measured_throughput(plan: Iterable[PlannedRun]) -> dict[str, float]:
    """Images/second (train + val) per model, from ``summary.json`` of finished runs."""
    images: dict[str, float] = {}
    seconds: dict[str, float] = {}
    for run in plan:
        path = run.config.run_dir / SUMMARY_FILE
        if not path.is_file():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        sizes = summary["data"]["sizes"]
        n = summary["epochs_completed"] * (sizes["train"] + sizes["val"])
        model = run.config.model.name
        images[model] = images.get(model, 0.0) + n
        seconds[model] = seconds.get(model, 0.0) + summary["total_seconds"]
    return {m: images[m] / seconds[m] for m in images if seconds[m] > 0}


def estimate_seconds(cfg: Config, throughput: Mapping[str, float]) -> float:
    """Upper-bound training time (all epochs, no early stop) for one run."""
    train_size = round(TRAIN_SPLIT_SIZE * cfg.data.train_fraction)
    images = cfg.train.epochs * (train_size + VAL_SPLIT_SIZE)
    return images / throughput[cfg.model.name]


@dataclass(frozen=True)
class RunOutcome:
    name: str
    status_before: Status
    result: Literal["skipped", "completed", "failed", "busy"]
    seconds: float
    val_macro_f1: float | None = None
    error: str | None = None


def _log_outcome(log_path: Path, outcome: RunOutcome) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {**outcome.__dict__, "time_utc": datetime.now(UTC).isoformat()}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def run_sweep(
    plan: Sequence[PlannedRun],
    *,
    eval_test: bool = False,
    stop_on_error: bool = False,
    split_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    progress: Callable[[str], None] = logger.info,
) -> list[RunOutcome]:
    """Train and evaluate every run that is not done; return one outcome per run.

    With ``eval_test=True`` every planned run must already be done (frozen); the held-out test
    split is then evaluated for runs that lack a test ``metrics.json``. A run being trained by
    another process (run lock held) is reported as ``busy`` and skipped.
    """
    if eval_test:
        unfinished = [r.name for r in plan if run_status(r.config)[0] != "done"]
        if unfinished:
            raise SweepError(
                f"--eval-test requires every planned run to be finished and validated first; "
                f"{len(unfinished)} are not (e.g. {unfinished[:3]})"
            )
    outcomes: list[RunOutcome] = []
    for i, run in enumerate(plan, start=1):
        cfg = run.config
        status, reason = run_status(cfg)
        prefix = f"[{i}/{len(plan)}] {run.name}"
        log_path = Path(cfg.logging.runs_dir) / SWEEP_LOG
        best = cfg.checkpoint_dir / BEST_CHECKPOINT
        test_metrics = default_eval_dir(cfg, "test") / METRICS_FILE
        if status == "done" and (not eval_test or test_metrics.is_file()):
            progress(f"{prefix}: done, skipping")
            outcomes.append(RunOutcome(run.name, status, "skipped", 0.0))
            continue
        started = time.perf_counter()
        try:
            if status == "conflict":
                raise SweepError(
                    f"{reason}; inspect or delete {cfg.checkpoint_dir} and {cfg.run_dir}"
                )
            if status in ("new", "restart", "resume"):
                verb = {"new": "training", "restart": "restarting", "resume": "resuming"}[status]
                progress(f"{prefix}: {verb}")
                train(
                    cfg,
                    resume=status == "resume",
                    overwrite=status == "restart",
                    split_path=split_path,
                    stats_path=stats_path,
                )
            if status != "done":
                val = evaluate_checkpoint(
                    best, split="val", overwrite=True, split_path=split_path, stats_path=stats_path
                )
                val_f1 = val.metrics.macro_f1
            else:
                report = json.loads(
                    (default_eval_dir(cfg, "val") / METRICS_FILE).read_text(encoding="utf-8")
                )
                val_f1 = report["metrics"]["macro_f1"]
            if eval_test:
                evaluate_checkpoint(
                    best, split="test", overwrite=True, split_path=split_path, stats_path=stats_path
                )
        except TrainingError as exc:
            if "locked" in str(exc):
                progress(f"{prefix}: busy (another process is training it), skipping")
                outcomes.append(RunOutcome(run.name, status, "busy", 0.0, error=str(exc)))
                continue
            failure: Exception = exc
        except Exception as exc:
            failure = exc
        else:
            outcome = RunOutcome(
                run.name, status, "completed", time.perf_counter() - started, val_macro_f1=val_f1
            )
            progress(f"{prefix}: val macro F1 {val_f1:.4f} ({outcome.seconds:.0f}s)")
            outcomes.append(outcome)
            _log_outcome(log_path, outcome)
            continue
        outcome = RunOutcome(
            run.name,
            status,
            "failed",
            time.perf_counter() - started,
            error=f"{type(failure).__name__}: {failure}",
        )
        progress(f"{prefix}: FAILED {outcome.error}")
        logger.debug("%s", traceback.format_exc())
        outcomes.append(outcome)
        _log_outcome(log_path, outcome)
        if stop_on_error:
            raise failure
    return outcomes


def describe_plan(
    plan: Sequence[PlannedRun], throughput: Mapping[str, float] | None = None
) -> tuple[list[dict[str, Any]], float, dict[str, str]]:
    """Rows for a dry-run table, the total estimated seconds of unfinished runs, and sources."""
    measured = measured_throughput(plan)
    rates: dict[str, float] = {**DEFAULT_THROUGHPUT, **(throughput or {}), **measured}
    sources = {
        m: "measured"
        if m in measured
        else ("given" if throughput and m in throughput else "default CPU")
        for m in {run.config.model.name for run in plan}
    }
    rows, total = [], 0.0
    for run in plan:
        cfg = run.config
        status, reason = run_status(cfg)
        est = 0.0 if status in ("done", "evaluate", "conflict") else estimate_seconds(cfg, rates)
        total += est
        rows.append(
            {
                "name": run.name,
                "group": run.group,
                "status": status,
                "reason": reason,
                "image_size": cfg.data.image_size,
                "epochs": cfg.train.epochs,
                "estimate_seconds": est,
            }
        )
    return rows, total, sources
