"""TensorBoard experiment logging, hparams summaries, and run metadata."""

import contextlib
import json
import os
import platform
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torchvision
import yaml
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams as hparams_summary

import landlens
from landlens.config import Config, load_config, save_config

if TYPE_CHECKING:
    import matplotlib.figure

# Standard scalar tags shared across training and evaluation scripts.
TAG_TRAIN_LOSS = "train/loss"
TAG_TRAIN_ACC = "train/acc"
TAG_TRAIN_MACRO_F1 = "train/macro_f1"
TAG_VAL_LOSS = "val/loss"
TAG_VAL_ACC = "val/acc"
TAG_VAL_MACRO_F1 = "val/macro_f1"
TAG_VAL_ECE = "val/ece"
TAG_TEST_LOSS = "test/loss"
TAG_TEST_ACC = "test/acc"
TAG_TEST_MACRO_F1 = "test/macro_f1"
TAG_TEST_ECE = "test/ece"
TAG_LR = "lr"

HPARAM_METRIC_PREFIX = "hparam/"

DEFAULT_DISCRETE_DOMAINS: dict[str, list[Any]] = {
    "model.name": ["smallcnn", "resnet18"],
    "augmentation.enabled": [False, True],
    "data.train_fraction": [0.1, 0.5, 1.0],
}


def flatten_dict(
    d: Mapping[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """Flatten nested mappings into dotted keys."""
    items: dict[str, Any] = {}
    for key, value in d.items():
        full_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
        if isinstance(value, Mapping):
            items.update(flatten_dict(value, full_key, sep=sep))
        else:
            items[full_key] = value
    return items


def to_hparam_value(v: Any) -> bool | int | float | str:
    """Coerce an arbitrary value to a TensorBoard HParams scalar type."""
    if isinstance(v, bool):
        return v
    if isinstance(v, int | float | str):
        return v
    if v is None:
        return "None"
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, list | tuple):
        return json.dumps(list(v))
    return str(v)


def config_to_hparams(cfg: Config | Mapping[str, Any]) -> dict[str, bool | int | float | str]:
    """Flatten a ``Config`` or mapping into TensorBoard-compatible hparam values."""
    raw = cfg.to_dict() if isinstance(cfg, Config) else dict(cfg)
    return {k: to_hparam_value(v) for k, v in flatten_dict(raw).items()}


def _run_git(args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def collect_run_metadata() -> dict[str, Any]:
    """Collect software, hardware, and git provenance metadata for a run."""
    cuda_available = bool(torch.cuda.is_available())
    git_commit = _run_git(["rev-parse", "HEAD"])
    git_status = _run_git(["status", "--porcelain"])
    git_dirty: bool | None = None if git_status is None else bool(git_status)

    return {
        "landlens_version": landlens.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "created_utc": datetime.now(UTC).isoformat(),
    }


def write_run_metadata(path: str | Path) -> dict[str, Any]:
    """Collect run metadata and write it as UTF-8 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = collect_run_metadata()
    out_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _acquire_run_lock(lock_path: Path) -> int:
    """Acquire a non-blocking exclusive OS file lock; raise FileExistsError if held."""
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise FileExistsError(
            f"Run directory is currently locked by an active logger: {lock_path.parent}"
        ) from exc
    return fd


def _release_run_lock(fd: int | None) -> None:
    """Release an acquired OS run lock (keep lockfile inode intact for POSIX flock safety)."""
    if fd is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            with contextlib.suppress(OSError):
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class ExperimentLogger:
    """Thin wrapper over ``SummaryWriter`` keeping scalars, hparams, and artifacts in one dir."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        overwrite: bool = False,
        resume: bool = False,
        purge_step: int | None = None,
        flush_secs: int = 30,
    ) -> None:
        """Claim ``run_dir`` (new by default) under an exclusive OS file lock.

        With ``resume=True`` the existing run directory is reopened instead, and TensorBoard
        discards events at ``step >= purge_step`` (e.g. logged after the checkpoint being
        resumed). A resumed directory is never deleted on failure.
        """
        if overwrite and resume:
            raise ValueError("overwrite and resume are mutually exclusive")
        if purge_step is not None and not resume:
            raise ValueError("purge_step requires resume=True")
        target = Path(run_dir)
        if target == target.parent:
            raise ValueError(f"Refusing to use filesystem root as run_dir: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)

        self._lock_path: Path = target.parent / f".{target.name}.lock"
        self._lock_fd: int | None = _acquire_run_lock(self._lock_path)
        self._owns_dir: bool = False
        self.run_dir: Path = target
        self.config: Config | None = None
        self._closed: bool = False

        if resume:
            try:
                if not target.is_dir():
                    raise FileNotFoundError(f"Cannot resume: run directory not found: {target}")
                self.writer = SummaryWriter(
                    log_dir=str(target), flush_secs=flush_secs, purge_step=purge_step
                )
            except Exception:
                _release_run_lock(self._lock_fd)
                self._lock_fd = None
                self._closed = True
                raise
            return

        try:
            if overwrite and target.exists():
                if not target.is_dir():
                    raise FileExistsError(f"Run path exists and is not a directory: {target}")
                stale = target.with_name(f".{target.name}.replacing-{uuid.uuid4().hex}")
                try:
                    target.rename(stale)
                except FileNotFoundError:
                    pass
                else:
                    shutil.rmtree(stale, ignore_errors=True)

            # Claim the run directory atomically while holding the exclusive run lock.
            try:
                target.mkdir(exist_ok=False)
            except FileExistsError as exc:
                raise FileExistsError(f"Run directory already exists: {target}") from exc

            self._owns_dir = True
            self.writer: SummaryWriter = SummaryWriter(log_dir=str(target), flush_secs=flush_secs)
        except Exception:
            if self._owns_dir:
                shutil.rmtree(target, ignore_errors=True)
                self._owns_dir = False
            _release_run_lock(self._lock_fd)
            self._lock_fd = None
            self._closed = True
            raise

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        *,
        overwrite: bool = False,
        resume: bool = False,
        purge_step: int | None = None,
        flush_secs: int = 30,
    ) -> "ExperimentLogger":
        """Create a logger at ``cfg.run_dir``, saving ``config.yaml`` and ``meta.json``.

        With ``resume=True`` the existing run is reopened; its saved ``config.yaml`` must
        equal ``cfg`` (``ValueError`` otherwise) and is left unchanged.
        """
        if resume:
            logger = cls(cfg.run_dir, resume=True, purge_step=purge_step, flush_secs=flush_secs)
            try:
                saved = load_config(logger.run_dir / "config.yaml")
                if saved != cfg:
                    raise ValueError(
                        f"Cannot resume {logger.run_dir}: config.yaml differs from the "
                        "requested config"
                    )
                logger.config = cfg
            except Exception:
                logger.close()
                raise
            return logger

        logger = cls(cfg.run_dir, overwrite=overwrite, flush_secs=flush_secs)
        try:
            logger.config = cfg
            save_config(cfg, logger.run_dir / "config.yaml")
            write_run_metadata(logger.run_dir / "meta.json")
            yaml_text = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
            logger.log_text("config", f"```yaml\n{yaml_text}```", step=0)
        except Exception:
            try:
                logger._close_writer_only()
            finally:
                if logger._owns_dir:
                    shutil.rmtree(logger.run_dir, ignore_errors=True)
                    logger._owns_dir = False
                _release_run_lock(logger._lock_fd)
                logger._lock_fd = None
                logger._closed = True
            raise
        return logger

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, float(value), global_step=step)

    def log_scalars(
        self,
        values: Mapping[str, float],
        step: int,
        prefix: str = "",
    ) -> None:
        for key, value in values.items():
            self.writer.add_scalar(f"{prefix}{key}", float(value), global_step=step)

    def log_text(self, tag: str, text: str, step: int = 0) -> None:
        self.writer.add_text(tag, text, global_step=step)

    def log_figure(
        self,
        tag: str,
        figure: "matplotlib.figure.Figure",
        step: int,
        close: bool = True,
    ) -> None:
        self.writer.add_figure(tag, figure, global_step=step, close=close)

    def log_hparams(
        self,
        hparams: Config | Mapping[str, Any],
        metrics: Mapping[str, float],
        *,
        discrete_domains: Mapping[str, Sequence[Any]] | None = None,
    ) -> None:
        """Write TensorBoard HParams summaries directly into this run's event file."""
        if not metrics:
            raise ValueError("metrics must contain at least one value")
        flat = config_to_hparams(hparams)
        metric_dict = {
            (k if k.startswith(HPARAM_METRIC_PREFIX) else HPARAM_METRIC_PREFIX + k): float(v)
            for k, v in metrics.items()
        }
        source = DEFAULT_DISCRETE_DOMAINS if discrete_domains is None else discrete_domains
        # Only attach discrete domains when the logged value matches both type and allowed set;
        # out-of-grid values (e.g. an exploratory train_fraction) fall back to continuous display.
        domains = {
            k: list(v)
            for k, v in source.items()
            if k in flat and all(type(d) is type(flat[k]) for d in v) and flat[k] in v
        }
        exp, ssi, sei = hparams_summary(flat, metric_dict, domains or None)
        # Write into THIS run's event file. SummaryWriter.add_hparams() would instead create a
        # `<time.time()>/` subdirectory that TensorBoard shows as a separate run.
        # `_get_file_writer()` is a private SummaryWriter method, stable across torch 2.x (pinned).
        file_writer = self.writer._get_file_writer()
        for summary in (exp, ssi, sei):
            file_writer.add_summary(summary)
        for tag, value in metric_dict.items():
            self.writer.add_scalar(tag, value)
        self.writer.flush()

    def flush(self) -> None:
        self.writer.flush()

    def _close_writer_only(self) -> None:
        if not self._closed:
            self.writer.close()

    def close(self) -> None:
        if not self._closed:
            try:
                self.writer.close()
            finally:
                _release_run_lock(self._lock_fd)
                self._lock_fd = None
                self._closed = True

    def __enter__(self) -> "ExperimentLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
