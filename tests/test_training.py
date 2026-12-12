"""Tests for landlens.training and scripts/train.py on a tiny synthetic EuroSAT tree (CPU)."""

import dataclasses
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import landlens.training as training
from landlens.config import Config, OptimizerConfig, load_config
from landlens.data.eurosat import CLASS_NAMES
from landlens.data.splits import build_split_spec, default_image_dir, save_split_spec, scan_manifest
from landlens.data.stats import compute_train_stats, save_stats
from landlens.tracking import ExperimentLogger
from landlens.training import (
    BEST_CHECKPOINT,
    HISTORY_FILE,
    LAST_CHECKPOINT,
    SUMMARY_FILE,
    TrainingError,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    lr_factor,
    model_from_checkpoint,
    resolve_device,
    run_epoch,
    train,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """10 classes x 20 tiles of class-specific colour + asymmetric block (140/30/30 split)."""
    root = tmp_path_factory.mktemp("eurosat")
    data_root = root / "data"
    img_dir = default_image_dir(data_root)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True)
        for i in range(20):
            arr = np.empty((64, 64, 3), dtype=np.uint8)
            arr[...] = (
                (25 * cls_idx + 20 + i) % 230,
                (40 * cls_idx + 50) % 230,
                (60 * cls_idx) % 230,
            )
            arr[:16, :12, :] = 250
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"{cls_name}_{i:04d}.jpg", quality=95)
    manifest = scan_manifest(img_dir)
    spec = build_split_spec(manifest, seed=42)
    split_path = root / "split.json"
    save_split_spec(spec, split_path)
    stats_path = root / "stats.json"
    save_stats(
        compute_train_stats(spec, manifest, img_dir, split_file=split_path.as_posix()), stats_path
    )
    return data_root, split_path, stats_path


def _cfg(data_root: Path, out: Path, *overrides: str) -> Config:
    return load_config(
        REPO_ROOT / "configs" / "smoke.yaml",
        overrides=[
            f"data.root={data_root.as_posix()}",
            f"logging.runs_dir={(out / 'runs').as_posix()}",
            f"logging.checkpoints_dir={(out / 'ckpt').as_posix()}",
            "train.epochs=3",
            "train.batch_size=32",
            "train.scheduler=cosine",
            *overrides,
        ],
    )


def _train(cfg: Config, data: tuple[Path, Path, Path], **kwargs: object) -> training.TrainResult:
    _, split_path, stats_path = data
    return train(cfg, split_path=split_path, stats_path=stats_path, **kwargs)  # type: ignore[arg-type]


def _history(cfg: Config) -> list[dict]:
    lines = (cfg.run_dir / HISTORY_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# ------------------------------------------------------------------------- building blocks


def test_lr_factor_schedules() -> None:
    none = [lr_factor(e, epochs=5, warmup_epochs=2, scheduler="none") for e in range(5)]
    assert none == pytest.approx([1 / 3, 2 / 3, 1.0, 1.0, 1.0])
    cosine = [lr_factor(e, epochs=4, warmup_epochs=0, scheduler="cosine") for e in range(4)]
    assert cosine == pytest.approx(
        [1.0, 0.5 * (1 + math.cos(math.pi / 4)), 0.5, 0.5 * (1 + math.cos(3 * math.pi / 4))]
    )
    assert min(cosine) > 0
    step = [lr_factor(e, epochs=8, warmup_epochs=0, scheduler="step") for e in range(8)]
    assert step == pytest.approx([1, 1, 0.1, 0.1, 0.01, 0.01, 0.001, 0.001])
    with pytest.raises(TrainingError, match="scheduler"):
        lr_factor(0, epochs=2, warmup_epochs=0, scheduler="linear")


def test_scheduler_applies_lr_factor_per_epoch() -> None:
    cfg = Config().with_overrides("train.epochs=4", "train.warmup_epochs=1", "optimizer.lr=0.5")
    opt = build_optimizer([torch.nn.Parameter(torch.zeros(1))], cfg.optimizer)
    sched = build_scheduler(opt, cfg)
    seen = []
    for _ in range(4):
        seen.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    expected = [0.5 * lr_factor(e, epochs=4, warmup_epochs=1, scheduler="cosine") for e in range(4)]
    assert seen == pytest.approx(expected)


@pytest.mark.parametrize(
    ("name", "cls"),
    [("adamw", torch.optim.AdamW), ("adam", torch.optim.Adam), ("sgd", torch.optim.SGD)],
)
def test_build_optimizer_uses_config(name: str, cls: type) -> None:
    cfg = OptimizerConfig(name=name, lr=0.01, weight_decay=0.02, momentum=0.8, betas=(0.8, 0.9))
    opt = build_optimizer([torch.nn.Parameter(torch.zeros(1))], cfg)
    group = opt.param_groups[0]
    assert type(opt) is cls
    assert (group["lr"], group["weight_decay"]) == (0.01, 0.02)
    if name == "sgd":
        assert group["momentum"] == 0.8
    else:
        assert group["betas"] == (0.8, 0.9)


def test_build_optimizer_rejects_unknown_name() -> None:
    with pytest.raises(TrainingError, match="optimizer"):
        build_optimizer([torch.nn.Parameter(torch.zeros(1))], SimpleNamespace(name="rmsprop"))  # type: ignore[arg-type]


def test_resolve_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(TrainingError, match="CUDA is not available"):
        resolve_device("cuda:0")


# ------------------------------------------------------------------------- end-to-end


def test_train_writes_logs_history_and_loadable_checkpoints(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[dict] = []
    real_build = training.build_dataloaders

    def spy(cfg: Config, **kwargs: object):
        loaders = real_build(cfg, **kwargs)
        built.append({"kwargs": kwargs, "test": loaders.test})
        return loaders

    monkeypatch.setattr(training, "build_dataloaders", spy)
    cfg = _cfg(synthetic_data[0], tmp_path)

    result = _train(cfg, synthetic_data)

    # The held-out test split is never built by the trainer.
    assert built[0]["test"] is None
    assert "include_test" not in built[0]["kwargs"]

    history = _history(cfg)
    assert [row["epoch"] for row in history] == [1, 2, 3]
    # LR is stepped once per epoch along the configured schedule.
    expected_lr = [
        cfg.optimizer.lr * lr_factor(e, epochs=3, warmup_epochs=0, scheduler="cosine")
        for e in range(3)
    ]
    assert [row["lr"] for row in history] == pytest.approx(expected_lr)
    f1s = [row["val_macro_f1"] for row in history]
    assert result.best_epoch == f1s.index(max(f1s)) + 1
    assert result.best_val_macro_f1 == max(f1s)
    assert (result.epochs_completed, result.stopped_early) == (3, False)
    assert history[-1]["global_step"] == result.global_step == 3 * math.ceil(140 / 32)
    assert {"config.yaml", "meta.json", HISTORY_FILE, SUMMARY_FILE} <= {
        p.name for p in cfg.run_dir.iterdir()
    }
    assert any(p.name.startswith("events.out.tfevents") for p in cfg.run_dir.iterdir())

    summary = json.loads((cfg.run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["best_epoch"] == result.best_epoch
    assert summary["best_val_metrics"]["macro_f1"] == result.best_val_macro_f1
    assert summary["data"]["sizes"] == {"train": 140, "val": 30}

    best = load_checkpoint(result.best_checkpoint)
    assert best["kind"] == "best"
    assert best["epoch"] == result.best_epoch
    assert best["class_names"] == list(CLASS_NAMES)
    assert best["normalization"]["source"] == "train_stats"
    assert best["image_size"] == 64
    assert "git_commit" in best["metadata"]
    assert Config.from_dict(best["config"]) == cfg

    # Reloading best.pt reproduces the recorded validation macro F1 exactly.
    model, loaded_cfg = model_from_checkpoint(best)
    loaders = real_build(loaded_cfg, split_path=synthetic_data[1], stats_path=synthetic_data[2])
    out = run_epoch(
        model,
        loaders.val,
        device=torch.device("cpu"),
        class_names=loaders.class_names,
        loss_fn=torch.nn.CrossEntropyLoss(),
    )
    assert out.metrics.macro_f1 == pytest.approx(result.best_val_macro_f1, abs=1e-12)


def test_early_stopping_and_ties_keep_earlier_epoch(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = iter([0.5, 0.6, 0.6, 0.55, 0.9, 0.9])
    real = training.run_epoch

    def fake(*args: object, **kwargs: object) -> training.EpochResult:
        out = real(*args, **kwargs)
        if kwargs.get("optimizer") is None:
            metrics = dataclasses.replace(out.metrics, macro_f1=next(scripted))
            return dataclasses.replace(out, metrics=metrics)
        return out

    monkeypatch.setattr(training, "run_epoch", fake)
    cfg = _cfg(synthetic_data[0], tmp_path, "train.epochs=6", "train.early_stopping_patience=2")

    result = _train(cfg, synthetic_data)

    assert (result.best_epoch, result.best_val_macro_f1) == (2, 0.6)
    assert (result.epochs_completed, result.stopped_early) == (4, True)
    assert [row["best"] for row in _history(cfg)] == [True, True, False, False]
    assert load_checkpoint(result.best_checkpoint)["epoch"] == 2


def test_resume_after_crash_reproduces_uninterrupted_run(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    straight = _cfg(synthetic_data[0], tmp_path, "logging.tag=a")
    _train(straight, synthetic_data)

    crashy = _cfg(synthetic_data[0], tmp_path, "logging.tag=b")
    real = training.run_epoch
    calls = {"train": 0}

    def crash_in_epoch_3(*args: object, **kwargs: object) -> training.EpochResult:
        if kwargs.get("optimizer") is not None:
            calls["train"] += 1
            if calls["train"] == 3:
                raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(training, "run_epoch", crash_in_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        _train(crashy, synthetic_data)
    assert load_checkpoint(crashy.checkpoint_dir / LAST_CHECKPOINT)["epoch"] == 2
    monkeypatch.setattr(training, "run_epoch", real)

    resumed = _train(crashy, synthetic_data, resume=True)

    a = load_checkpoint(straight.checkpoint_dir / LAST_CHECKPOINT)
    b = load_checkpoint(crashy.checkpoint_dir / LAST_CHECKPOINT)
    assert all(torch.equal(a["model_state"][k], b["model_state"][k]) for k in a["model_state"])
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(_history(crashy)) == strip(_history(straight))
    assert resumed.epochs_completed == 3


def test_run_guards_resume_overwrite_and_finished_runs(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(synthetic_data[0], tmp_path, "train.epochs=1")
    with pytest.raises(TrainingError, match="cannot resume"):
        _train(cfg, synthetic_data, resume=True)
    with pytest.raises(TrainingError, match="mutually exclusive"):
        _train(cfg, synthetic_data, resume=True, overwrite=True)

    first = _train(cfg, synthetic_data)
    with pytest.raises(TrainingError, match="already exists"):
        _train(cfg, synthetic_data)
    with pytest.raises(TrainingError, match="different config"):
        _train(cfg.with_overrides("optimizer.lr=0.5"), synthetic_data, resume=True)

    def must_not_train(*args: object, **kwargs: object) -> None:
        raise AssertionError("finished run should not train again")

    monkeypatch.setattr(training, "run_epoch", must_not_train)
    again = _train(cfg, synthetic_data, resume=True)
    assert dataclasses.asdict(again) == dataclasses.asdict(first)
    monkeypatch.undo()

    shutil.copy(cfg.checkpoint_dir / "best.pt", cfg.checkpoint_dir / LAST_CHECKPOINT)
    with pytest.raises(TrainingError, match="not a resumable checkpoint"):
        _train(cfg, synthetic_data, resume=True)

    second = _train(cfg, synthetic_data, overwrite=True)
    assert second.epochs_completed == 1
    assert len(_history(cfg)) == 1


def test_amp_request_on_cpu_warns_and_trains(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    cfg = _cfg(synthetic_data[0], tmp_path, "train.epochs=1", "train.amp=true")
    with pytest.warns(UserWarning, match="amp"):
        result = _train(cfg, synthetic_data)
    assert result.epochs_completed == 1


def test_load_checkpoint_rejects_missing_and_foreign_files(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt")
    foreign = tmp_path / "foreign.pt"
    torch.save({"weights": torch.zeros(1)}, foreign)
    with pytest.raises(TrainingError, match="schema_version"):
        load_checkpoint(foreign)


def _load_train_script():
    spec = importlib.util.spec_from_file_location(
        "train_script", REPO_ROOT / "scripts" / "train.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_train_script_runs_and_reports_errors(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_train_script()
    data_root, split_path, stats_path = synthetic_data
    args = [
        "--config",
        str(REPO_ROOT / "configs" / "smoke.yaml"),
        "-o",
        f"data.root={data_root.as_posix()}",
        "-o",
        f"logging.runs_dir={(tmp_path / 'runs').as_posix()}",
        "-o",
        f"logging.checkpoints_dir={(tmp_path / 'ckpt').as_posix()}",
        "--split-path",
        str(split_path),
        "--stats-path",
        str(stats_path),
    ]

    assert mod.main([*args, "--resume"]) == 2
    assert "TrainingError" in capsys.readouterr().err
    assert mod.main(args) == 0
    out = capsys.readouterr().out
    assert "# run_name: smallcnn_aug-on_frac-100_seed-0" in out
    assert "# best_epoch: 1" in out
    assert mod.main([*args, "-o", "nope=1"]) == 2
    assert "ConfigError" in capsys.readouterr().err


def _tb_scalars(run_dir: Path, tag: str) -> list[tuple[int, float]]:
    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    return [(e.step, e.value) for e in acc.Scalars(tag)]


def _crash_on_save(monkeypatch: pytest.MonkeyPatch, name: str, nth: int) -> None:
    """Make the ``nth`` atomic save of checkpoint ``name`` raise KeyboardInterrupt."""
    real = training._atomic_save
    calls = {"n": 0}

    def save(obj: dict, path: Path) -> None:
        if path.name == name:
            calls["n"] += 1
            if calls["n"] == nth:
                raise KeyboardInterrupt
        real(obj, path)

    monkeypatch.setattr(training, "_atomic_save", save)


def test_crash_after_logging_epoch_is_purged_on_resume(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    straight = _cfg(synthetic_data[0], tmp_path, "logging.tag=a")
    _train(straight, synthetic_data)

    crashy = _cfg(synthetic_data[0], tmp_path, "logging.tag=b")
    with monkeypatch.context() as m:
        _crash_on_save(m, LAST_CHECKPOINT, nth=3)  # epoch 3 logged to TB/history, not saved
        with pytest.raises(KeyboardInterrupt):
            _train(crashy, synthetic_data)
    assert len(_history(crashy)) == 3

    _train(crashy, synthetic_data, resume=True)

    for tag in ("train/loss_step", "val/macro_f1"):
        steps = [step for step, _ in _tb_scalars(crashy.run_dir, tag)]
        assert steps == sorted(set(steps)), tag  # no duplicated steps after the resume
        assert _tb_scalars(crashy.run_dir, tag) == pytest.approx(_tb_scalars(straight.run_dir, tag))
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(_history(crashy)) == strip(_history(straight))


def test_crash_between_last_and_best_save_rebuilds_best(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = iter([0.5, 0.9, 0.9, 0.95])  # epoch 2 is the best; epoch-2 rerun after resume
    real = training.run_epoch

    def fake(*args: object, **kwargs: object) -> training.EpochResult:
        out = real(*args, **kwargs)
        if kwargs.get("optimizer") is None:
            metrics = dataclasses.replace(out.metrics, macro_f1=next(scripted))
            return dataclasses.replace(out, metrics=metrics)
        return out

    monkeypatch.setattr(training, "run_epoch", fake)
    cfg = _cfg(synthetic_data[0], tmp_path)
    with monkeypatch.context() as m:
        _crash_on_save(m, BEST_CHECKPOINT, nth=2)  # last.pt(epoch 2) saved, best.pt still epoch 1
        with pytest.raises(KeyboardInterrupt):
            _train(cfg, synthetic_data)
    assert load_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT)["epoch"] == 1
    epoch2 = load_checkpoint(cfg.checkpoint_dir / LAST_CHECKPOINT)

    result = _train(cfg, synthetic_data, resume=True)

    best = load_checkpoint(result.best_checkpoint)
    assert (result.best_epoch, best["epoch"], best["kind"]) == (2, 2, "best")
    assert all(torch.equal(best["model_state"][k], v) for k, v in epoch2["model_state"].items())
    summary = json.loads((cfg.run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["best_val_metrics"]["macro_f1"] == best["val_metrics"]["macro_f1"]


def test_crash_before_summary_is_finished_by_resume_without_training(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(synthetic_data[0], tmp_path, "train.epochs=2")

    def boom(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(ExperimentLogger, "log_hparams", boom)
        with pytest.raises(KeyboardInterrupt):
            _train(cfg, synthetic_data)
    assert not (cfg.run_dir / SUMMARY_FILE).exists()
    assert load_checkpoint(cfg.checkpoint_dir / LAST_CHECKPOINT)["finished"] is False

    def must_not_train(*args: object, **kwargs: object) -> None:
        raise AssertionError("training was already complete")

    monkeypatch.setattr(training, "run_epoch", must_not_train)
    result = _train(cfg, synthetic_data, resume=True)

    assert result.epochs_completed == 2
    assert (cfg.run_dir / SUMMARY_FILE).is_file()
    assert load_checkpoint(cfg.checkpoint_dir / LAST_CHECKPOINT)["finished"] is True


def test_overwrite_and_resume_respect_the_run_lock(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    cfg = _cfg(synthetic_data[0], tmp_path, "train.epochs=1")
    _train(cfg, synthetic_data)
    before = sorted(p.name for p in cfg.checkpoint_dir.iterdir())

    # Another process holds the run while --overwrite is attempted.
    with ExperimentLogger(cfg.run_dir, resume=True), pytest.raises(TrainingError, match="locked"):
        _train(cfg, synthetic_data, overwrite=True)
    assert sorted(p.name for p in cfg.checkpoint_dir.iterdir()) == before

    shutil.rmtree(cfg.run_dir)
    unfinished = load_checkpoint(cfg.checkpoint_dir / LAST_CHECKPOINT)
    torch.save({**unfinished, "finished": False}, cfg.checkpoint_dir / LAST_CHECKPOINT)
    with pytest.raises(TrainingError, match="Cannot resume"):
        _train(cfg, synthetic_data, resume=True)


def test_validation_loss_ignores_label_smoothing(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    cfg = _cfg(synthetic_data[0], tmp_path, "train.epochs=1", "train.label_smoothing=0.3")
    _train(cfg, synthetic_data)

    model, _ = model_from_checkpoint(load_checkpoint(cfg.checkpoint_dir / LAST_CHECKPOINT))
    loaders = training.build_dataloaders(
        cfg, split_path=synthetic_data[1], stats_path=synthetic_data[2]
    )
    out = run_epoch(
        model,
        loaders.val,
        device=torch.device("cpu"),
        class_names=loaders.class_names,
        loss_fn=torch.nn.CrossEntropyLoss(),
    )
    assert _history(cfg)[0]["val_loss"] == pytest.approx(out.loss, rel=1e-6)
