import json
from pathlib import Path

import matplotlib
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.plugins.hparams import plugin_data_pb2

from landlens.config import Config, load_config
from landlens.tracking import (
    ExperimentLogger,
    config_to_hparams,
    flatten_dict,
    to_hparam_value,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def test_flatten_dict() -> None:
    assert flatten_dict({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {
        "a.b": 1,
        "a.c.d": 2,
        "e": 3,
    }


def test_to_hparam_value() -> None:
    assert to_hparam_value(None) == "None"
    assert to_hparam_value((0.9, 0.999)) == "[0.9, 0.999]"
    assert to_hparam_value(Path("x")) == "x"

    val_bool = to_hparam_value(True)
    val_int = to_hparam_value(42)
    val_float = to_hparam_value(0.5)
    val_str = to_hparam_value("resnet18")
    assert type(val_bool) is bool
    assert type(val_int) is int
    assert type(val_float) is float
    assert type(val_str) is str


def test_config_to_hparams() -> None:
    flat = config_to_hparams(Config())
    assert all(isinstance(v, bool | int | float | str) for v in flat.values())
    assert flat["model.name"] == "resnet18"
    assert flat["optimizer.lr"] == pytest.approx(1e-3)
    assert flat["data.split_ratios"] == "[0.7, 0.15, 0.15]"


def test_logger_from_config_writes_files_and_events(tmp_path: Path) -> None:
    cfg = Config().with_overrides(
        f"logging.runs_dir={tmp_path.as_posix()}/runs",
        "logging.experiment=test",
    )
    with ExperimentLogger.from_config(cfg) as lg:
        lg.log_scalar("train/loss", 1.0, 0)
        lg.log_scalars({"loss": 0.5}, 1, prefix="val/")
        lg.log_hparams(cfg, {"val_macro_f1": 0.9})
        run_dir = lg.run_dir

    assert run_dir == tmp_path / "runs" / "test" / cfg.run_name
    assert (run_dir / "config.yaml").is_file()
    assert load_config(run_dir / "config.yaml") == cfg

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert "torch" in meta
    assert "git_commit" in meta

    events = list(run_dir.glob("events.out.tfevents.*"))
    assert events
    subdirs = [p for p in run_dir.iterdir() if p.is_dir()]
    assert subdirs == []

    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    scalar_tags = set(ea.Tags()["scalars"])
    assert {"train/loss", "val/loss", "hparam/val_macro_f1"} <= scalar_tags

    content = ea.PluginTagToContent("hparams")
    assert {
        "_hparams_/experiment",
        "_hparams_/session_start_info",
        "_hparams_/session_end_info",
    } <= set(content.keys())

    start_info = plugin_data_pb2.HParamsPluginData.FromString(
        content["_hparams_/session_start_info"]
    ).session_start_info
    assert start_info.hparams["model.name"].string_value == "resnet18"
    assert start_info.hparams["optimizer.lr"].number_value == pytest.approx(1e-3)


def test_logger_refuses_existing_nonempty_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "existing_run"
    run_dir.mkdir()
    stray = run_dir / "stray.txt"
    stray.write_text("hi", encoding="utf-8")

    with pytest.raises(FileExistsError):
        ExperimentLogger(run_dir)

    with ExperimentLogger(run_dir, overwrite=True) as lg:
        lg.log_scalar("train/loss", 0.5, 0)
    assert not stray.exists()


def test_log_hparams_requires_metrics(tmp_path: Path) -> None:
    with (
        ExperimentLogger(tmp_path / "empty_metrics") as lg,
        pytest.raises(ValueError, match="at least one value"),
    ):
        lg.log_hparams(Config(), {})


def test_log_figure(tmp_path: Path) -> None:
    run_dir = tmp_path / "fig_run"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    with ExperimentLogger(run_dir) as lg:
        lg.log_figure("plots/sample", fig, step=0)

    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    assert "plots/sample" in ea.Tags()["images"]


def test_close_is_idempotent(tmp_path: Path) -> None:
    lg = ExperimentLogger(tmp_path / "idempotent")
    lg.close()
    lg.close()


def test_competing_loggers_cannot_claim_same_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "race_run"
    with ExperimentLogger(run_dir) as first:
        first.log_scalar("train/loss", 0.5, 0)
        with pytest.raises(FileExistsError):
            ExperimentLogger(run_dir)
        with pytest.raises(FileExistsError, match="locked by an active logger"):
            ExperimentLogger(run_dir, overwrite=True)

    # Once the first logger closes, overwrite=True succeeds cleanly.
    with ExperimentLogger(run_dir, overwrite=True) as second:
        second.log_scalar("train/loss", 0.2, 0)


def test_from_config_cleans_up_even_if_close_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Config().with_overrides(
        f"logging.runs_dir={tmp_path.as_posix()}/runs",
        "logging.experiment=closefail",
    )

    def _boom_meta(_path: str | Path) -> dict:
        raise OSError("meta boom")

    def _boom_close(self: ExperimentLogger) -> None:
        self.writer.close()
        raise RuntimeError("close boom")

    monkeypatch.setattr("landlens.tracking.write_run_metadata", _boom_meta)
    monkeypatch.setattr(ExperimentLogger, "_close_writer_only", _boom_close)
    with pytest.raises(RuntimeError, match="close boom"):
        ExperimentLogger.from_config(cfg)

    assert not cfg.run_dir.exists()
    monkeypatch.undo()
    with ExperimentLogger.from_config(cfg) as lg:
        lg.log_scalar("train/loss", 0.1, 0)
    assert (cfg.run_dir / "meta.json").is_file()


def test_existing_empty_dir_refused_without_overwrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "empty_existing"
    run_dir.mkdir()
    with pytest.raises(FileExistsError):
        ExperimentLogger(run_dir)


def test_from_config_failure_cleans_up_partial_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Config().with_overrides(
        f"logging.runs_dir={tmp_path.as_posix()}/runs",
        "logging.experiment=retry",
    )

    def _boom(_path: str | Path) -> dict:
        raise OSError("simulated metadata write failure")

    monkeypatch.setattr("landlens.tracking.write_run_metadata", _boom)
    with pytest.raises(OSError, match="simulated metadata write failure"):
        ExperimentLogger.from_config(cfg)

    assert not cfg.run_dir.exists()

    # After the transient failure clears, a normal retry (without overwrite=True) succeeds.
    monkeypatch.undo()
    with ExperimentLogger.from_config(cfg) as lg:
        lg.log_scalar("train/loss", 1.0, 0)
    assert (cfg.run_dir / "meta.json").is_file()


def _scalar_steps(run_dir: Path, tag: str) -> dict[int, float]:
    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    return {e.step: e.value for e in acc.Scalars(tag)}


def test_resume_reopens_run_and_purges_events_after_checkpoint(tmp_path: Path) -> None:
    cfg = Config.from_dict({"logging": {"runs_dir": str(tmp_path / "runs")}})
    with ExperimentLogger.from_config(cfg) as logger:
        for step in range(1, 6):
            logger.log_scalar("train/loss", float(step), step)
    config_before = (cfg.run_dir / "config.yaml").read_text(encoding="utf-8")

    with ExperimentLogger.from_config(cfg, resume=True, purge_step=3) as logger:
        logger.log_scalar("train/loss", 30.0, 3)
        logger.log_scalar("train/loss", 40.0, 4)

    assert _scalar_steps(cfg.run_dir, "train/loss") == {1: 1.0, 2: 2.0, 3: 30.0, 4: 40.0}
    assert (cfg.run_dir / "config.yaml").read_text(encoding="utf-8") == config_before


def test_resume_rejects_bad_requests_and_releases_lock(tmp_path: Path) -> None:
    cfg = Config.from_dict({"logging": {"runs_dir": str(tmp_path / "runs")}})
    with pytest.raises(FileNotFoundError, match="Cannot resume"):
        ExperimentLogger(cfg.run_dir, resume=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ExperimentLogger(cfg.run_dir, resume=True, overwrite=True)
    with pytest.raises(ValueError, match="purge_step"):
        ExperimentLogger(cfg.run_dir, purge_step=3)

    ExperimentLogger.from_config(cfg).close()
    other = cfg.with_overrides("optimizer.lr=0.5")
    with pytest.raises(ValueError, match=r"config\.yaml differs"):
        ExperimentLogger.from_config(other, resume=True)
    # The failed resume released the lock and left the run intact.
    ExperimentLogger.from_config(cfg, resume=True).close()
    assert (cfg.run_dir / "config.yaml").is_file()
