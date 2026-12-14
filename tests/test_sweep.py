"""Tests for landlens.sweep and scripts/run_ablation.py."""

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

import landlens.sweep as sweep
from landlens.evaluation import METRICS_FILE, default_eval_dir
from landlens.naming import iter_ablation_grid
from landlens.sweep import (
    CONTROL_EXPERIMENT,
    GRID_EXPERIMENT,
    SWEEP_LOG,
    SweepError,
    build_plan,
    describe_plan,
    filter_plan,
    run_status,
    run_sweep,
)
from landlens.tracking import ExperimentLogger
from landlens.training import LAST_CHECKPOINT, load_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"


def test_plan_matches_phase1_design() -> None:
    plan = build_plan(CONFIGS)
    grid = [r for r in plan if r.group == "grid"]
    control = [r for r in plan if r.group == "control"]

    assert len(grid) == 36
    assert [r.config.run_name for r in grid] == [s.run_name for s in iter_ablation_grid()]
    assert {r.config.logging.experiment for r in grid} == {GRID_EXPERIMENT}
    for run in grid:
        cfg = run.config
        assert cfg.model.pretrained is (cfg.model.name == "resnet18")
        assert cfg.data.image_size == (128 if cfg.model.name == "resnet18" else 64)
        assert run.base_config.name == f"{cfg.model.name}.yaml"

    assert len(control) == 6
    assert sorted((r.config.data.train_fraction, r.config.seed) for r in control) == [
        (f, s) for f in (0.1, 1.0) for s in (0, 1, 2)
    ]
    for run in control:
        cfg = run.config
        assert (cfg.model.name, cfg.model.pretrained, cfg.augmentation.enabled) == (
            "resnet18",
            False,
            True,
        )
        assert (cfg.logging.experiment, cfg.logging.tag) == (CONTROL_EXPERIMENT, "scratch")
        assert cfg.data.image_size == 128
        # Matched hyperparameters: identical to the pretrained grid run except `pretrained`.
        twin = next(
            r.config
            for r in grid
            if r.config.model.name == "resnet18"
            and r.config.augmentation.enabled
            and r.config.data.train_fraction == cfg.data.train_fraction
            and r.config.seed == cfg.seed
        )
        assert cfg.optimizer == twin.optimizer
        assert cfg.train == twin.train
        assert cfg.data == twin.data

    dirs = [r.config.run_dir for r in plan] + [r.config.checkpoint_dir for r in plan]
    assert len(set(dirs)) == len(dirs) == 84
    assert len(build_plan(CONFIGS, include_control=False)) == 36


def test_extra_overrides_and_filtering() -> None:
    plan = build_plan(CONFIGS, extra_overrides=["train.epochs=2", "train.device=cpu"])
    assert {(r.config.train.epochs, r.config.train.device) for r in plan} == {(2, "cpu")}
    picked = filter_plan(plan, ["ablation/resnet18_*frac-10_*", "ablation_control/*seed-2*"])
    assert [r.name for r in picked] == [
        "ablation/resnet18_aug-on_frac-10_seed-0",
        "ablation/resnet18_aug-on_frac-10_seed-1",
        "ablation/resnet18_aug-on_frac-10_seed-2",
        "ablation/resnet18_aug-off_frac-10_seed-0",
        "ablation/resnet18_aug-off_frac-10_seed-1",
        "ablation/resnet18_aug-off_frac-10_seed-2",
        "ablation_control/resnet18_aug-on_frac-10_seed-2_tag-scratch",
        "ablation_control/resnet18_aug-on_frac-100_seed-2_tag-scratch",
    ]
    assert filter_plan(plan, []) == plan


def _tiny_plan(data_root: Path, out: Path, patterns: list[str]) -> list[sweep.PlannedRun]:
    plan = build_plan(
        CONFIGS,
        include_control=False,
        extra_overrides=[
            f"data.root={data_root.as_posix()}",
            f"logging.runs_dir={(out / 'runs').as_posix()}",
            f"logging.checkpoints_dir={(out / 'ckpt').as_posix()}",
            "train.epochs=1",
            "train.batch_size=32",
            "train.device=cpu",
            "data.num_workers=0",
        ],
    )
    return filter_plan(plan, patterns)


def test_sweep_trains_evaluates_and_is_resumable(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, split_path, stats_path = synthetic_data
    plan = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-*_frac-100_seed-0"])
    assert [run_status(r.config)[0] for r in plan] == ["new", "new"]
    paths = {"split_path": split_path, "stats_path": stats_path, "progress": lambda _m: None}

    first = run_sweep(plan, **paths)

    assert [o.result for o in first] == ["completed", "completed"]
    assert [run_status(r.config)[0] for r in plan] == ["done", "done"]
    for run, outcome in zip(plan, first, strict=True):
        report = json.loads((default_eval_dir(run.config, "val") / METRICS_FILE).read_text())
        assert report["split"] == "val"
        assert report["metrics"]["macro_f1"] == outcome.val_macro_f1
        assert not (default_eval_dir(run.config, "test") / METRICS_FILE).exists()
    log = [json.loads(line) for line in (tmp_path / "runs" / SWEEP_LOG).read_text().splitlines()]
    assert [row["result"] for row in log] == ["completed", "completed"]

    def must_not_train(*args: object, **kwargs: object) -> None:
        raise AssertionError("done runs must be skipped")

    monkeypatch.setattr(sweep, "train", must_not_train)
    monkeypatch.setattr(sweep, "evaluate_checkpoint", must_not_train)
    again = run_sweep(plan, **paths)
    assert [o.result for o in again] == ["skipped", "skipped"]


def test_sweep_resumes_evaluates_and_records_failures(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, split_path, stats_path = synthetic_data
    plan = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-on_frac-100_seed-*"])
    paths = {"split_path": split_path, "stats_path": stats_path, "progress": lambda _m: None}
    run_sweep(plan[:2], **paths)

    # seed-0: trained but never evaluated; seed-1: interrupted (unfinished last.pt).
    (default_eval_dir(plan[0].config, "val") / METRICS_FILE).unlink()
    last_path = plan[1].config.checkpoint_dir / LAST_CHECKPOINT
    torch.save({**load_checkpoint(last_path), "finished": False}, last_path)
    (default_eval_dir(plan[1].config, "val") / METRICS_FILE).unlink()
    assert [run_status(r.config)[0] for r in plan] == ["evaluate", "resume", "new"]

    calls: list[tuple[str, bool]] = []
    real_train = sweep.train

    def spy_train(cfg, *, resume: bool, **kwargs):
        calls.append((cfg.run_name, resume))
        if cfg.seed == 2:
            raise RuntimeError("GPU fell over")
        return real_train(cfg, resume=resume, **kwargs)

    monkeypatch.setattr(sweep, "train", spy_train)
    outcomes = run_sweep(plan, **paths)

    assert calls == [
        ("smallcnn_aug-on_frac-100_seed-1", True),
        ("smallcnn_aug-on_frac-100_seed-2", False),
    ]
    assert [o.result for o in outcomes] == ["completed", "completed", "failed"]
    assert outcomes[2].error == "RuntimeError: GPU fell over"
    assert [run_status(r.config)[0] for r in plan] == ["done", "done", "new"]
    with pytest.raises(RuntimeError, match="fell over"):
        run_sweep(plan, stop_on_error=True, **paths)


def test_eval_test_only_on_request(synthetic_data: tuple[Path, Path, Path], tmp_path: Path) -> None:
    data_root, split_path, stats_path = synthetic_data
    plan = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-on_frac-100_seed-0"])
    paths = {"split_path": split_path, "stats_path": stats_path, "progress": lambda _m: None}
    run_sweep(plan, **paths)
    test_metrics = default_eval_dir(plan[0].config, "test") / METRICS_FILE
    assert not test_metrics.exists()

    outcomes = run_sweep(plan, eval_test=True, **paths)

    assert outcomes[0].result == "completed"
    assert json.loads(test_metrics.read_text())["split"] == "test"


def test_describe_plan_estimates_and_uses_measured_throughput(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    rows, total, sources = describe_plan(build_plan(CONFIGS), {"resnet18": 160.0})
    assert len(rows) == 42
    assert sources == {"smallcnn": "default CPU", "resnet18": "given"}
    small10 = next(r for r in rows if r["name"] == "ablation/smallcnn_aug-on_frac-10_seed-0")
    assert small10["estimate_seconds"] == pytest.approx(30 * (1890 + 4050) / 310.0)
    res100 = next(r for r in rows if r["name"] == "ablation/resnet18_aug-on_frac-100_seed-0")
    assert res100["estimate_seconds"] == pytest.approx(30 * (18900 + 4050) / 160.0)
    assert total == pytest.approx(sum(r["estimate_seconds"] for r in rows))

    data_root, split_path, stats_path = synthetic_data
    plan = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-*_frac-100_seed-0"])
    run_sweep(plan[:1], split_path=split_path, stats_path=stats_path, progress=lambda _m: None)
    rows, total, sources = describe_plan(plan)
    assert sources == {"smallcnn": "measured"}
    summary = json.loads((plan[0].config.run_dir / "summary.json").read_text())
    images = summary["epochs_completed"] * (140 + 30)
    expected_rate = images / summary["total_seconds"]
    assert sweep.measured_throughput(plan) == {"smallcnn": pytest.approx(expected_rate)}
    assert rows[0]["status"] == "done"
    assert rows[0]["estimate_seconds"] == 0.0
    assert total == rows[1]["estimate_seconds"] > 0


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "run_ablation", REPO_ROOT / "scripts" / "run_ablation.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_script_dry_run_run_and_errors(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script()
    assert mod.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "# runs: 42 (done=0, evaluate=0, resume=0, restart=0, new=42, conflict=0)" in out
    assert "ablation_control/resnet18_aug-on_frac-100_seed-2_tag-scratch" in out

    data_root, split_path, stats_path = synthetic_data
    common = [
        "-o",
        f"data.root={data_root.as_posix()}",
        "-o",
        f"logging.runs_dir={(tmp_path / 'runs').as_posix()}",
        "-o",
        f"logging.checkpoints_dir={(tmp_path / 'ckpt').as_posix()}",
        "-o",
        "train.epochs=1",
        "-o",
        "train.batch_size=32",
        "-o",
        "data.num_workers=0",
        "--split-path",
        str(split_path),
        "--stats-path",
        str(stats_path),
    ]
    only = ["--only", "ablation/smallcnn_aug-on_frac-100_seed-0"]
    assert mod.main([*common, *only]) == 0
    assert "# finished: 1/1 runs, busy: 0, failed: 0" in capsys.readouterr().out

    assert mod.main(["--only", "nothing/*"]) == 2
    assert mod.main(["-o", "nope=1", "--dry-run"]) == 2
    with pytest.raises(SystemExit):
        mod.main(["--dry-run", "--throughput", "resnet18=fast"])


@pytest.mark.parametrize(
    "override",
    [
        "model.pretrained=false",
        "data.image_size=64",
        "logging.experiment=other",
        "logging.tag=x",
        "seed=5",
        "augmentation.enabled=false",
    ],
)
def test_overrides_cannot_change_the_design(override: str) -> None:
    with pytest.raises(SweepError):
        build_plan(CONFIGS, extra_overrides=[override])


def test_grid_consistency_check(monkeypatch: pytest.MonkeyPatch) -> None:
    real = sweep.iter_ablation_grid

    def renamed():
        for spec in real():
            yield spec._replace(model="smallcnn") if spec.model == "resnet18" else spec

    monkeypatch.setattr(sweep, "iter_ablation_grid", renamed)
    with pytest.raises(SweepError):
        build_plan(CONFIGS)


def test_restart_stale_conflict_and_busy_states(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    data_root, split_path, stats_path = synthetic_data
    paths = {"split_path": split_path, "stats_path": stats_path, "progress": lambda _m: None}
    plan = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-on_frac-100_seed-0"])
    cfg = plan[0].config

    # Crashed during epoch 1: run dir exists but no last.pt -> restart, not "already exists".
    cfg.run_dir.mkdir(parents=True)
    assert run_status(cfg) == ("restart", "run started but has no last.pt")
    with ExperimentLogger(cfg.run_dir, resume=True):  # another process owns the run
        busy = run_sweep(plan, **paths)
    assert [o.result for o in busy] == ["busy"]
    assert run_sweep(plan, **paths)[0].result == "completed"
    assert run_status(cfg)[0] == "done"

    # A different best.pt makes the validation metrics stale -> re-evaluate.
    best_path = cfg.checkpoint_dir / "best.pt"
    best = load_checkpoint(best_path)
    first = next(iter(best["model_state"]))
    best["model_state"][first] = best["model_state"][first] + 1
    torch.save(best, best_path)
    assert run_status(cfg) == ("evaluate", "metrics.json is stale for the current best.pt")
    assert run_sweep(plan, **paths)[0].status_before == "evaluate"
    assert run_status(cfg)[0] == "done"

    # The planned design differs from what was trained (e.g. a 1-epoch smoke run) -> conflict.
    longer = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-on_frac-100_seed-0"])
    longer = [dataclasses.replace(longer[0], config=cfg.with_overrides("train.epochs=2"))]
    status, reason = run_status(longer[0].config)
    assert status == "conflict"
    assert "train.epochs" in reason
    outcome = run_sweep(longer, **paths)[0]
    assert outcome.result == "failed"
    assert "train.epochs" in (outcome.error or "")
    assert (cfg.checkpoint_dir / LAST_CHECKPOINT).is_file()  # nothing was deleted


def test_eval_test_requires_every_run_done(
    synthetic_data: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    data_root, split_path, stats_path = synthetic_data
    plan = _tiny_plan(data_root, tmp_path, ["ablation/smallcnn_aug-*_frac-100_seed-0"])
    paths = {"split_path": split_path, "stats_path": stats_path, "progress": lambda _m: None}
    run_sweep(plan[:1], **paths)
    with pytest.raises(SweepError, match="requires every planned run"):
        run_sweep(plan, eval_test=True, **paths)
    assert not (default_eval_dir(plan[0].config, "test") / METRICS_FILE).exists()
