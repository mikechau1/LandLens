"""Tests for landlens.aggregate and scripts/aggregate_ablation.py (synthetic metrics.json files)."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from landlens.aggregate import (
    AggregationError,
    aggregate,
    collect_metrics,
    paired_gains,
    summarize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "ab" * 32


def _write(
    runs: Path,
    *,
    model: str,
    aug: bool,
    frac: float,
    seed: int,
    f1: float,
    control: bool = False,
    split: str = "val",
    sha: str = SHA,
) -> None:
    experiment = "ablation_control" if control else "ablation"
    name = f"{model}_aug-{'on' if aug else 'off'}_frac-{round(frac * 100)}_seed-{seed}"
    if control:
        name += "_tag-scratch"
    out = runs / experiment / name / "eval" / split
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "split": split,
        "num_samples": 4050,
        "sample_ids_sha256": sha,
        "run": {
            "run_name": name,
            "experiment": experiment,
            "model": model,
            "pretrained": model == "resnet18" and not control,
            "augmentation": aug,
            "train_fraction": frac,
            "seed": seed,
            "tag": "scratch" if control else None,
            "image_size": 128 if model == "resnet18" else 64,
        },
        "checkpoint": {
            "path": "x",
            "sha256": "cd" * 32,
            "kind": "best",
            "epoch": 7,
            "global_step": 1,
            "git_commit": None,
        },
        "data": {},
        "nll": 0.3,
        "metrics": {
            "macro_f1": f1,
            "accuracy": f1 + 0.01,
            "ece": 0.02,
            "worst_class_recall": {"name": "Highway", "recall": f1 - 0.1},
        },
        "created_utc": "2026-12-12T00:00:00+00:00",
    }
    (out / "metrics.json").write_text(json.dumps(report), encoding="utf-8")


def _f1(model: str, aug: bool, frac: float, seed: int, control: bool = False) -> float:
    """Known values: base + per-factor offsets + a seed term, so gains are exact."""
    value = {0.1: 0.80, 0.5: 0.85, 1.0: 0.90}[frac] + 0.001 * seed
    if model == "resnet18" and not control:
        value += 0.05
    if aug:
        value += 0.02 if model == "smallcnn" else 0.01
    return value


@pytest.fixture
def full_runs(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    for model in ("smallcnn", "resnet18"):
        for aug in (True, False):
            for frac in (0.1, 0.5, 1.0):
                for seed in (0, 1, 2):
                    _write(
                        runs,
                        model=model,
                        aug=aug,
                        frac=frac,
                        seed=seed,
                        f1=_f1(model, aug, frac, seed),
                    )
    for frac in (0.1, 1.0):
        for seed in (0, 1, 2):
            _write(
                runs,
                model="resnet18",
                aug=True,
                frac=frac,
                seed=seed,
                control=True,
                f1=_f1("resnet18", True, frac, seed, control=True),
            )
    return runs


def test_collect_and_summarize_42_runs(full_runs: Path) -> None:
    df = collect_metrics(full_runs)
    assert len(df) == 42
    assert df["group"].value_counts().to_dict() == {"grid": 36, "control": 6}
    assert df.loc[df["group"] == "control", "pretrained"].eq(False).all()

    summary = summarize(df)
    assert len(summary) == 14
    assert summary["complete"].all()
    cell = summary[
        (summary["group"] == "grid")
        & (summary["model"] == "resnet18")
        & summary["augmentation"]
        & (summary["train_fraction"] == 0.1)
    ].iloc[0]
    assert cell["n"] == 3
    assert cell["seeds"] == "0 1 2"
    assert cell["macro_f1_mean"] == pytest.approx(0.80 + 0.05 + 0.01 + 0.001)
    assert cell["macro_f1_std"] == pytest.approx(0.001)
    assert (cell["macro_f1_min"], cell["macro_f1_max"]) == pytest.approx((0.86, 0.862))
    assert cell["accuracy_mean"] == pytest.approx(cell["macro_f1_mean"] + 0.01)


def test_paired_gains_match_the_known_offsets(full_runs: Path) -> None:
    gains = paired_gains(collect_metrics(full_runs)).set_index(
        ["contrast", "condition", "train_fraction"]
    )
    assert len(gains) == 6 + 6 + 2
    assert (gains["n_pairs"] == 3).all()
    # Seed-paired differences cancel the seed term exactly, so std is 0.
    assert gains["std"].abs().max() < 1e-12
    expected = {
        ("transfer (H1a)", "aug-on"): 0.05 + 0.01 - 0.02,
        ("transfer (H1a)", "aug-off"): 0.05,
        ("augmentation (H2)", "resnet18"): 0.01,
        ("augmentation (H2)", "smallcnn"): 0.02,
        ("pretraining (H1b)", "resnet18 aug-on"): 0.05,
    }
    for (contrast, condition), value in expected.items():
        rows = gains.xs((contrast, condition), level=["contrast", "condition"])
        assert rows["mean"].to_numpy() == pytest.approx([value] * len(rows))
    assert sorted(
        gains.xs("pretraining (H1b)", level="contrast").index.get_level_values("train_fraction")
    ) == [0.1, 1.0]


def test_incomplete_cells_are_reported_and_unpaired_seeds_dropped(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for seed in (0, 1, 2):
        _write(runs, model="smallcnn", aug=True, frac=0.1, seed=seed, f1=0.8)
    for seed in (0, 2):  # seed 1 missing
        _write(runs, model="resnet18", aug=True, frac=0.1, seed=seed, f1=0.9)

    df = collect_metrics(runs)
    summary = summarize(df)
    resnet = summary[summary["model"] == "resnet18"].iloc[0]
    assert (resnet["n"], resnet["complete"], resnet["seeds"]) == (2, False, "0 2")
    gains = paired_gains(df)
    transfer = gains[gains["contrast"] == "transfer (H1a)"].iloc[0]
    assert transfer["n_pairs"] == 2
    assert transfer["mean"] == pytest.approx(0.1)
    assert gains[gains["contrast"] == "augmentation (H2)"].empty


def test_rejects_unpaired_tiles_wrong_split_and_empty(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write(runs, model="smallcnn", aug=True, frac=0.1, seed=0, f1=0.8)
    _write(runs, model="smallcnn", aug=True, frac=0.1, seed=1, f1=0.8, sha="ef" * 32)
    with pytest.raises(AggregationError, match="different val tiles"):
        collect_metrics(runs)
    with pytest.raises(AggregationError, match="no test metrics.json"):
        collect_metrics(runs, split="test")
    bad = runs / "ablation" / "smallcnn_aug-on_frac-10_seed-0" / "eval" / "val" / "metrics.json"
    report = json.loads(bad.read_text())
    bad.write_text(json.dumps({**report, "schema_version": 99}))
    with pytest.raises(AggregationError, match="schema"):
        collect_metrics(runs)


def test_aggregate_writes_tables_and_figures(full_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "results"
    report = aggregate(full_runs, out)

    assert (report["runs"], report["cells"], report["incomplete"]) == (42, 14, [])
    ablation = pd.read_csv(out / "ablation.csv")
    assert len(ablation) == 42
    assert {"run_name", "macro_f1", "accuracy", "ece", "nll", "sample_ids_sha256"} <= set(ablation)
    assert len(pd.read_csv(out / "summary.csv")) == 14
    assert len(pd.read_csv(out / "gains.csv")) == 14
    for name in ("f1_vs_fraction.png", "gains.png"):
        with Image.open(out / "figures" / name) as img:
            assert img.size[0] >= 1000


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "aggregate_ablation", REPO_ROOT / "scripts" / "aggregate_ablation.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_script(full_runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script()
    out = tmp_path / "out"
    assert mod.main(["--runs-dir", str(full_runs), "--out-dir", str(out)]) == 0
    assert "aggregated 42 runs into 14 cells" in capsys.readouterr().out
    assert mod.main(["--runs-dir", str(full_runs), "--split", "test", "--out-dir", str(out)]) == 2
    assert "AggregationError" in capsys.readouterr().err
