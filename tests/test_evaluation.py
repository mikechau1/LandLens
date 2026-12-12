"""Tests for landlens.evaluation and scripts/evaluate.py (synthetic EuroSAT, CPU)."""

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import landlens.evaluation as evaluation
from landlens.config import Config, load_config
from landlens.data.eurosat import CLASS_NAMES
from landlens.evaluation import (
    CONFUSION_CSV,
    CONFUSION_PNG,
    METRICS_FILE,
    PREDICTIONS_CSV,
    PREDICTIONS_NPZ,
    EvaluationError,
    default_eval_dir,
    evaluate_checkpoint,
)
from landlens.metrics import compute_metrics
from landlens.training import BEST_CHECKPOINT, LAST_CHECKPOINT, load_checkpoint, train

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cfg(data_root: Path, out: Path) -> Config:
    return load_config(
        REPO_ROOT / "configs" / "smoke.yaml",
        overrides=[
            f"data.root={data_root.as_posix()}",
            f"logging.runs_dir={(out / 'runs').as_posix()}",
            f"logging.checkpoints_dir={(out / 'ckpt').as_posix()}",
            "train.epochs=2",
            "train.batch_size=32",
        ],
    )


@pytest.fixture(scope="module")
def trained(
    synthetic_data: tuple[Path, Path, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Config, dict]:
    cfg = _cfg(synthetic_data[0], tmp_path_factory.mktemp("run"))
    train(cfg, split_path=synthetic_data[1], stats_path=synthetic_data[2])
    return cfg, {"split_path": synthetic_data[1], "stats_path": synthetic_data[2]}


def test_val_evaluation_writes_all_outputs_consistent_with_training(
    trained: tuple[Config, dict], tmp_path: Path
) -> None:
    cfg, paths = trained
    result = evaluate_checkpoint(
        cfg.checkpoint_dir / BEST_CHECKPOINT, out_dir=tmp_path / "val", **paths
    )
    out = result.out_dir
    assert {p.name for p in out.iterdir()} == {
        METRICS_FILE,
        CONFUSION_CSV,
        CONFUSION_PNG,
        PREDICTIONS_CSV,
        PREDICTIONS_NPZ,
    }

    report = json.loads((out / METRICS_FILE).read_text(encoding="utf-8"))
    assert list(report) == [
        "schema_version",
        "split",
        "num_samples",
        "sample_ids_sha256",
        "run",
        "checkpoint",
        "data",
        "nll",
        "metrics",
        "created_utc",
    ]
    assert (report["split"], report["num_samples"]) == ("val", 30)
    assert report["run"] == {
        "run_name": cfg.run_name,
        "experiment": "smoke",
        "model": "smallcnn",
        "pretrained": False,
        "augmentation": True,
        "train_fraction": 1.0,
        "seed": 0,
        "tag": None,
        "image_size": 64,
    }
    best = load_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT)
    assert report["checkpoint"]["epoch"] == best["epoch"]
    assert report["data"] == best["data"]
    # The evaluator reproduces the trainer's validation metrics for the selected epoch.
    assert report["metrics"]["macro_f1"] == pytest.approx(
        best["val_metrics"]["macro_f1"], abs=1e-12
    )
    # The trainer bins float32 softmax confidences and the evaluator float64 ones, so ECE agrees
    # to float32 precision (observed |diff| ~2e-9 on Linux CI), not bit-for-bit.
    assert report["metrics"]["ece"] == pytest.approx(best["val_metrics"]["ece"], abs=1e-6)

    npz = np.load(out / PREDICTIONS_NPZ)
    assert npz["logits"].shape == (30, 10)
    assert npz["logits"].dtype == np.float32
    assert list(npz["class_names"]) == list(CLASS_NAMES)
    ids = [str(i) for i in npz["sample_ids"]]
    assert len(set(ids)) == 30
    # Each row's label matches the class folder of its tile ID (catches shuffled/misaligned rows),
    # and IDs stay in the split's canonical (class, filename) order for paired comparisons.
    assert [CLASS_NAMES[y] for y in npz["labels"]] == [i.split("/")[0] for i in ids]
    assert ids == sorted(ids, key=lambda i: (CLASS_NAMES.index(i.split("/")[0]), i))
    expected_sha = hashlib.sha256("".join(i + "\n" for i in ids).encode()).hexdigest()
    assert report["sample_ids_sha256"] == expected_sha
    ckpt_bytes = (cfg.checkpoint_dir / BEST_CHECKPOINT).read_bytes()
    assert report["checkpoint"]["sha256"] == hashlib.sha256(ckpt_bytes).hexdigest()
    probs = torch.softmax(torch.from_numpy(npz["logits"]).double(), dim=1).numpy()
    recomputed = compute_metrics(npz["labels"], class_names=CLASS_NAMES, probs=probs)
    assert recomputed.to_dict() == report["metrics"]
    nll = torch.nn.functional.cross_entropy(
        torch.from_numpy(npz["logits"]).double(), torch.from_numpy(npz["labels"])
    )
    assert report["nll"] == pytest.approx(nll.item())

    with (out / PREDICTIONS_CSV).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["sample_id"] for r in rows] == list(npz["sample_ids"])
    assert all(r["label_name"] == CLASS_NAMES[int(r["label"])] for r in rows)
    assert sum(int(r["correct"]) for r in rows) == round(report["metrics"]["accuracy"] * 30)

    with (out / CONFUSION_CSV).open(encoding="utf-8", newline="") as fh:
        table = list(csv.reader(fh))
    assert table[0] == ["true\\pred", *CLASS_NAMES]
    assert [[int(v) for v in row[1:]] for row in table[1:]] == report["metrics"]["confusion_matrix"]
    with Image.open(out / CONFUSION_PNG) as img:
        assert img.size[0] > 400


def test_test_split_only_when_requested_and_default_dirs(trained: tuple[Config, dict]) -> None:
    cfg, paths = trained
    val = evaluate_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT, **paths)
    test = evaluate_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT, split="test", **paths)
    last = evaluate_checkpoint(cfg.checkpoint_dir / LAST_CHECKPOINT, **paths)

    assert val.out_dir == default_eval_dir(cfg, "val") == cfg.run_dir / "eval" / "val"
    assert test.out_dir == cfg.run_dir / "eval" / "test"
    assert last.out_dir == cfg.run_dir / "eval" / "val-last"
    val_ids = set(np.load(val.out_dir / PREDICTIONS_NPZ)["sample_ids"])
    test_ids = set(np.load(test.out_dir / PREDICTIONS_NPZ)["sample_ids"])
    assert len(test_ids) == 30
    assert val_ids.isdisjoint(test_ids)

    with pytest.raises(EvaluationError, match="already has"):
        evaluate_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT, **paths)
    again = evaluate_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT, overwrite=True, **paths)
    assert again.metrics == val.metrics


@pytest.mark.parametrize(
    ("key", "change"),
    [
        ("data", {"manifest_sha256": "0" * 64}),
        ("data", {"train_indices_sha256": "0" * 64}),
        ("data", {"split_seed": 7}),
        ("normalization", {"mean": [0.5, 0.5, 0.5]}),
        ("class_names", None),
    ],
)
def test_provenance_mismatch_is_refused(
    trained: tuple[Config, dict], tmp_path: Path, key: str, change: dict | None
) -> None:
    cfg, paths = trained
    ckpt = load_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT)
    bad = list(reversed(ckpt[key])) if change is None else {**ckpt[key], **change}
    tampered = tmp_path / "tampered.pt"
    torch.save({**ckpt, key: bad}, tampered)
    with pytest.raises(EvaluationError):
        evaluate_checkpoint(tampered, out_dir=tmp_path / "out", **paths)
    assert not (tmp_path / "out").exists()


def test_crash_during_overwrite_never_leaves_stale_metrics(
    trained: tuple[Config, dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, paths = trained
    out = tmp_path / "eval"
    evaluate_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT, out_dir=out, **paths)
    assert (out / METRICS_FILE).is_file()

    def crash(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation, "_write_confusion", crash)
    with pytest.raises(KeyboardInterrupt):
        evaluate_checkpoint(
            cfg.checkpoint_dir / LAST_CHECKPOINT, out_dir=out, overwrite=True, **paths
        )
    assert not (out / METRICS_FILE).exists()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"split": "train"}, "split"), ({"batch_size": 0}, "batch_size")],
)
def test_rejects_bad_arguments(trained: tuple[Config, dict], kwargs: dict, match: str) -> None:
    cfg, paths = trained
    with pytest.raises(EvaluationError, match=match):
        evaluate_checkpoint(cfg.checkpoint_dir / BEST_CHECKPOINT, **kwargs, **paths)
    with pytest.raises(EvaluationError, match="not found"):
        evaluate_checkpoint(cfg.checkpoint_dir / "missing.pt", **paths)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "evaluate_script", REPO_ROOT / "scripts" / "evaluate.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_evaluate_script_by_config_and_by_checkpoint(
    trained: tuple[Config, dict], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, paths = trained
    mod = _load_script()
    hidden = ["--split-path", str(paths["split_path"]), "--stats-path", str(paths["stats_path"])]
    by_config = [
        "--config",
        str(REPO_ROOT / "configs" / "smoke.yaml"),
        "-o",
        f"data.root={cfg.data.root}",
        "-o",
        f"logging.runs_dir={cfg.logging.runs_dir}",
        "-o",
        f"logging.checkpoints_dir={cfg.logging.checkpoints_dir}",
        "-o",
        "train.epochs=2",
        "-o",
        "train.batch_size=32",
    ]

    assert mod.main([*by_config, "--out-dir", str(tmp_path / "a"), *hidden]) == 0
    out = capsys.readouterr().out
    assert "# split: val (30 tiles)" in out
    assert (tmp_path / "a" / METRICS_FILE).is_file()

    ckpt = str(cfg.checkpoint_dir / BEST_CHECKPOINT)
    assert (
        mod.main(
            ["--checkpoint", ckpt, "--split", "test", "--out-dir", str(tmp_path / "b"), *hidden]
        )
        == 0
    )
    assert "# split: test (30 tiles)" in capsys.readouterr().out

    assert mod.main(["--checkpoint", ckpt, "-o", "seed=1", *hidden]) == 2
    assert "requires --config" in capsys.readouterr().err
    assert mod.main(["--checkpoint", str(tmp_path / "nope.pt"), *hidden]) == 2
    assert "EvaluationError" in capsys.readouterr().err
