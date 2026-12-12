"""Tests for the training pipeline (src/engine.py, train.py). CPU only, tiny workloads."""
import json
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train
from src import data
from src.engine import (compute_metrics, evaluate, is_improvement, load_checkpoint,
                        save_checkpoint, train_one_epoch)
from src.models import build_model

CPU = torch.device("cpu")


def _has_real_data() -> bool:
    try:
        data.find_image_root()
        return (data.default_splits_dir() / data.NORM_STATS_FILE).exists()
    except FileNotFoundError:
        return False


needs_data = pytest.mark.skipif(not _has_real_data(), reason="EuroSAT/splits not available")


def _synthetic_loader(size: int, n: int = 8, batch_size: int = 4) -> DataLoader:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 3, size, size, generator=g)
    y = torch.arange(n) % 10
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


# ------------------------------------------------------------------- train step
@pytest.mark.parametrize("name,size", [("cnn", 64), ("resnet18", 224)])
def test_one_training_step_updates_weights(name, size):
    torch.manual_seed(0)
    model = build_model(name, pretrained=False)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = train_one_epoch(model, _synthetic_loader(size), nn.CrossEntropyLoss(), opt, CPU,
                          max_batches=1)
    assert math.isfinite(out["loss"]) and 0.0 <= out["accuracy"] <= 1.0
    changed = sum(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    assert changed > 0


def test_loss_calculation_matches_manual_cross_entropy():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]])
    target = torch.tensor([0, 2])
    manual = -(torch.log_softmax(logits, 1)[torch.arange(2), target]).mean()
    assert torch.isclose(nn.CrossEntropyLoss()(logits, target), manual)


# ---------------------------------------------------------------------- metrics
def test_compute_metrics_hand_checked():
    # class 0: P=1, R=0.5, F1=2/3 ; class 1: P=2/3, R=1, F1=0.8
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["macro_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["macro_recall"] == pytest.approx(0.75)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_evaluate_returns_all_metrics_and_no_grad():
    model = build_model("cnn")
    m = evaluate(model, _synthetic_loader(64), nn.CrossEntropyLoss(), CPU)
    assert set(m) == {"loss", "accuracy", "macro_f1", "macro_precision", "macro_recall"}
    assert not model.training
    assert all(p.grad is None for p in model.parameters())


# ------------------------------------------------------------------ checkpoints
def test_is_improvement():
    assert is_improvement(0.5, None)
    assert is_improvement(0.6, 0.5)
    assert not is_improvement(0.5, 0.5)
    assert not is_improvement(0.4, 0.5)
    assert not is_improvement(0.505, 0.5, min_delta=0.01)


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = build_model("cnn").eval()
    val = {"macro_f1": 0.7, "accuracy": 0.8}
    prep = {"input_size": 64, "mean": [0.3, 0.4, 0.4], "std": [0.2, 0.1, 0.1]}
    path = tmp_path / "sub" / "best.pt"
    save_checkpoint(path, model, "cnn", epoch=3, val_metrics=val, config={"seed": 0}, preprocessing=prep)

    loaded, ckpt = load_checkpoint(path)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))
    assert ckpt["model_name"] == "cnn" and ckpt["best_epoch"] == 3
    assert ckpt["best_val_macro_f1"] == 0.7 and ckpt["class_to_idx"] == data.CLASS_TO_IDX
    assert ckpt["preprocessing"] == prep and ckpt["config"] == {"seed": 0}


# -------------------------------------------------------------------------- CLI
def test_cli_defaults_per_model():
    a = train.parse_args(["--model", "cnn"])
    assert (a.lr, a.batch_size, a.epochs, a.train_fraction, a.augmentation, a.num_workers) == \
        (1e-3, 128, 30, 100, False, 0)
    b = train.parse_args(["--model", "resnet18"])
    assert (b.lr, b.batch_size, b.epochs) == (1e-4, 32, 15)


def test_cli_overrides_and_run_id():
    a = train.parse_args(["--model", "resnet18", "--train-fraction", "0.5", "--augmentation",
                          "--seed", "42", "--lr", "3e-4", "--batch-size", "64", "--epochs", "7",
                          "--num-workers", "4"])
    assert (a.train_fraction, a.augmentation, a.seed, a.lr, a.batch_size, a.epochs, a.num_workers) == \
        (50, True, 42, 3e-4, 64, 7, 4)
    assert train.make_run_id(a) == "resnet18_aug1_frac50_seed42"
    assert train.make_run_id(train.parse_args(["--model", "cnn", "--smoke"])) == "cnn_aug0_frac100_seed0_smoke"


@pytest.mark.parametrize("value,expected", [("0.1", 10), ("0.5", 50), ("1.0", 100), ("1", 100),
                                            ("10", 10), ("100", 100)])
def test_parse_fraction(value, expected):
    assert train.parse_fraction(value) == expected


@pytest.mark.parametrize("argv", [["--model", "vgg"], ["--model", "cnn", "--train-fraction", "0.3"],
                                  ["--model", "cnn", "--batch-size", "0"], []])
def test_cli_rejects_invalid(argv):
    with pytest.raises(SystemExit):
        train.parse_args(argv)


def test_smoke_defaults_to_short_run():
    assert train.parse_args(["--model", "cnn", "--smoke"]).epochs == train.SMOKE_EPOCHS


# ------------------------------------------------------- end-to-end (real data)
@needs_data
def test_smoke_run_end_to_end(tmp_path, monkeypatch):
    """Smoke run on real EuroSAT: checkpoint, history, JSON, TensorBoard; test split untouched."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    splits_read = []
    real_read_split = data.read_split
    monkeypatch.setattr(data, "read_split",
                        lambda split, *a, **k: splits_read.append(split) or real_read_split(split, *a, **k))

    args = train.parse_args(["--model", "cnn", "--train-fraction", "0.1", "--augmentation",
                             "--smoke", "--batch-size", "16", "--output-dir", str(tmp_path)])
    summary = train.run(args)
    run_id = "cnn_aug1_frac10_seed0_smoke"

    assert "test" not in splits_read and set(splits_read) == {"train", "val"}
    assert summary["epochs_ran"] == 2 and summary["n_train"] == 1890
    assert 1 <= summary["best_epoch"] <= 2

    ckpt_path = tmp_path / "checkpoints" / "runs" / run_id / "best.pt"
    _, ckpt = load_checkpoint(ckpt_path)
    assert ckpt["best_val_macro_f1"] == pytest.approx(summary["val_macro_f1"])
    assert ckpt["preprocessing"]["input_size"] == 64 and ckpt["preprocessing"]["train_augmentation"]

    res = tmp_path / "results" / "tmp" / "runs" / run_id
    hist = (res / "history.csv").read_text().strip().splitlines()
    assert len(hist) == 3 and hist[0].startswith("epoch,lr,train_loss")
    assert json.loads((res / "best_val_metrics.json").read_text())["run_id"] == run_id

    tb = tmp_path / "logs" / "tensorboard" / run_id
    assert list(tb.glob("events.out.tfevents.*"))
    acc = EventAccumulator(str(tb)).Reload()
    expected = {"Loss/train", "Loss/val", "Accuracy/train", "Accuracy/val", "MacroF1/val",
                "MacroPrecision/val", "MacroRecall/val", "LR"}
    assert expected <= set(acc.Tags()["scalars"])
    assert len(acc.Scalars("Loss/train")) == 2
