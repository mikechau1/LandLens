"""Train one LandLens configuration (model x augmentation x training fraction x seed).

Uses the training subset for gradient updates and the validation split for model
selection / early stopping. The test split is never loaded here.

Examples:
    python train.py --model cnn --train-fraction 1.0 --augmentation --seed 0
    python train.py --model resnet18 --train-fraction 0.5 --no-augmentation --seed 1 --num-workers 4
    python train.py --model resnet18 --smoke          # 2 epochs x 2 train/val batches

Outputs (relative to --output-dir, default: repo root):
    checkpoints/runs/<run_id>/best.pt          best checkpoint by val macro-F1 (git-ignored)
    logs/tensorboard/<run_id>/                 TensorBoard events (git-ignored)
    results/runs/<run_id>/history.csv          per-epoch metrics (committed)
    results/runs/<run_id>/best_val_metrics.json
Smoke runs get a `_smoke` suffix and write results to results/tmp/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src import data
from src.engine import evaluate, is_improvement, save_checkpoint, train_one_epoch
from src.models import MODEL_NAMES, build_model, count_parameters
from src.utils import get_device, set_seed

# Starting values (not tuned): per-model learning rate, batch size, max epochs.
MODEL_DEFAULTS = {
    "cnn": {"lr": 1e-3, "batch_size": 128, "epochs": 30},
    "resnet18": {"lr": 1e-4, "batch_size": 32, "epochs": 15},
}
SMOKE_EPOCHS = 2
SMOKE_BATCHES = 2


# ---------------------------------------------------------------------------- CLI
def parse_fraction(value: str) -> int:
    """Accept 0.1/0.5/1.0 or 10/50/100 and return the percentage as an int."""
    try:
        v = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid training fraction: {value}")
    pct = round(v * 100) if v <= 1 else round(v)
    if pct not in data.TRAIN_FRACTIONS:
        raise argparse.ArgumentTypeError(
            f"training fraction must be one of 0.1, 0.5, 1.0 (or 10, 50, 100); got {value}")
    return pct


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a LandLens model on EuroSAT RGB.")
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--train-fraction", type=parse_fraction, default=100,
                   help="fraction of the training split: 0.1, 0.5 or 1.0 (default 1.0)")
    p.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=False,
                   help="random flips + 90-degree rotations on training images only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None, help="default: cnn 1e-3, resnet18 1e-4")
    p.add_argument("--batch-size", type=int, default=None, help="default: cnn 128, resnet18 32")
    p.add_argument("--epochs", type=int, default=None, help="max epochs; default: cnn 30, resnet18 15")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=5,
                   help="early stopping: epochs without val macro-F1 improvement (0 = off)")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers (0 is safest on Windows; use 2-4 on Kaggle/Colab)")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                   help="mixed precision on CUDA (ignored on CPU)")
    p.add_argument("--data-dir", type=Path, default=None, help="default: <repo>/data or $LANDLENS_DATA_DIR")
    p.add_argument("--splits-dir", type=Path, default=None, help="default: <repo>/splits or $LANDLENS_SPLITS_DIR")
    p.add_argument("--output-dir", type=Path, default=data.REPO_ROOT,
                   help="root for checkpoints/, logs/ and results/ (default: repo root)")
    p.add_argument("--download", action=argparse.BooleanOptionalAction, default=True,
                   help="download EuroSAT if it is not found in --data-dir")
    p.add_argument("--smoke", action="store_true",
                   help=f"quick check: {SMOKE_EPOCHS} epochs x {SMOKE_BATCHES} train/val batches")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    defaults = MODEL_DEFAULTS[args.model]
    args.lr = args.lr if args.lr is not None else defaults["lr"]
    args.batch_size = args.batch_size if args.batch_size is not None else defaults["batch_size"]
    if args.epochs is None:
        args.epochs = SMOKE_EPOCHS if args.smoke else defaults["epochs"]
    for name in ("lr", "batch_size", "epochs"):
        if getattr(args, name) <= 0:
            build_parser().error(f"--{name.replace('_', '-')} must be positive")
    return args


def make_run_id(args: argparse.Namespace) -> str:
    run_id = f"{args.model}_aug{int(args.augmentation)}_frac{args.train_fraction}_seed{args.seed}"
    return run_id + "_smoke" if args.smoke else run_id


def config_dict(args: argparse.Namespace) -> dict:
    """JSON/checkpoint-safe copy of the arguments (paths as strings)."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


# -------------------------------------------------------------------------- train
def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int,
                device: torch.device, seed: int = 0, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=device.type == "cuda", persistent_workers=num_workers > 0,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
    )


def run(args: argparse.Namespace) -> dict:
    """Train one configuration end to end. Returns a summary dict for the experiment runner."""
    set_seed(args.seed)
    device = get_device()
    use_amp = args.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    max_batches = SMOKE_BATCHES if args.smoke else None

    run_id = make_run_id(args)
    out = Path(args.output_dir)
    ckpt_path = out / "checkpoints" / "runs" / run_id / "best.pt"
    tb_dir = out / "logs" / "tensorboard" / run_id
    res_dir = out / "results" / ("tmp/runs" if args.smoke else "runs") / run_id
    shutil.rmtree(tb_dir, ignore_errors=True)  # a rerun replaces, not appends to, old curves
    res_dir.mkdir(parents=True, exist_ok=True)

    # Data: training subset for updates, validation for selection. Test is never loaded.
    try:
        data.find_image_root(args.data_dir)
    except FileNotFoundError:
        if not args.download:
            raise
        data.load_eurosat(args.data_dir, download=True)
    train_ds = data.build_dataset("train", args.model, augment=args.augmentation,
                                  fraction=args.train_fraction,
                                  data_dir=args.data_dir, splits_dir=args.splits_dir)
    val_ds = data.build_dataset("val", args.model, augment=False,
                                data_dir=args.data_dir, splits_dir=args.splits_dir)
    # drop_last on train avoids a tiny final batch in BatchNorm. Val is shuffled only in
    # smoke mode so its few batches are not all one class (the CSV is sorted by class).
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device,
                               args.seed, drop_last=True)
    val_loader = make_loader(val_ds, args.batch_size, args.smoke, args.num_workers, device, seed=0)

    model = build_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    mean, std = data.get_normalization(args.model, args.splits_dir)
    preprocessing = {
        "native_size": data.NATIVE_SIZE, "input_size": data.INPUT_SIZE[args.model],
        "mean": list(mean), "std": list(std),
        "normalization": "imagenet" if args.model == "resnet18" else "eurosat_train_split",
        "pipeline": "RGB -> [0,1] -> resize 64x64 -> (train aug: hflip, vflip, rot90) "
                    "-> resize input_size -> normalize",
        "train_augmentation": bool(args.augmentation),
    }
    config = config_dict(args)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else (platform.processor() or "cpu")
    n_params = count_parameters(model)[0]
    print(f"[{run_id}] device={device} ({device_name}) amp={use_amp} train={len(train_ds)} "
          f"val={len(val_ds)} params={n_params:,} lr={args.lr} bs={args.batch_size} epochs={args.epochs}")

    writer = SummaryWriter(log_dir=str(tb_dir))
    history, best_f1, best_epoch, best_val, stale = [], None, 0, {}, 0
    stopped_early = False
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp, max_batches)
        va = evaluate(model, val_loader, criterion, device, use_amp, max_batches)
        scheduler.step()

        row = {"epoch": epoch, "lr": lr, "train_loss": tr["loss"], "train_accuracy": tr["accuracy"],
               **{f"val_{k}": v for k, v in va.items()}, "epoch_time_sec": time.time() - t0}
        history.append(row)
        pd.DataFrame(history).to_csv(res_dir / "history.csv", index=False, lineterminator="\n")

        writer.add_scalar("Loss/train", tr["loss"], epoch)
        writer.add_scalar("Loss/val", va["loss"], epoch)
        writer.add_scalar("Accuracy/train", tr["accuracy"], epoch)
        writer.add_scalar("Accuracy/val", va["accuracy"], epoch)
        writer.add_scalar("MacroF1/val", va["macro_f1"], epoch)
        writer.add_scalar("MacroPrecision/val", va["macro_precision"], epoch)
        writer.add_scalar("MacroRecall/val", va["macro_recall"], epoch)
        writer.add_scalar("LR", lr, epoch)

        improved = is_improvement(va["macro_f1"], best_f1)
        if improved:
            best_f1, best_epoch, best_val, stale = va["macro_f1"], epoch, va, 0
            save_checkpoint(ckpt_path, model, args.model, epoch, va, config, preprocessing)
        else:
            stale += 1
        print(f"[{run_id}] epoch {epoch:>3}/{args.epochs} lr={lr:.2e} "
              f"train_loss={tr['loss']:.4f} train_acc={tr['accuracy']:.4f} "
              f"val_loss={va['loss']:.4f} val_acc={va['accuracy']:.4f} "
              f"val_macro_f1={va['macro_f1']:.4f}{' *' if improved else ''} ({row['epoch_time_sec']:.0f}s)")
        if args.patience > 0 and stale >= args.patience:
            stopped_early = True
            print(f"[{run_id}] early stopping: no val macro-F1 improvement for {args.patience} epochs")
            break

    summary = {
        "run_id": run_id, "model": args.model, "augmentation": bool(args.augmentation),
        "train_fraction": args.train_fraction, "n_train": len(train_ds), "n_val": len(val_ds),
        "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
        "weight_decay": args.weight_decay, "max_epochs": args.epochs, "epochs_ran": len(history),
        "best_epoch": best_epoch, "stopped_early": stopped_early,
        **{f"val_{k}": v for k, v in best_val.items()},
        "train_time_sec": round(time.time() - start, 1), "device": device_name,
        "amp": use_amp, "n_params": n_params, "smoke": args.smoke,
        "checkpoint": ckpt_path.as_posix(), "config": config,
    }
    (res_dir / "best_val_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    hparams = {k: summary[k] for k in ("model", "augmentation", "train_fraction", "seed", "lr",
                                       "batch_size", "weight_decay", "max_epochs")}
    writer.add_hparams(hparams, {"hparam/best_val_macro_f1": best_f1,
                                 "hparam/best_val_accuracy": best_val["accuracy"]}, run_name=".")
    writer.close()
    print(f"[{run_id}] done: best val macro-F1={best_f1:.4f} at epoch {best_epoch} "
          f"({summary['train_time_sec']:.0f}s) -> {ckpt_path}")
    return summary


if __name__ == "__main__":
    run(parse_args())
