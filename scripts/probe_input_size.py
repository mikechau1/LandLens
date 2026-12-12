"""Probe ResNet-18 input resolution: CPU latency, Grad-CAM map size, and short fine-tune F1.

Supports the M3-02 input-size decision (native 64x64 vs upsampled tiles). Latency is
measured single-tile on CPU with a fixed thread count (default 2, matching the Phase 1
"2 vCPU" serving target). The accuracy probe briefly fine-tunes the ImageNet-pretrained
model on a training subset and reports validation macro F1 (never the test split). It is a
quick directional probe, not a substitute for the M3-06 baselines.

Example:
    uv run python scripts/probe_input_size.py --sizes 64 128 224 --epochs 5 \\
        --train-fraction 0.1 --json-out docs/crisp-dm/artifacts/resnet18_input_size_probe.json
"""

import argparse
import json
import platform
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from landlens.config import Config, load_config
from landlens.data import build_dataloaders
from landlens.models import build_model, build_resnet18
from landlens.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def _percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def measure_latency(size: int, *, threads: int, iters: int, warmup: int) -> dict[str, Any]:
    """Single-tile CPU latency for forward (predict) and forward+backward (Grad-CAM proxy)."""
    torch.set_num_threads(threads)
    model = build_resnet18(pretrained=False).eval()
    x = torch.randn(1, 3, size, size)

    maps: dict[str, tuple[int, ...]] = {}

    def record(name: str):
        def hook(_module: nn.Module, _inputs: object, out: torch.Tensor) -> None:
            maps[name] = tuple(out.shape[-2:])

        return hook

    hooks = [getattr(model, n).register_forward_hook(record(n)) for n in ("layer3", "layer4")]
    with torch.no_grad():
        model(x)
    for hook in hooks:
        hook.remove()

    def time_ms(fn) -> list[float]:
        for _ in range(warmup):
            fn()
        out = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            out.append((time.perf_counter() - start) * 1000.0)
        return out

    def forward() -> None:
        with torch.no_grad():
            torch.softmax(model(x), dim=1)

    def forward_backward() -> None:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, int(logits.argmax())].backward()

    fwd = time_ms(forward)
    fwd_bwd = time_ms(forward_backward)
    return {
        "image_size": size,
        "threads": threads,
        "iters": iters,
        "forward_ms": {"p50": _percentile(fwd, 50), "p95": _percentile(fwd, 95)},
        "forward_backward_ms": {"p50": _percentile(fwd_bwd, 50), "p95": _percentile(fwd_bwd, 95)},
        "gradcam_map": {name: list(hw) for name, hw in maps.items()},
    }


def _evaluate(model: nn.Module, loader, device: torch.device) -> tuple[float, float]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(dim=1).cpu())
            targets.append(y)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(targets).numpy()
    return (
        float(f1_score(y_true, y_pred, average="macro", labels=list(range(10)), zero_division=0)),
        float(accuracy_score(y_true, y_pred)),
    )


def probe_accuracy(cfg: Config, device: torch.device) -> dict[str, Any]:
    """Fine-tune per ``cfg`` and report validation macro F1/accuracy after each epoch."""
    set_seed(cfg.seed, cfg.deterministic)
    loaders = build_dataloaders(cfg, device=device)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        start = time.perf_counter()
        for x, y in loaders.train:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        sched.step()
        train_s = time.perf_counter() - start
        val_f1, val_acc = _evaluate(model, loaders.val, device)
        history.append(
            {
                "epoch": epoch,
                "train_seconds": round(train_s, 2),
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
            }
        )
        print(
            f"  size={cfg.data.image_size} epoch={epoch} train_s={train_s:.1f} "
            f"val_macro_f1={val_f1:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )
    return {
        "image_size": cfg.data.image_size,
        "seed": cfg.seed,
        "train_fraction": cfg.data.train_fraction,
        "train_size": loaders.sizes()["train"],
        "val_size": loaders.sizes()["val"],
        "epochs": cfg.train.epochs,
        "best_val_macro_f1": max(h["val_macro_f1"] for h in history),
        "final_val_macro_f1": history[-1]["val_macro_f1"],
        "history": history,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "resnet18.yaml"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 224])
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for latency.")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-fraction", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda[:n] for fine-tuning.")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if any(s < 32 for s in args.sizes):
        print("error: --sizes must all be >= 32", file=sys.stderr)
        return 2

    default_threads = torch.get_num_threads()
    latency = []
    for size in args.sizes:
        row = measure_latency(size, threads=args.threads, iters=args.iters, warmup=args.warmup)
        latency.append(row)
        print(
            f"latency size={size}: forward p50/p95 = {row['forward_ms']['p50']:.1f}/"
            f"{row['forward_ms']['p95']:.1f} ms, forward+backward p50/p95 = "
            f"{row['forward_backward_ms']['p50']:.1f}/{row['forward_backward_ms']['p95']:.1f} ms, "
            f"maps = {row['gradcam_map']}",
            flush=True,
        )
    torch.set_num_threads(default_threads)

    accuracy = []
    if not args.skip_accuracy:
        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)
        for seed in args.seeds:
            for size in args.sizes:
                cfg = load_config(
                    args.config,
                    overrides=[
                        f"seed={seed}",
                        f"data.image_size={size}",
                        f"data.train_fraction={args.train_fraction}",
                        f"train.epochs={args.epochs}",
                        f"train.device={device.type}",
                    ],
                )
                accuracy.append(probe_accuracy(cfg, device))

    result = {
        "environment": {
            "torch": torch.__version__,
            "platform": f"{platform.system()} {platform.machine()}",
            "processor": platform.processor(),
            "torch_threads": torch.get_num_threads(),
            "cuda_device": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        },
        "latency": latency,
        "accuracy": accuracy,
        "summary": {
            str(size): {
                "mean_best_val_macro_f1": statistics.fmean(
                    r["best_val_macro_f1"] for r in accuracy if r["image_size"] == size
                )
            }
            for size in args.sizes
            if any(r["image_size"] == size for r in accuracy)
        },
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
