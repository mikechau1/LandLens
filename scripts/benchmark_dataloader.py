"""Benchmark EuroSAT DataLoader throughput vs. model compute across worker counts and image sizes."""

import argparse
import gc
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torchvision

from landlens.config import ConfigError, load_config
from landlens.data.benchmark import measure_loader_throughput, measure_model_throughput
from landlens.data.dataset import DataError
from landlens.data.loaders import build_dataloaders


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark EuroSAT DataLoader throughput across worker counts and image sizes."
    )
    parser.add_argument(
        "--config",
        default="configs/base.yaml",
        help="Path to the YAML configuration file (default: configs/base.yaml).",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted config override (repeatable), e.g. -o train.batch_size=64",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional override for data.root (safe with Windows paths).",
    )
    parser.add_argument(
        "--split-path",
        default=None,
        help="Optional explicit split JSON path (defaults to splits/eurosat_70_15_15.json).",
    )
    parser.add_argument(
        "--stats-path",
        default=None,
        help="Optional explicit train-stats JSON path (defaults to splits/eurosat_train_stats.json).",
    )
    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=[0, 2, 4],
        help="Worker counts to benchmark (default: 0 2 4).",
    )
    parser.add_argument(
        "--image-sizes",
        nargs="+",
        type=int,
        default=[64, 224],
        help="Image sizes to benchmark (default: 64 224).",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=50,
        help="Maximum measured batches per configuration after warmup (default: 50).",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=1,
        help="Warmup batches excluded from steady-state timing (default: 1).",
    )
    parser.add_argument(
        "--model-steps",
        type=int,
        default=20,
        help="Forward+backward+SGD steps for reference ResNet-18 timing (0 to skip; default: 20).",
    )
    parser.add_argument(
        "--model-warmup",
        type=int,
        default=5,
        help="Warmup steps for reference ResNet-18 timing (default: 5).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device: auto, cpu, cuda, or cuda:N (default: auto).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write structured benchmark results as JSON.",
    )
    return parser


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=args.override)
        if args.data_root is not None:
            cfg = replace(cfg, data=replace(cfg.data, root=args.data_root))
        device = _resolve_device(args.device)
    except (ConfigError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"Benchmarking EuroSAT DataLoader on {device} ({device_name}) | "
        f"batch_size={cfg.train.batch_size} | max_batches={args.max_batches}"
    )

    model_throughputs: dict[int, float] = {}
    rows: list[dict[str, Any]] = []

    try:
        for image_size in args.image_sizes:
            model_ips: float | None = None
            if args.model_steps > 0:
                model = torchvision.models.resnet18(
                    weights=None,
                    num_classes=cfg.model.num_classes,
                )
                model_ips = measure_model_throughput(
                    model,
                    batch_size=cfg.train.batch_size,
                    image_size=image_size,
                    num_classes=cfg.model.num_classes,
                    device=device,
                    steps=args.model_steps,
                    warmup=args.model_warmup,
                )
                model_throughputs[image_size] = model_ips
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for num_workers in args.workers:
                cfg_run = replace(
                    cfg,
                    data=replace(
                        cfg.data,
                        image_size=image_size,
                        num_workers=num_workers,
                    ),
                )
                loaders = build_dataloaders(
                    cfg_run,
                    device=device,
                    split_path=args.split_path,
                    stats_path=args.stats_path,
                )
                metrics = measure_loader_throughput(
                    loaders.train,
                    device=device,
                    max_batches=args.max_batches,
                    warmup_batches=args.warmup_batches,
                )
                del loaders
                gc.collect()

                ratio = (metrics.images_per_sec / model_ips) if model_ips else None
                row: dict[str, Any] = {
                    "image_size": image_size,
                    "num_workers": num_workers,
                    "batch_size": cfg.train.batch_size,
                    **asdict(metrics),
                    "model_images_per_sec": model_ips,
                    "loader_to_model_ratio": ratio,
                }
                rows.append(row)

                ratio_str = (
                    f" | model={model_ips:7.1f} img/s | ratio={ratio:5.2f}x"
                    if model_ips is not None and ratio is not None
                    else ""
                )
                print(
                    f"  size={image_size:3d} | workers={num_workers} | "
                    f"batches={metrics.num_batches:3d} | images={metrics.num_images:5d} | "
                    f"time={metrics.seconds:6.3f}s | "
                    f"throughput={metrics.images_per_sec:8.1f} img/s | "
                    f"first_batch={metrics.first_batch_seconds:6.3f}s{ratio_str}"
                )
    except (ConfigError, DataError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": str(device),
            "device_name": device_name,
            "batch_size": cfg.train.batch_size,
            "max_batches": args.max_batches,
            "warmup_batches": args.warmup_batches,
            "model_throughputs": {str(k): v for k, v in model_throughputs.items()},
            "results": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote benchmark JSON to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
