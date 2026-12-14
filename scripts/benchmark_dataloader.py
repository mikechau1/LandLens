"""Benchmark EuroSAT DataLoader throughput vs. model compute across worker counts and image sizes."""

import argparse
import gc
import json
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import torch
import torchvision

from landlens.config import ConfigError, load_config
from landlens.data.benchmark import (
    LoaderThroughput,
    measure_loader_throughput,
    measure_model_throughput,
)
from landlens.data.dataset import DataError
from landlens.data.loaders import build_dataloaders


def _parse_warmup_arg(raw: str) -> int | Literal["auto"]:
    if raw == "auto":
        return "auto"
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"--warmup-batches must be 'auto' or an int >= 0, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"--warmup-batches must be 'auto' or an int >= 0, got {raw!r}")
    return value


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
        default=250,
        help="Maximum measured batches per repeat after warmup (default: 250).",
    )
    parser.add_argument(
        "--warmup-batches",
        default="auto",
        help="Warmup batches excluded from timing: 'auto' (num_workers*prefetch+1) or int >= 0 (default: auto).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated timing passes per configuration; reports median (default: 1).",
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


def _resolve_device(device_arg: str) -> tuple[torch.device, str]:
    if device_arg == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_arg)

    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"Requested device {device_arg!r}, but CUDA is not available.")
        count = torch.cuda.device_count()
        idx = 0 if dev.index is None else dev.index
        if idx < 0 or idx >= count:
            raise ValueError(
                f"Requested CUDA ordinal {idx}, but only {count} CUDA device(s) are available."
            )
        return dev, torch.cuda.get_device_name(dev)

    return dev, "CPU"


def _aggregate_repeats(runs: Sequence[LoaderThroughput]) -> LoaderThroughput:
    if len(runs) == 1:
        return runs[0]
    med_ips = float(statistics.median(r.images_per_sec for r in runs))
    med_sec = float(statistics.median(r.seconds for r in runs))
    med_first = float(statistics.median(r.first_batch_seconds for r in runs))
    return LoaderThroughput(
        num_images=runs[0].num_images,
        num_batches=runs[0].num_batches,
        seconds=med_sec,
        images_per_sec=med_ips,
        first_batch_seconds=med_first,
        warmup_batches=runs[0].warmup_batches,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.max_batches < 1:
            raise ValueError(f"--max-batches must be >= 1, got {args.max_batches!r}")
        if args.repeats < 1:
            raise ValueError(f"--repeats must be >= 1, got {args.repeats!r}")
        if args.model_steps < 0:
            raise ValueError(f"--model-steps must be >= 0, got {args.model_steps!r}")
        if args.model_warmup < 0:
            raise ValueError(f"--model-warmup must be >= 0, got {args.model_warmup!r}")
        warmup_arg = _parse_warmup_arg(str(args.warmup_batches))

        cfg = load_config(args.config, overrides=args.override)
        if args.data_root is not None:
            cfg = replace(cfg, data=replace(cfg.data, root=args.data_root))
        device, device_name = _resolve_device(args.device)
    except (ConfigError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Benchmarking EuroSAT DataLoader on {device} ({device_name}) | "
        f"batch_size={cfg.train.batch_size} | max_batches={args.max_batches} | "
        f"warmup={warmup_arg} | repeats={args.repeats}"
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
                repeat_runs: list[LoaderThroughput] = []
                for _ in range(args.repeats):
                    repeat_runs.append(
                        measure_loader_throughput(
                            loaders.train,
                            device=device,
                            max_batches=args.max_batches,
                            warmup_batches=warmup_arg,
                        )
                    )
                metrics = _aggregate_repeats(repeat_runs)
                del loaders
                gc.collect()

                ratio = (metrics.images_per_sec / model_ips) if model_ips else None
                row: dict[str, Any] = {
                    "image_size": image_size,
                    "num_workers": num_workers,
                    "batch_size": cfg.train.batch_size,
                    "repeats": args.repeats,
                    "repeat_images_per_sec": [round(r.images_per_sec, 2) for r in repeat_runs],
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
                    f"warmup={metrics.warmup_batches:2d} | batches={metrics.num_batches:3d} | "
                    f"images={metrics.num_images:5d} | time={metrics.seconds:6.3f}s | "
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
            "warmup_batches": warmup_arg,
            "repeats": args.repeats,
            "model_throughputs": {str(k): v for k, v in model_throughputs.items()},
            "results": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote benchmark JSON to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
