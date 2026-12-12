"""Evaluate a LandLens checkpoint on the validation (default) or held-out test split."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from landlens.config import ConfigError, load_config
from landlens.data import DataError
from landlens.evaluation import EvaluationError, evaluate_checkpoint
from landlens.models import ModelError
from landlens.training import BEST_CHECKPOINT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint and write metrics.json, confusion matrix and "
        "per-image predictions."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Path to a best.pt / last.pt file.")
    source.add_argument(
        "--config", help="Run config; evaluates checkpoints/<experiment>/<run_name>/best.pt."
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted override for --config (repeatable), e.g. -o seed=1",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Split to evaluate. Use 'test' only for final, frozen models.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda[:n].")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--stats-path", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.checkpoint is not None:
            if args.override:
                raise ConfigError("-o/--override requires --config")
            checkpoint = args.checkpoint
        else:
            checkpoint = load_config(args.config, overrides=args.override).checkpoint_dir
            checkpoint = checkpoint / BEST_CHECKPOINT
        result = evaluate_checkpoint(
            checkpoint,
            split=args.split,
            out_dir=args.out_dir,
            overwrite=args.overwrite,
            device=args.device,
            batch_size=args.batch_size,
            data_root=args.data_root,
            split_path=args.split_path,
            stats_path=args.stats_path,
        )
    except (ConfigError, DataError, ModelError, EvaluationError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    m = result.metrics
    print(f"# split: {result.split} ({m.num_samples} tiles)")
    print(f"# macro_f1: {m.macro_f1:.4f}  accuracy: {m.accuracy:.4f}  ece: {m.ece:.4f}")
    print(
        f"# nll: {result.nll:.4f}  worst_class_recall: {m.worst_class.name}={m.worst_class.recall:.4f}"
    )
    print(f"# out_dir: {result.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
