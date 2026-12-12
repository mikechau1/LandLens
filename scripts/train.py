"""Train one LandLens run from a YAML config (``landlens.training.train``)."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from landlens.config import ConfigError, load_config
from landlens.data import DataError
from landlens.models import ModelError
from landlens.training import TrainingError, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a LandLens model; selects the best epoch on validation macro F1."
    )
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted config override (repeatable), e.g. -o seed=1 -o data.train_fraction=0.1",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Continue from checkpoints/.../last.pt."
    )
    mode.add_argument(
        "--overwrite", action="store_true", help="Delete an existing run with the same name first."
    )
    parser.add_argument("--split-path", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--stats-path", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True)
    try:
        cfg = load_config(args.config, overrides=args.override)
        result = train(
            cfg,
            resume=args.resume,
            overwrite=args.overwrite,
            split_path=args.split_path,
            stats_path=args.stats_path,
        )
    except (ConfigError, DataError, ModelError, TrainingError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"# run_name: {cfg.run_name}")
    print(f"# best_epoch: {result.best_epoch}")
    print(f"# best_val_macro_f1: {result.best_val_macro_f1:.4f}")
    print(f"# epochs_completed: {result.epochs_completed} (stopped_early={result.stopped_early})")
    print(f"# run_dir: {result.run_dir}")
    print(f"# best_checkpoint: {result.best_checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
