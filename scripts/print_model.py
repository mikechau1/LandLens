"""Build the model for a LandLens config and print its architecture and parameter count."""

import argparse
import sys
from collections.abc import Sequence

import torch

from landlens.config import ConfigError, load_config
from landlens.models import ModelError, build_model, count_parameters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a LandLens model from a YAML config and print its parameter count."
    )
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted config override (repeatable), e.g. -o model.dropout=0.5",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print only the parameter and shape summary, not the module tree.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=args.override)
        model = build_model(cfg)
    except (ConfigError, ModelError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    size = cfg.data.image_size
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, size, size))
    counts = count_parameters(model)

    if not args.summary_only:
        print(model)
    print(f"# model: {cfg.model.name}")
    print(f"# parameters: {counts.total:,} total, {counts.trainable:,} trainable")
    print(f"# input: (N, 3, {size}, {size}) -> output: (N, {out.shape[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
