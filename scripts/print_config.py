"""Load a LandLens YAML config with optional CLI overrides and print the resolved config."""

import argparse
import sys
from collections.abc import Sequence

import yaml

from landlens.config import ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve a LandLens YAML config (with _base_ and overrides) and print it."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted config override (repeatable), e.g. -o optimizer.lr=3e-4",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=args.override)
    except ConfigError as exc:
        print(f"ConfigError: {exc}", file=sys.stderr)
        return 2

    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False), end="")
    print(f"# run_name: {cfg.run_name}")
    print(f"# run_dir: {cfg.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
