"""Aggregate ablation metrics.json files into CSV tables and report figures (M4-03)."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from landlens.aggregate import AggregationError, aggregate

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Which evaluation to aggregate ('test' only after all runs are frozen).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Default: results/<split>/ in the repo."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or REPO_ROOT / "results" / args.split
    try:
        report = aggregate(args.runs_dir, out_dir, args.split)
    except AggregationError as exc:
        print(f"AggregationError: {exc}", file=sys.stderr)
        return 2
    print(f"# aggregated {report['runs']} runs into {report['cells']} cells -> {report['out_dir']}")
    for cell in report["incomplete"]:
        print(f"# incomplete cell (n={cell['n']}): {cell}")
    for figure in report["figures"]:
        print(f"# figure: {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
