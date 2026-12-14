"""Run (or preview) the 36-run ablation grid plus the 6-run matched pretraining control."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from landlens.config import ConfigError
from landlens.sweep import SweepError, build_plan, describe_plan, filter_plan, run_sweep

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_throughput(values: Sequence[str]) -> dict[str, float]:
    rates: dict[str, float] = {}
    for item in values:
        model, sep, rate = item.partition("=")
        try:
            value = float(rate)
        except ValueError:
            value = -1.0
        if not sep or value <= 0:
            raise argparse.ArgumentTypeError(
                f"--throughput expects MODEL=IMAGES_PER_SEC, got {item!r}"
            )
        rates[model] = value
    return rates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and time estimate.")
    parser.add_argument("--no-control", action="store_true", help="Skip the 6 control runs.")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="GLOB",
        help="Run only matching experiment/run_name, e.g. 'ablation/resnet18_*frac-10_*'.",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override applied to every run, e.g. -o train.device=cuda -o data.num_workers=6",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Also evaluate the held-out test split (final reporting only, after freezing).",
    )
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--throughput",
        action="append",
        default=[],
        metavar="MODEL=IMG_PER_S",
        help="Dry-run speed assumption (train+val images/s) when no finished run measures it.",
    )
    parser.add_argument("--split-path", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--stats-path", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True)
    try:
        throughput = _parse_throughput(args.throughput)
        plan = build_plan(
            args.configs_dir, include_control=not args.no_control, extra_overrides=args.override
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    except (ConfigError, SweepError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    plan = filter_plan(plan, args.only)
    if not plan:
        print("No runs match --only.", file=sys.stderr)
        return 2

    if args.dry_run:
        rows, total, sources = describe_plan(plan, throughput)
        for row in rows:
            print(
                f"{row['status']:>8}  {row['group']:<7}  {row['name']:<52}  "
                f"{row['image_size']:>3}px  {row['epochs']:>3} ep  ~{row['estimate_seconds'] / 60:6.1f} min"
            )
        statuses = ("done", "evaluate", "resume", "restart", "new", "conflict")
        counts = {s: sum(r["status"] == s for r in rows) for s in statuses}
        print(f"# runs: {len(rows)} ({', '.join(f'{k}={v}' for k, v in counts.items())})")
        for row in rows:
            if row["status"] == "conflict":
                print(f"# CONFLICT {row['name']}: {row['reason']}")
        print(f"# throughput source: {', '.join(f'{m}={s}' for m, s in sorted(sources.items()))}")
        print(
            f"# estimated remaining training time (upper bound, no early stop): {total / 3600:.1f} h"
        )
        return 0

    try:
        outcomes = run_sweep(
            plan,
            eval_test=args.eval_test,
            stop_on_error=args.stop_on_error,
            split_path=args.split_path,
            stats_path=args.stats_path,
            progress=print,
        )
    except SweepError as exc:
        print(f"SweepError: {exc}", file=sys.stderr)
        return 2
    failed = [o for o in outcomes if o.result == "failed"]
    done = sum(o.result in ("completed", "skipped") for o in outcomes)
    busy = sum(o.result == "busy" for o in outcomes)
    print(f"# finished: {done}/{len(outcomes)} runs, busy: {busy}, failed: {len(failed)}")
    for o in failed:
        print(f"#   FAILED {o.name}: {o.error}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
