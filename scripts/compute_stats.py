"""Compute or verify exact EuroSAT training-split RGB normalization statistics."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from landlens.config import Config
from landlens.data.splits import (
    DEFAULT_SPLIT_PATH,
    SplitError,
    default_image_dir,
    load_split_spec,
    scan_manifest,
)
from landlens.data.stats import (
    DEFAULT_STATS_PATH,
    REPO_ROOT,
    StatsError,
    compute_train_stats,
    dumps_stats,
    load_stats,
    save_stats,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute or verify exact training-split RGB channel statistics for EuroSAT."
    )
    parser.add_argument(
        "--data-root",
        default=Config().data.root,
        help="Root data directory (used when --image-dir is not set).",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Optional explicit path to the EuroSAT RGB class-folder image directory.",
    )
    parser.add_argument(
        "--splits",
        default=str(DEFAULT_SPLIT_PATH),
        help="Path to the committed split specification JSON.",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_STATS_PATH),
        help="Path to write (or --check against) the training-split statistics JSON.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Recompute stats and verify canonical provenance and exact moments against --out "
            "(exit 0 match, 1 drift, 2 error)."
        ),
    )
    return parser


def _format_split_file(splits_arg: str) -> str:
    path = Path(splits_arg)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return path.name
    return path.as_posix()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        image_dir = (
            Path(args.image_dir)
            if args.image_dir is not None
            else Path(default_image_dir(args.data_root))
        )
        manifest = scan_manifest(image_dir)
        spec = load_split_spec(args.splits)
        computed = compute_train_stats(
            spec,
            manifest,
            image_dir,
            split_file=_format_split_file(args.splits),
        )
    except (SplitError, StatsError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        out_path = Path(args.out)
        try:
            existing = load_stats(out_path)
            existing_bytes = out_path.read_bytes()
        except (StatsError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        expected_bytes = dumps_stats(computed).encode("utf-8")
        if existing_bytes != expected_bytes:
            print(
                f"Stats drift detected against {out_path}:\n"
                f"  existing seed={existing.split_seed}, manifest={existing.manifest_sha256}, "
                f"train_indices={existing.train_indices_sha256}, "
                f"sum={existing.sums}, sum_sq={existing.sums_sq}\n"
                f"  computed seed={computed.split_seed}, manifest={computed.manifest_sha256}, "
                f"train_indices={computed.train_indices_sha256}, "
                f"sum={computed.sums}, sum_sq={computed.sums_sq}",
                file=sys.stderr,
            )
            return 1

        print(f"OK: {out_path} matches recomputed train stats ({computed.num_images} images).")
        return 0

    try:
        out_path = save_stats(computed, args.out)
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Wrote {out_path} ({computed.num_images} train images): "
        f"mean={computed.mean}, std={computed.std}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
