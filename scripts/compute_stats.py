"""Compute or verify exact EuroSAT training-split RGB normalization statistics."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from landlens.config import Config
from landlens.data.stats import (
    REPO_ROOT,
    StatsError,
    compute_train_stats,
    load_stats,
    save_stats,
)

DEFAULT_SPLITS_ARG = "splits/eurosat_70_15_15.json"
DEFAULT_OUT_ARG = "splits/eurosat_train_stats.json"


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
        default=DEFAULT_SPLITS_ARG,
        help="Path to the committed split specification JSON.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_ARG,
        help="Path to write (or --check against) the training-split statistics JSON.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Recompute stats and compare mean/std against --out (exit 0 match, 1 drift, 2 error).",
    )
    return parser


def _format_split_file(splits_arg: str) -> str:
    path = Path(splits_arg)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def _verify_manifest_against_spec(spec: Any, manifest: Any) -> None:
    verify_fn = getattr(spec, "verify_manifest", None)
    if callable(verify_fn):
        verify_fn(manifest)
        return
    spec_sha = getattr(spec, "manifest_sha256", None)
    manifest_sha = getattr(manifest, "sha256", getattr(manifest, "manifest_sha256", None))
    if spec_sha is not None and manifest_sha is not None and spec_sha != manifest_sha:
        raise StatsError(
            f"manifest sha256 mismatch: split spec expects {spec_sha!r}, got {manifest_sha!r}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from landlens.data.splits import default_image_dir, load_split_spec, scan_manifest

        image_dir = (
            Path(args.image_dir)
            if args.image_dir is not None
            else Path(default_image_dir(args.data_root))
        )
        manifest = scan_manifest(image_dir)
        spec = load_split_spec(args.splits)
        _verify_manifest_against_spec(spec, manifest)

        computed = compute_train_stats(
            spec,
            manifest,
            image_dir,
            split_file=_format_split_file(args.splits),
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        try:
            existing = load_stats(args.out)
        except StatsError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        mean_matches = all(
            math.isclose(a, b, rel_tol=1e-9)
            for a, b in zip(computed.mean, existing.mean, strict=True)
        )
        std_matches = all(
            math.isclose(a, b, rel_tol=1e-9)
            for a, b in zip(computed.std, existing.std, strict=True)
        )
        if not (mean_matches and std_matches):
            print(
                f"Stats drift detected against {args.out}:\n"
                f"  existing mean={existing.mean}, std={existing.std}\n"
                f"  computed mean={computed.mean}, std={computed.std}",
                file=sys.stderr,
            )
            return 1

        print(f"OK: {args.out} matches recomputed train stats ({computed.num_images} images).")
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
