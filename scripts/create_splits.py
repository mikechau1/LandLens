"""Generate or verify the deterministic stratified train/val/test split and nested subsets."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from landlens.config import Config
from landlens.data.splits import (
    DEFAULT_SPLIT_PATH,
    DEFAULT_SUBSET_PERCENTS,
    SPLIT_NAMES,
    SplitError,
    SplitSpec,
    build_split_spec,
    default_image_dir,
    dumps_split_spec,
    save_split_spec,
    scan_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    cfg = Config()
    parser = argparse.ArgumentParser(
        description=(
            "Generate or verify the deterministic stratified train/val/test split and "
            "nested training subsets JSON for LandLens."
        )
    )
    parser.add_argument(
        "--data-root",
        default=cfg.data.root,
        help=f"Root directory containing eurosat/2750 (default: {cfg.data.root}).",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Explicit directory of class folders (overrides --data-root/eurosat/2750).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.data.split_seed,
        help=f"Deterministic split seed (default: {cfg.data.split_seed}).",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=list(cfg.data.split_ratios),
        metavar=("TRAIN", "VAL", "TEST"),
        help=f"Train/val/test ratios summing to 1 (default: {list(cfg.data.split_ratios)}).",
    )
    parser.add_argument(
        "--percents",
        type=int,
        nargs="+",
        default=list(DEFAULT_SUBSET_PERCENTS),
        metavar="PCT",
        help=(
            "Nested training subset percentages in [1, 100] "
            f"(default: {list(DEFAULT_SUBSET_PERCENTS)})."
        ),
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_SPLIT_PATH),
        help=f"Output JSON path (default: {DEFAULT_SPLIT_PATH}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate in memory and verify byte-for-byte match against --out without writing.",
    )
    return parser


def _print_summary(spec: SplitSpec, out_path: Path, size_bytes: int) -> None:
    print(f"Split file:      {out_path} ({size_bytes / 1024:.1f} KB)")
    print(f"Manifest SHA256: {spec.manifest_sha256}")
    print(f"Total samples:   {spec.num_samples} across {len(spec.classes)} classes")
    sizes = ", ".join(f"{name}={len(spec.splits[name])}" for name in SPLIT_NAMES)
    print(f"Split sizes:     {sizes}")

    subset_pcts = sorted(spec.subsets.keys())
    subset_parts = [f"{pct}%={len(spec.subsets[pct])}" for pct in subset_pcts]
    subset_parts.append(f"100%={len(spec.splits['train'])}")
    print(f"Train subsets:   {', '.join(subset_parts)}")

    per_split_counts: dict[str, list[int]] = {name: [0] * len(spec.classes) for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        for idx in spec.splits[name]:
            per_split_counts[name][spec.label_of(idx)] += 1

    per_subset_counts: dict[int, list[int]] = {pct: [0] * len(spec.classes) for pct in subset_pcts}
    for pct in subset_pcts:
        for idx in spec.subsets[pct]:
            per_subset_counts[pct][spec.label_of(idx)] += 1

    subset_header = " / ".join(f"{pct}%" for pct in subset_pcts)
    header_suffix = f" | subsets: {subset_header}" if subset_pcts else ""
    print(f"Per-class counts (total / train / val / test{header_suffix}):")
    for cls_idx, cls_name in enumerate(spec.classes):
        total = spec.class_counts[cls_idx]
        tr = per_split_counts["train"][cls_idx]
        va = per_split_counts["val"][cls_idx]
        te = per_split_counts["test"][cls_idx]
        sub_str = ""
        if subset_pcts:
            vals = " / ".join(f"{per_subset_counts[pct][cls_idx]:4d}" for pct in subset_pcts)
            sub_str = f" | {vals}"
        print(f"  {cls_name:<22s} {total:5d}  ({tr:4d} / {va:3d} / {te:3d}){sub_str}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_dir = (
        Path(args.image_dir) if args.image_dir is not None else default_image_dir(args.data_root)
    )
    ratios = (float(args.ratios[0]), float(args.ratios[1]), float(args.ratios[2]))

    try:
        manifest = scan_manifest(image_dir)
        spec = build_split_spec(
            manifest,
            ratios=ratios,
            seed=args.seed,
            percents=args.percents,
        )
        rendered = dumps_split_spec(spec)
    except SplitError as exc:
        print(f"SplitError: {exc}", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    rendered_bytes = rendered.encode("utf-8")

    if args.check:
        if not out_path.exists():
            print(f"SplitError: split file does not exist: {out_path}", file=sys.stderr)
            return 2
        try:
            existing = out_path.read_bytes()
        except OSError as exc:
            print(f"SplitError: cannot read {out_path}: {exc}", file=sys.stderr)
            return 2
        if existing != rendered_bytes:
            print(
                f"Drift detected: {out_path} does not match regenerated split "
                f"(manifest_sha256={spec.manifest_sha256}). "
                f"Re-run scripts/create_splits.py without --check to update.",
                file=sys.stderr,
            )
            return 1
        _print_summary(spec, out_path, len(rendered_bytes))
        print("Check passed: existing split file matches regenerated output.")
        return 0

    save_split_spec(spec, out_path)
    _print_summary(spec, out_path, len(rendered_bytes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
