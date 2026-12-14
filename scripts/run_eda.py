"""Run single-pass EuroSAT RGB exploratory data analysis and export artifacts and figures."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from landlens.data.eda import (
    build_duplicate_groups_payload,
    build_summary,
    class_hist_distance,
    confirm_pairs,
    find_exact_duplicates,
    find_near_duplicates,
    manifest_relpaths_sha256,
    plot_channel_histograms,
    plot_class_distribution,
    plot_class_similarity,
    plot_duplicate_examples,
    plot_sample_grid,
    scan_dataset,
    write_json,
)
from landlens.data.eurosat import CLASS_NAMES, image_dir, manifest_path, read_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_FILE = REPO_ROOT / "splits" / "eurosat_70_15_15.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic exploratory data analysis on the EuroSAT RGB dataset and "
            "export JSON summaries and PNG figures."
        )
    )
    parser.add_argument(
        "--root",
        default="data",
        help="Root directory containing eurosat/2750 and eurosat/manifest.csv (default: %(default)s).",
    )
    parser.add_argument(
        "--figures-dir",
        default="docs/crisp-dm/figures",
        help="Output directory for PNG figures (default: %(default)s).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="docs/crisp-dm/artifacts",
        help="Output directory for JSON EDA artifacts (default: %(default)s).",
    )
    parser.add_argument(
        "--splits",
        default=None,
        help=(
            "Optional split specification JSON for cross-split duplicate overlap reporting "
            "(defaults to splits/eurosat_70_15_15.json if present and matching)."
        ),
    )
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=2,
        help="Maximum 64-bit dHash Hamming distance for near-duplicate candidates (default: %(default)s).",
    )
    parser.add_argument(
        "--max-mae",
        type=float,
        default=4.0,
        help="Maximum pixel MAE on 0..255 scale to confirm a near-duplicate pair (default: %(default)s).",
    )
    parser.add_argument(
        "--flat-std",
        type=float,
        default=2.0,
        help="Grayscale std threshold on 0..255 scale below which a tile is considered flat (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic sample grid selection (default: %(default)s).",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip generating PNG figures and write only JSON artifacts.",
    )
    return parser


def _load_tile_rgb(img_root: Path, relpath: str) -> np.ndarray:
    with Image.open(img_root / relpath) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 <= args.max_hamming <= 63:
        print(
            f"Error: --max-hamming must be in [0, 63], got {args.max_hamming!r}",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(args.max_mae) or args.max_mae < 0.0:
        print(
            f"Error: --max-mae must be a finite number >= 0, got {args.max_mae!r}",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(args.flat_std) or args.flat_std < 0.0:
        print(
            f"Error: --flat-std must be a finite number >= 0, got {args.flat_std!r}",
            file=sys.stderr,
        )
        return 2

    root = Path(args.root)
    img_root = image_dir(root)
    mpath = manifest_path(root)

    if not img_root.is_dir() or not mpath.is_file():
        print(
            f"Error: EuroSAT dataset or manifest missing under {root} "
            f"(expected {img_root} and {mpath}).\n"
            f"Hint: run `uv run python scripts/download_data.py --root {root}` first.",
            file=sys.stderr,
        )
        return 1

    try:
        manifest = read_manifest(mpath)
        if manifest.empty:
            raise ValueError(f"Manifest {mpath} is empty")
        scan = scan_dataset(root, manifest=manifest, class_names=CLASS_NAMES, progress=False)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(
            f"Error: failed to load or scan EuroSAT dataset at {root}: {exc}\n"
            f"Hint: run `uv run python scripts/download_data.py --root {root} --verify-only` "
            "to inspect dataset integrity.",
            file=sys.stderr,
        )
        return 1

    manifest_relpaths = manifest["relpath"].tolist()
    digest = manifest_relpaths_sha256(manifest_relpaths)
    exact_groups = find_exact_duplicates(scan.pixel_hash, scan.relpaths)
    near_candidates = find_near_duplicates(scan.dhash, max_hamming=args.max_hamming)
    confirmed_near = confirm_pairs(
        near_candidates,
        load_fn=lambda idx: _load_tile_rgb(img_root, scan.relpaths[idx]),
        gray_std=scan.gray_std,
        max_mae=args.max_mae,
        flat_std=args.flat_std,
    )
    dist_matrix = class_hist_distance(scan.class_hist)

    split_path: Path | None = None
    if args.splits is not None:
        split_path = Path(args.splits)
    elif DEFAULT_SPLIT_FILE.is_file():
        split_path = DEFAULT_SPLIT_FILE

    summary = build_summary(
        scan,
        exact_groups=exact_groups,
        near_candidate_pairs=near_candidates,
        confirmed_near_pairs=confirmed_near,
        dist_matrix=dist_matrix,
        class_names=CLASS_NAMES,
        manifest_sha256=digest,
        manifest_relpaths=manifest_relpaths,
        max_hamming=args.max_hamming,
        max_mae=args.max_mae,
        flat_std=args.flat_std,
        split_path=split_path,
    )
    dup_payload = build_duplicate_groups_payload(
        exact_groups=exact_groups,
        confirmed_near_pairs=confirmed_near,
        relpaths=scan.relpaths,
        manifest_sha256=digest,
        max_hamming=args.max_hamming,
        max_mae=args.max_mae,
        flat_std=args.flat_std,
    )

    artifacts_dir = Path(args.artifacts_dir)
    summary_path = write_json(summary, artifacts_dir / "eda_summary.json")
    dup_path = write_json(dup_payload, artifacts_dir / "duplicate_groups.json")

    valid_relpaths = set(scan.relpaths)
    valid_manifest = manifest[manifest["relpath"].isin(valid_relpaths)].reset_index(drop=True)

    written_figures: list[Path] = []
    if not args.no_figures:
        figures_dir = Path(args.figures_dir)
        written_figures.extend(
            [
                plot_class_distribution(
                    summary["class_counts"],
                    figures_dir / "02-class-distribution.png",
                ),
                plot_sample_grid(
                    root,
                    valid_manifest,
                    figures_dir / "02-sample-grid.png",
                    per_class=8,
                    seed=args.seed,
                    class_names=CLASS_NAMES,
                ),
                plot_channel_histograms(
                    scan.class_hist,
                    figures_dir / "02-channel-histograms.png",
                    class_names=CLASS_NAMES,
                ),
                plot_class_similarity(
                    dist_matrix,
                    figures_dir / "02-class-similarity.png",
                    class_names=CLASS_NAMES,
                ),
                plot_duplicate_examples(
                    root,
                    dup_payload["groups"],
                    figures_dir / "02-duplicate-examples.png",
                    max_groups=8,
                ),
            ]
        )

    dup_info = summary["duplicates"]
    print(
        f"EDA complete: {summary['num_scanned']}/{summary['num_images']} tiles scanned "
        f"(exact groups={dup_info['exact_group_count']}, "
        f"confirmed near pairs={dup_info['confirmed_near_pair_count']}, "
        f"combined groups={dup_info['combined_group_count']})."
    )
    print(f"Artifacts: {summary_path}, {dup_path}")
    if written_figures:
        print(f"Figures ({len(written_figures)}): {', '.join(str(p) for p in written_figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
