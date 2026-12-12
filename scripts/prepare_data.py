"""Download EuroSAT RGB, create fixed stratified splits, and compute CNN normalization stats.

Usage (from the repo root):
    python scripts/prepare_data.py                      # download to data/, write splits/
    python scripts/prepare_data.py --data-dir /path/to/data --no-download
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=data.default_data_dir())
    parser.add_argument("--splits-dir", type=Path, default=data.default_splits_dir())
    parser.add_argument("--seed", type=int, default=data.SPLIT_SEED)
    parser.add_argument("--no-download", action="store_true", help="fail if data is missing")
    parser.add_argument("--skip-stats", action="store_true", help="only (re)write split CSVs")
    args = parser.parse_args()

    tables = data.make_split_files(args.data_dir, args.splits_dir, args.seed,
                                   download=not args.no_download)
    print(f"Image root: {data.find_image_root(args.data_dir)}")
    for name, df in tables.items():
        print(f"  {name:>9}: {len(df):>6} images")
    print(f"Split CSVs written to {args.splits_dir}")

    if not args.skip_stats:
        stats = data.make_norm_stats(args.data_dir, args.splits_dir)
        print(f"CNN normalization (train split, n={stats['n_images']}): "
              f"mean={stats['mean']} std={stats['std']}")


if __name__ == "__main__":
    main()
