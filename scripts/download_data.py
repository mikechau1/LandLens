"""Download, install, or verify the EuroSAT RGB dataset."""

import argparse
import math
import sys
import zipfile
from collections.abc import Sequence

from landlens.config import Config
from landlens.data.download import (
    MIRRORS,
    DownloadError,
    ensure_dataset,
    install_from_archive,
)
from landlens.data.eurosat import (
    DatasetVerificationError,
    _inspect_dataset,
    verify_manifest_matches,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and verify the EuroSAT RGB dataset into <root>/eurosat/2750."
    )
    parser.add_argument(
        "--root",
        default=Config().data.root,
        help="Root directory for datasets (default: %(default)s).",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "torchvision", "zenodo", "dfki"),
        default="auto",
        help="Download mirror selection (default: %(default)s).",
    )
    parser.add_argument(
        "--archive",
        default=None,
        metavar="PATH",
        help="Install from a locally downloaded EuroSAT archive instead of fetching online.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download or re-install even if a valid dataset already exists.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing dataset on disk without downloading.",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="Skip SHA-256 hashing of individual tiles during verification and manifest generation.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Network socket timeout in seconds per mirror (default: %(default)s).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        print(
            f"Invalid --timeout: must be positive and finite, got {args.timeout!r}", file=sys.stderr
        )
        return 2

    if args.verify_only and (args.archive is not None or args.force or args.source != "auto"):
        print(
            "Invalid arguments: --verify-only cannot be combined with --archive, --force, or --source.",
            file=sys.stderr,
        )
        return 2

    if args.archive is not None and args.source != "auto":
        print("Invalid arguments: --archive cannot be combined with --source.", file=sys.stderr)
        return 2

    hash_files = not args.no_hash

    if args.verify_only:
        report, records = _inspect_dataset(
            args.root,
            check_torchvision_order=True,
            hash_files=hash_files,
        )
        if not report.ok:
            print(report.summary(), file=sys.stderr)
            return 1
        manifest_ok, manifest_msg = verify_manifest_matches(
            args.root,
            records,
            check_hashes=hash_files,
        )
        if not manifest_ok:
            print(report.summary(), file=sys.stderr)
            print(f"Manifest verification FAILED: {manifest_msg}", file=sys.stderr)
            return 1
        print(report.summary())
        print(manifest_msg)
        return 0

    if args.archive is not None:
        try:
            result = install_from_archive(
                args.archive,
                args.root,
                force=args.force,
                hash_files=hash_files,
            )
        except DatasetVerificationError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except (FileNotFoundError, FileExistsError, zipfile.BadZipFile, OSError, ValueError) as exc:
            print(f"Archive install failed: {exc}", file=sys.stderr)
            return 2

        print(f"Installed EuroSAT RGB from archive into {result.root}")
        print(result.report.summary())
        return 0

    sources = tuple(m.name for m in MIRRORS) if args.source == "auto" else (args.source,)
    try:
        result = ensure_dataset(
            args.root,
            sources=sources,
            force=args.force,
            timeout=args.timeout,
            hash_files=hash_files,
        )
    except DatasetVerificationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (DownloadError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    action = "Verified existing" if result.skipped else f"Downloaded ({result.source})"
    print(f"{action} EuroSAT RGB dataset at {result.root}")
    print(result.report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
