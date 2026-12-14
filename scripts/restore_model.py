"""Restore the final checkpoint and its frozen calibration from the Kaggle output archive.

Extracts exactly two files to the paths the app expects and verifies them. Existing files are
kept if they are the frozen ones and never overwritten otherwise.
"""

import argparse
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from landlens.inference import (
    DEFAULT_CALIBRATION,
    DEFAULT_CHECKPOINT,
    REPO_ROOT,
    ArtifactError,
    verify_artifacts,
)

CHECKPOINT_MEMBER = "checkpoints/ablation/resnet18_aug-on_frac-100_seed-0/best.pt"
CALIBRATION_MEMBER = "calibration/calibration_frozen.json"


def restore(archive: Path) -> None:
    targets = {DEFAULT_CHECKPOINT: CHECKPOINT_MEMBER, DEFAULT_CALIBRATION: CALIBRATION_MEMBER}
    missing = [path for path in targets if not path.exists()]
    if missing:
        if not archive.is_file():
            raise ArtifactError(f"archive not found: {archive}")
        with zipfile.ZipFile(archive) as zf:
            for path in missing:
                data = zf.read(targets[path])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                print(f"# restored {path}")
    verify_artifacts(*targets)
    print("# checkpoint and calibration verified")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=REPO_ROOT.parent / "landlens_final_test_outputs.zip"
    )
    try:
        restore(parser.parse_args(argv).archive)
    except (ArtifactError, KeyError, zipfile.BadZipFile) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
