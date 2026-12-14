"""Build the Hugging Face Space package in ``deploy/huggingface-space/``.

``README.md``, ``requirements.txt`` and ``app.py`` there are written by hand. This script copies
in the only other files the app needs, replacing the previous copies.
"""

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_DIR = REPO_ROOT / "deploy" / "huggingface-space"
STATIC = ("README.md", "requirements.txt", "app.py")
GENERATED = ("src", "scripts", "calibration", "examples")

# Exactly the modules that scripts/app.py imports (checked by tests/test_space.py).
MODULES = (
    "__init__.py",
    "_validation.py",
    "config.py",
    "inference.py",
    "interpret.py",
    "metrics.py",
    "naming.py",
    "seed.py",
    "tracking.py",
    "training.py",
    "data/__init__.py",
    "data/class_names.json",
    "data/dataset.py",
    "data/eurosat.py",
    "data/loaders.py",
    "data/splits.py",
    "data/stats.py",
    "data/transforms.py",
    "models/__init__.py",
    "models/factory.py",
    "models/resnet.py",
    "models/smallcnn.py",
)


def package_files() -> list[str]:
    """Repository-relative paths of the copied files."""
    samples = sorted(p.relative_to(REPO_ROOT).as_posix() for p in REPO_ROOT.glob("examples/*.jpg"))
    return [
        *(f"src/landlens/{name}" for name in MODULES),
        "scripts/app.py",
        "calibration/calibration_frozen.json",
        *samples,
    ]


def build(out: Path) -> list[str]:
    for name in GENERATED:
        shutil.rmtree(out / name, ignore_errors=True)
    files = package_files()
    for name in files:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, target)
    if out.resolve() != SPACE_DIR.resolve():
        for name in STATIC:
            shutil.copyfile(SPACE_DIR / name, out / name)
    return sorted([*files, *STATIC])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=SPACE_DIR)
    out = parser.parse_args(argv).out_dir
    files = build(out)
    size = sum((out / name).stat().st_size for name in files)
    print(f"# {len(files)} files, {size / 1024:.0f} KB -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
