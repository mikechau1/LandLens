"""EuroSAT RGB dataset metadata, verification, and deterministic manifest I/O."""

import csv
import hashlib
import importlib.resources
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import pandas as pd
import torchvision.datasets
from PIL import Image, UnidentifiedImageError

DATASET = "eurosat_rgb"
IMAGE_SIZE = 64
NUM_CHANNELS = 3
NUM_CLASSES = 10
NUM_IMAGES = 27_000

CONFUSABLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("AnnualCrop", "PermanentCrop"),
    ("Pasture", "HerbaceousVegetation"),
    ("Highway", "River"),
    ("Industrial", "Residential"),
    ("Forest", "HerbaceousVegetation"),
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "index",
    "relpath",
    "label",
    "class_name",
    "sha256",
    "width",
    "height",
    "mode",
)

_HASH_CHUNK_BYTES = 65_536


@dataclass(frozen=True)
class ClassInfo:
    """Canonical EuroSAT class names, display labels, and expected per-class tile counts."""

    names: tuple[str, ...]
    display_names: tuple[str, ...]
    expected_counts: Mapping[str, int]

    @property
    def class_to_idx(self) -> dict[str, int]:
        """Map each canonical class name to its sorted integer label index."""
        return {name: idx for idx, name in enumerate(self.names)}

    @property
    def total_expected(self) -> int:
        """Total expected number of tiles across all classes."""
        return sum(self.expected_counts.values())


def load_class_info(path: str | Path | None = None) -> ClassInfo:
    """Load and validate EuroSAT class metadata from package data or an explicit JSON path."""
    if path is None:
        raw_text = (
            importlib.resources.files("landlens.data")
            .joinpath("class_names.json")
            .read_text(encoding="utf-8")
        )
    else:
        raw_text = Path(path).read_text(encoding="utf-8")

    data: Any = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("class_names.json must contain a JSON object at top level")

    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ValueError(f"Unsupported class_names schema_version: {schema_version!r} (expected 1)")

    raw_names = data.get("class_names")
    if (
        not isinstance(raw_names, list)
        or not raw_names
        or not all(isinstance(name, str) and name.strip() for name in raw_names)
    ):
        raise ValueError("class_names must be a non-empty list of non-empty strings")
    if len(set(raw_names)) != len(raw_names):
        raise ValueError("class_names must not contain duplicate entries")
    if raw_names != sorted(raw_names):
        raise ValueError("class_names must be sorted in ascending lexicographical order")

    raw_display = data.get("display_names")
    if (
        not isinstance(raw_display, list)
        or len(raw_display) != len(raw_names)
        or not all(isinstance(name, str) and name.strip() for name in raw_display)
    ):
        raise ValueError("display_names must be a list of non-empty strings matching class_names")

    raw_counts = data.get("expected_counts")
    if not isinstance(raw_counts, dict):
        raise ValueError("expected_counts must be a JSON object mapping class names to counts")
    if set(raw_counts.keys()) != set(raw_names):
        raise ValueError("expected_counts keys must exactly match class_names")

    counts: dict[str, int] = {}
    for name in raw_names:
        count = raw_counts[name]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"expected_counts[{name!r}] must be a positive integer, got {count!r}")
        counts[name] = count

    return ClassInfo(
        names=tuple(raw_names),
        display_names=tuple(raw_display),
        expected_counts=MappingProxyType(counts),
    )


CLASS_INFO: ClassInfo = load_class_info()
CLASS_NAMES: tuple[str, ...] = CLASS_INFO.names
CLASS_TO_IDX: dict[str, int] = CLASS_INFO.class_to_idx


def eurosat_dir(root: str | Path) -> Path:
    """Return ``<root>/eurosat``."""
    return Path(root) / "eurosat"


def image_dir(root: str | Path) -> Path:
    """Return ``<root>/eurosat/2750`` (where class subdirectories live)."""
    return Path(root) / "eurosat" / "2750"


def manifest_path(root: str | Path) -> Path:
    """Return ``<root>/eurosat/manifest.csv``."""
    return Path(root) / "eurosat" / "manifest.csv"


@dataclass(frozen=True)
class ImageRecord:
    """Deterministic metadata for a single verified EuroSAT tile."""

    index: int
    relpath: str
    label: int
    class_name: str
    sha256: str
    width: int
    height: int
    mode: str


@dataclass
class VerificationReport:
    """Structured result of verifying an extracted EuroSAT RGB directory tree."""

    num_images: int
    class_counts: dict[str, int]
    missing_classes: list[str]
    extra_dirs: list[str]
    extra_files: list[str]
    corrupt: list[str]
    wrong_size: list[str]
    wrong_mode: list[str]
    count_mismatches: dict[str, tuple[int, int]]
    order_matches_torchvision: bool | None

    @property
    def ok(self) -> bool:
        """True iff every structural, image, count, and ordering check passed."""
        return (
            not self.missing_classes
            and not self.extra_dirs
            and not self.extra_files
            and not self.corrupt
            and not self.wrong_size
            and not self.wrong_mode
            and not self.count_mismatches
            and self.order_matches_torchvision is not False
        )

    def summary(self) -> str:
        """Return a concise human-readable verification summary."""
        status = "OK" if self.ok else "FAILED"
        lines = [
            f"EuroSAT verification {status}: {self.num_images} images across "
            f"{len(self.class_counts)} classes"
        ]
        if self.missing_classes:
            lines.append(f"  missing_classes ({len(self.missing_classes)}): {self.missing_classes}")
        if self.extra_dirs:
            lines.append(f"  extra_dirs ({len(self.extra_dirs)}): {self.extra_dirs[:5]}")
        if self.extra_files:
            lines.append(f"  extra_files ({len(self.extra_files)}): {self.extra_files[:5]}")
        if self.corrupt:
            lines.append(f"  corrupt ({len(self.corrupt)}): {self.corrupt[:5]}")
        if self.wrong_size:
            lines.append(f"  wrong_size ({len(self.wrong_size)}): {self.wrong_size[:5]}")
        if self.wrong_mode:
            lines.append(f"  wrong_mode ({len(self.wrong_mode)}): {self.wrong_mode[:5]}")
        if self.count_mismatches:
            formatted = ", ".join(
                f"{cls}={actual} (expected {expected})"
                for cls, (actual, expected) in sorted(self.count_mismatches.items())
            )
            lines.append(f"  count_mismatches: {formatted}")
        if self.order_matches_torchvision is False:
            lines.append("  order_matches_torchvision: False")
        return "\n".join(lines)


class DatasetVerificationError(RuntimeError):
    """Raised when EuroSAT dataset verification fails."""

    def __init__(self, report: VerificationReport, message: str | None = None) -> None:
        self.report = report
        super().__init__(message or report.summary())


def _is_ignored_file(name: str) -> bool:
    return name.startswith(".") or name == "Thumbs.db"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_image(path: Path) -> tuple[int, int, str]:
    """Decode and verify a JPEG tile with PIL, returning ``(width, height, mode)``."""
    with Image.open(path) as img:
        fmt = img.format
        if fmt != "JPEG":
            raise ValueError(f"Expected JPEG image format, got {fmt!r}")
        img.verify()
    with Image.open(path) as img:
        img.load()
        width, height = img.size
        mode = img.mode
    return width, height, mode


def _inspect_dataset(
    root: str | Path,
    *,
    class_info: ClassInfo = CLASS_INFO,
    check_torchvision_order: bool = True,
    hash_files: bool = True,
) -> tuple[VerificationReport, list[ImageRecord]]:
    """Single-pass verification and record scanning over ``image_dir(root)``."""
    root_path = Path(root)
    img_dir = image_dir(root_path)
    class_to_idx = class_info.class_to_idx

    if not img_dir.is_dir():
        report = VerificationReport(
            num_images=0,
            class_counts=dict.fromkeys(class_info.names, 0),
            missing_classes=list(class_info.names),
            extra_dirs=[],
            extra_files=[],
            corrupt=[],
            wrong_size=[],
            wrong_mode=[],
            count_mismatches={
                name: (0, class_info.expected_counts[name]) for name in class_info.names
            },
            order_matches_torchvision=None,
        )
        return report, []

    extra_dirs: list[str] = []
    extra_files: list[str] = []
    for entry in sorted(img_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            if entry.name not in class_to_idx:
                extra_dirs.append(entry.name)
        elif not _is_ignored_file(entry.name):
            extra_files.append(entry.name)

    missing_classes: list[str] = []
    corrupt: list[str] = []
    wrong_size: list[str] = []
    wrong_mode: list[str] = []
    class_counts: dict[str, int] = {}
    count_mismatches: dict[str, tuple[int, int]] = {}
    records: list[ImageRecord] = []

    for class_name in class_info.names:
        label = class_to_idx[class_name]
        class_dir = img_dir / class_name
        if not class_dir.is_dir():
            missing_classes.append(class_name)
            class_counts[class_name] = 0
            count_mismatches[class_name] = (0, class_info.expected_counts[class_name])
            continue

        actual = 0
        for entry in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if entry.is_dir():
                extra_dirs.append(PurePosixPath(class_name, entry.name).as_posix())
                continue
            if _is_ignored_file(entry.name):
                continue
            relpath = PurePosixPath(class_name, entry.name).as_posix()
            if entry.suffix.lower() != ".jpg":
                extra_files.append(relpath)
                continue

            actual += 1
            try:
                width, height, mode = _inspect_image(entry)
                sha256 = _sha256_file(entry) if hash_files else ""
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError):
                corrupt.append(relpath)
                continue

            if (width, height) != (IMAGE_SIZE, IMAGE_SIZE):
                wrong_size.append(relpath)
            if mode != "RGB":
                wrong_mode.append(relpath)

            records.append(
                ImageRecord(
                    index=len(records),
                    relpath=relpath,
                    label=label,
                    class_name=class_name,
                    sha256=sha256,
                    width=width,
                    height=height,
                    mode=mode,
                )
            )

        class_counts[class_name] = actual
        expected = class_info.expected_counts[class_name]
        if actual != expected:
            count_mismatches[class_name] = (actual, expected)

    order_matches_torchvision: bool | None = None
    if (
        check_torchvision_order
        and not missing_classes
        and not extra_dirs
        and not extra_files
        and not corrupt
        and not count_mismatches
        and records
    ):
        ds = torchvision.datasets.EuroSAT(root=str(root_path), download=False)
        resolved_img_dir = img_dir.resolve()
        tv_samples = [
            (
                PurePosixPath(
                    *Path(sample_path).resolve().relative_to(resolved_img_dir).parts
                ).as_posix(),
                target,
            )
            for sample_path, target in ds.samples
        ]
        our_samples = [(rec.relpath, rec.label) for rec in records]
        order_matches_torchvision = ds.class_to_idx == class_to_idx and tv_samples == our_samples

    report = VerificationReport(
        num_images=sum(class_counts.values()),
        class_counts=class_counts,
        missing_classes=missing_classes,
        extra_dirs=extra_dirs,
        extra_files=extra_files,
        corrupt=corrupt,
        wrong_size=wrong_size,
        wrong_mode=wrong_mode,
        count_mismatches=count_mismatches,
        order_matches_torchvision=order_matches_torchvision,
    )
    return report, records


def scan_records(
    root: str | Path,
    *,
    class_info: ClassInfo = CLASS_INFO,
    hash_files: bool = True,
) -> list[ImageRecord]:
    """Scan ``image_dir(root)`` in canonical order and verify each JPEG tile.

    Raises ``FileNotFoundError`` if ``image_dir(root)`` or a class directory is missing,
    and ``ValueError`` if any tile is corrupt, not 64x64, or not RGB.
    """
    img_dir = image_dir(root)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"EuroSAT image directory not found: {img_dir}")

    class_to_idx = class_info.class_to_idx
    records: list[ImageRecord] = []

    for class_name in class_info.names:
        label = class_to_idx[class_name]
        class_dir = img_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing EuroSAT class directory: {class_dir}")

        for entry in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or _is_ignored_file(entry.name):
                continue
            if entry.suffix.lower() != ".jpg":
                continue

            relpath = PurePosixPath(class_name, entry.name).as_posix()
            try:
                width, height, mode = _inspect_image(entry)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
                raise ValueError(f"Corrupt image {relpath}: {exc}") from exc

            if (width, height) != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(
                    f"Image {relpath} has size {(width, height)}, expected {(IMAGE_SIZE, IMAGE_SIZE)}"
                )
            if mode != "RGB":
                raise ValueError(f"Image {relpath} has mode {mode!r}, expected 'RGB'")

            sha256 = _sha256_file(entry) if hash_files else ""
            records.append(
                ImageRecord(
                    index=len(records),
                    relpath=relpath,
                    label=label,
                    class_name=class_name,
                    sha256=sha256,
                    width=width,
                    height=height,
                    mode=mode,
                )
            )

    return records


def verify_dataset(
    root: str | Path,
    *,
    class_info: ClassInfo = CLASS_INFO,
    check_torchvision_order: bool = True,
    hash_files: bool = True,
) -> VerificationReport:
    """Verify structure, image integrity, class counts, and torchvision sample order."""
    report, _ = _inspect_dataset(
        root,
        class_info=class_info,
        check_torchvision_order=check_torchvision_order,
        hash_files=hash_files,
    )
    return report


def write_manifest(records: Sequence[ImageRecord], path: str | Path) -> Path:
    """Write a deterministic UTF-8 LF CSV manifest and return its path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for rec in records:
            writer.writerow(
                (
                    rec.index,
                    rec.relpath,
                    rec.label,
                    rec.class_name,
                    rec.sha256,
                    rec.width,
                    rec.height,
                    rec.mode,
                )
            )
    return out_path


def read_manifest(root_or_path: str | Path) -> pd.DataFrame:
    """Read a EuroSAT CSV manifest from a data root or direct CSV path with stable dtypes."""
    candidate = Path(root_or_path)
    if candidate.is_file() or candidate.suffix.lower() == ".csv":
        csv_path = candidate
    elif (candidate / "manifest.csv").is_file():
        csv_path = candidate / "manifest.csv"
    else:
        csv_path = manifest_path(candidate)

    df = pd.read_csv(
        csv_path,
        dtype={
            "index": "int64",
            "relpath": str,
            "label": "int64",
            "class_name": str,
            "sha256": str,
            "width": "int64",
            "height": "int64",
            "mode": str,
        },
        keep_default_na=False,
    )
    missing_cols = [col for col in MANIFEST_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Manifest {csv_path} is missing required columns: {missing_cols}")
    return df


def verify_manifest_matches(
    root: str | Path,
    records: Sequence[ImageRecord],
    *,
    check_hashes: bool = True,
) -> tuple[bool, str]:
    """Check whether ``manifest_path(root)`` exists and matches ``records`` exactly."""
    csv_path = manifest_path(root)
    if not csv_path.is_file():
        return False, f"Manifest missing: {csv_path}"
    try:
        df = read_manifest(csv_path)
    except (OSError, ValueError) as exc:
        return False, f"Manifest unreadable: {exc}"

    if len(df) != len(records):
        return False, f"Manifest row count mismatch: {len(df)} != {len(records)}"

    for row, rec in zip(df.itertuples(index=False), records, strict=True):
        if (
            int(row.index) != rec.index
            or str(row.relpath) != rec.relpath
            or int(row.label) != rec.label
            or str(row.class_name) != rec.class_name
            or int(row.width) != rec.width
            or int(row.height) != rec.height
            or str(row.mode) != rec.mode
        ):
            return False, f"Manifest metadata mismatch at index {rec.index} ({rec.relpath})"
        if check_hashes and (not rec.sha256 or str(row.sha256) != rec.sha256):
            return False, f"Manifest SHA-256 mismatch at index {rec.index} ({rec.relpath})"

    return True, f"Manifest OK: {len(records)} rows verified"
