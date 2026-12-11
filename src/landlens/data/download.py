"""Resilient, verified download and installation of the EuroSAT RGB dataset."""

import collections
import contextlib
import errno
import json
import math
import os
import shutil
import socket
import ssl
import stat
import urllib.error
import urllib.parse
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import torchvision
import torchvision.datasets
import torchvision.datasets.utils

import landlens
from landlens.data.eurosat import (
    CLASS_INFO,
    CLASS_NAMES,
    ClassInfo,
    DatasetVerificationError,
    ImageRecord,
    VerificationReport,
    _inspect_dataset,
    _sha256_file,
    eurosat_dir,
    image_dir,
    manifest_path,
    scan_records,
    verify_dataset,
    write_manifest,
)


@dataclass(frozen=True)
class Mirror:
    """Download mirror descriptor for EuroSAT RGB."""

    name: Literal["torchvision", "zenodo", "dfki"]
    url: str | None
    md5: str | None


MIRRORS: tuple[Mirror, ...] = (
    Mirror("torchvision", None, None),
    Mirror("zenodo", "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", None),
    Mirror("dfki", "https://madm.dfki.de/files/sentinel/EuroSAT.zip", None),
)

_MIRROR_BY_NAME: dict[str, Mirror] = {mirror.name: mirror for mirror in MIRRORS}
_ARCHIVE_SUFFIXES: tuple[str, ...] = (".zip", ".tar", ".tar.gz", ".tgz")

_FETCH_ERRORS = (
    urllib.error.URLError,
    ssl.SSLError,
    TimeoutError,
    ConnectionError,
    OSError,
    zipfile.BadZipFile,
    RuntimeError,
    DatasetVerificationError,
)


class DownloadError(RuntimeError):
    """Raised when every configured EuroSAT download mirror fails."""

    def __init__(self, message: str, *, attempts: Sequence[tuple[str, str]] = ()) -> None:
        self.attempts: list[tuple[str, str]] = list(attempts)
        super().__init__(message)


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of ensuring or installing the EuroSAT RGB dataset."""

    root: Path
    source: str
    skipped: bool
    archive_sha256: str | None
    report: VerificationReport


def _handle_remove_readonly(
    func: Callable[[str], object],
    path_str: str,
    exc: BaseException,
) -> None:
    """Clear Windows read-only attributes and retry deletion during ``shutil.rmtree``."""
    del exc
    os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
    func(path_str)


def _rmtree(path: Path) -> None:
    """Windows-safe recursive directory removal handling read-only files."""
    if path.exists():
        shutil.rmtree(path, onexc=_handle_remove_readonly)


@contextlib.contextmanager
def _socket_timeout(timeout: float) -> Iterator[None]:
    """Temporarily scope ``socket.setdefaulttimeout`` and always restore the prior value."""
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        yield
    finally:
        socket.setdefaulttimeout(previous)


def find_class_root(
    extract_dir: Path,
    class_names: Sequence[str] = CLASS_NAMES,
    max_depth: int = 3,
) -> Path:
    """Locate the directory whose immediate subdirectories contain all ``class_names``."""
    root = Path(extract_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Extraction directory does not exist: {root}")
    expected = set(class_names)
    if not expected:
        raise ValueError("class_names must be non-empty")

    queue: collections.deque[tuple[Path, int]] = collections.deque([(root, 0)])
    while queue:
        current, depth = queue.popleft()
        subdirs = sorted((p for p in current.iterdir() if p.is_dir()), key=lambda p: p.name)
        if expected.issubset({p.name for p in subdirs}):
            return current
        if depth < max_depth:
            for sub in subdirs:
                queue.append((sub, depth + 1))

    raise FileNotFoundError(
        f"Could not locate EuroSAT class directories under {root} within max_depth={max_depth}"
    )


def _move_dir_into(src: Path, dst: Path, staging_parent: Path) -> None:
    """Move ``src`` to non-existent ``dst`` atomically on the same volume, with EXDEV fallback."""
    try:
        os.replace(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        temp_copy = staging_parent / f".install-{uuid.uuid4().hex}"
        try:
            shutil.copytree(src, temp_copy)
            os.replace(temp_copy, dst)
        except Exception:
            _rmtree(temp_copy)
            raise
        _rmtree(src)


def install_from_dir(
    extract_dir: Path,
    root: str | Path,
    *,
    force: bool = False,
    class_info: ClassInfo = CLASS_INFO,
) -> Path:
    """Install an extracted EuroSAT class tree into ``<root>/eurosat/2750`` safely."""
    class_root = find_class_root(Path(extract_dir), class_names=class_info.names)
    base = eurosat_dir(root)
    base.mkdir(parents=True, exist_ok=True)
    target = image_dir(root)

    if target.exists() and class_root.resolve() == target.resolve():
        return target

    if target.exists():
        if not force:
            raise FileExistsError(
                f"Dataset directory already exists: {target} (pass force=True to replace)"
            )
        backup = base / "2750.old"
        _rmtree(backup)
        os.replace(target, backup)
        try:
            _move_dir_into(class_root, target, base)
        except Exception:
            if not target.exists() and backup.exists():
                os.replace(backup, target)
            raise
        _rmtree(backup)
    else:
        _move_dir_into(class_root, target, base)

    return target


def _write_manifest_atomic(records: Sequence[ImageRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_manifest(records, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return path


def _write_download_info(
    root: Path,
    *,
    source: str,
    url: str | None,
    archive_sha256: str | None,
    class_info: ClassInfo,
) -> Path:
    info_path = eurosat_dir(root) / "download_info.json"
    info_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": source,
        "url": url,
        "archive_sha256": archive_sha256,
        "torchvision_version": torchvision.__version__,
        "landlens_version": landlens.__version__,
        "downloaded_at": datetime.now(UTC).isoformat(),
        "class_to_idx": dict(class_info.class_to_idx),
    }
    tmp_path = info_path.with_name(f".{info_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp_path, info_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return info_path


def _find_archive_sha256(staging: Path) -> str | None:
    """Hash the first downloaded archive file found under ``staging``, if any."""
    candidates: list[Path] = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name.lower().endswith(_ARCHIVE_SUFFIXES):
            candidates.append(path)
    if not candidates:
        return None
    return _sha256_file(candidates[0])


def _verify_and_install_staged(
    staging: Path,
    root: Path,
    *,
    force: bool,
    class_info: ClassInfo,
    hash_files: bool,
) -> tuple[VerificationReport, list[ImageRecord]]:
    """Verify staged files before atomically replacing ``<root>/eurosat/2750``."""
    class_root = find_class_root(staging, class_names=class_info.names)
    verify_root = staging.parent / f".verify-{uuid.uuid4().hex}"
    verify_eurosat = verify_root / "eurosat"
    try:
        verify_eurosat.mkdir(parents=True, exist_ok=True)
        os.replace(class_root, verify_eurosat / "2750")
        report, records = _inspect_dataset(
            verify_root,
            class_info=class_info,
            check_torchvision_order=True,
            hash_files=hash_files,
        )
        if not report.ok:
            raise DatasetVerificationError(report)
        install_from_dir(verify_eurosat, root, force=force, class_info=class_info)
        return report, records
    finally:
        _rmtree(verify_root)


def install_from_archive(
    archive: str | Path,
    root: str | Path,
    *,
    force: bool = False,
    class_info: ClassInfo = CLASS_INFO,
    hash_files: bool = True,
) -> DownloadResult:
    """Extract, verify, and install EuroSAT RGB from a local archive file."""
    archive_path = Path(archive)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    root_path = Path(root)
    if image_dir(root_path).exists() and not force:
        raise FileExistsError(
            f"Dataset directory already exists: {image_dir(root_path)} (pass force=True to replace)"
        )

    archive_sha256 = _sha256_file(archive_path)
    staging_root = eurosat_dir(root_path) / ".staging"
    staging = staging_root / f"archive-{uuid.uuid4().hex}"
    try:
        extract_dir = staging / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        torchvision.datasets.utils.extract_archive(str(archive_path), to_path=str(extract_dir))
        report, records = _verify_and_install_staged(
            extract_dir,
            root_path,
            force=force,
            class_info=class_info,
            hash_files=hash_files,
        )
        _write_manifest_atomic(records, manifest_path(root_path))
        _write_download_info(
            root_path,
            source="archive",
            url=None,
            archive_sha256=archive_sha256,
            class_info=class_info,
        )
        return DownloadResult(
            root=root_path,
            source="archive",
            skipped=False,
            archive_sha256=archive_sha256,
            report=report,
        )
    finally:
        _rmtree(staging)
        with contextlib.suppress(OSError):
            staging_root.rmdir()


def fetch_torchvision(mirror: Mirror, staging: Path, *, timeout: float = 60.0) -> None:
    """Download EuroSAT RGB into ``staging`` via ``torchvision.datasets.EuroSAT``."""
    del mirror
    staging.mkdir(parents=True, exist_ok=True)
    with _socket_timeout(timeout):
        torchvision.datasets.EuroSAT(root=str(staging), download=True)


def fetch_url(mirror: Mirror, staging: Path, *, timeout: float = 60.0) -> None:
    """Download and extract a EuroSAT RGB archive from ``mirror.url`` into ``staging``."""
    if not mirror.url:
        raise ValueError(f"Mirror {mirror.name!r} has no download URL")
    staging.mkdir(parents=True, exist_ok=True)
    filename = Path(urllib.parse.urlparse(mirror.url).path).name or f"{mirror.name}.zip"
    with _socket_timeout(timeout):
        torchvision.datasets.utils.download_url(
            mirror.url,
            root=str(staging),
            filename=filename,
            md5=mirror.md5,
        )
    extract_dir = staging / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    torchvision.datasets.utils.extract_archive(str(staging / filename), to_path=str(extract_dir))


def _format_download_error(attempts: Sequence[tuple[str, str]]) -> str:
    lines = ["Failed to download and verify EuroSAT RGB from all attempted sources:"]
    for source, err in attempts:
        lines.append(f"  - {source}: {err}")
    lines.extend(
        [
            "",
            "Next steps:",
            "  1. Download EuroSAT_RGB.zip manually in a browser from one of:",
            f"     - Zenodo: {_MIRROR_BY_NAME['zenodo'].url}",
            f"     - DFKI:   {_MIRROR_BY_NAME['dfki'].url}",
            "  2. Install the downloaded file locally:",
            "     uv run python scripts/download_data.py --archive PATH",
            "  3. Behind a corporate proxy/TLS inspector, point Python to your CA bundle via",
            "     SSL_CERT_FILE=/path/to/ca-bundle.pem (do not disable SSL verification).",
        ]
    )
    return "\n".join(lines)


def ensure_dataset(
    root: str | Path,
    *,
    sources: Sequence[str] = ("torchvision", "zenodo", "dfki"),
    force: bool = False,
    fetchers: Mapping[str, Callable[[Mirror, Path], None]] | None = None,
    timeout: float = 60.0,
    class_info: ClassInfo = CLASS_INFO,
    hash_files: bool = True,
) -> DownloadResult:
    """Ensure a verified EuroSAT RGB dataset and manifest exist under ``root``."""
    if not sources:
        raise ValueError("sources must contain at least one mirror name")
    unknown = [src for src in sources if src not in _MIRROR_BY_NAME]
    if unknown:
        raise ValueError(
            f"Unknown dataset source(s): {unknown}; expected subset of {list(_MIRROR_BY_NAME)}"
        )
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")

    root_path = Path(root)
    if image_dir(root_path).exists() and not force:
        existing_report = verify_dataset(root_path, class_info=class_info, hash_files=hash_files)
        if existing_report.ok:
            if not manifest_path(root_path).is_file():
                records = scan_records(root_path, class_info=class_info, hash_files=hash_files)
                _write_manifest_atomic(records, manifest_path(root_path))
            return DownloadResult(
                root=root_path,
                source="existing",
                skipped=True,
                archive_sha256=None,
                report=existing_report,
            )

    default_fetchers: dict[str, Callable[[Mirror, Path], None]] = {
        "torchvision": lambda mirror, staging: fetch_torchvision(mirror, staging, timeout=timeout),
        "zenodo": lambda mirror, staging: fetch_url(mirror, staging, timeout=timeout),
        "dfki": lambda mirror, staging: fetch_url(mirror, staging, timeout=timeout),
    }

    staging_root = eurosat_dir(root_path) / ".staging"
    attempts: list[tuple[str, str]] = []

    try:
        for source_name in sources:
            mirror = _MIRROR_BY_NAME[source_name]
            fetcher = (
                fetchers[source_name]
                if fetchers is not None and source_name in fetchers
                else default_fetchers[source_name]
            )
            staging = staging_root / source_name
            _rmtree(staging)
            staging.mkdir(parents=True, exist_ok=True)
            try:
                fetcher(mirror, staging)
                archive_sha256 = _find_archive_sha256(staging)
                report, records = _verify_and_install_staged(
                    staging,
                    root_path,
                    force=True,
                    class_info=class_info,
                    hash_files=hash_files,
                )
                _write_manifest_atomic(records, manifest_path(root_path))
                _write_download_info(
                    root_path,
                    source=source_name,
                    url=mirror.url,
                    archive_sha256=archive_sha256,
                    class_info=class_info,
                )
                return DownloadResult(
                    root=root_path,
                    source=source_name,
                    skipped=False,
                    archive_sha256=archive_sha256,
                    report=report,
                )
            except _FETCH_ERRORS as exc:
                attempts.append((source_name, f"{type(exc).__name__}: {exc}"))
            finally:
                _rmtree(staging)
    finally:
        with contextlib.suppress(OSError):
            staging_root.rmdir()

    raise DownloadError(_format_download_error(attempts), attempts=attempts)
