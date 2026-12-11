"""Resilient, verified download and installation of the EuroSAT RGB dataset."""

import collections
import contextlib
import errno
import hashlib
import http.client
import json
import math
import os
import posixpath
import shutil
import socket
import ssl
import stat
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import torchvision
import torchvision.datasets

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
    verify_manifest_matches,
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
_DOWNLOAD_CHUNK_BYTES = 65_536
_REPLACE_MAX_ATTEMPTS = 10
_REPLACE_BASE_DELAY = 0.05
_REPLACE_MAX_DELAY = 0.5

_FETCH_ERRORS = (
    urllib.error.URLError,
    ssl.SSLError,
    http.client.HTTPException,
    TimeoutError,
    ConnectionError,
    OSError,
    zipfile.BadZipFile,
    tarfile.TarError,
    RuntimeError,
    ValueError,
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


def _rmtree_best_effort(path: Path) -> None:
    """Best-effort recursive cleanup that warns rather than masking install results."""
    if not path.exists():
        return
    for attempt in range(3):
        try:
            _rmtree(path)
            return
        except OSError as exc:
            if attempt < 2 and sys.platform == "win32":
                time.sleep(_REPLACE_BASE_DELAY * (attempt + 1))
                continue
            warnings.warn(f"Failed to clean up temporary path {path}: {exc}", stacklevel=2)
            return


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace`` with bounded backoff retries for transient Windows sharing locks."""
    attempts = _REPLACE_MAX_ATTEMPTS if sys.platform == "win32" else 1
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            delay = min(_REPLACE_BASE_DELAY * (2**attempt), _REPLACE_MAX_DELAY)
            time.sleep(delay)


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


def _validate_archive_member_path(raw_name: str) -> str:
    """Validate and normalize an archive member path, rejecting traversal or absolute paths."""
    if not raw_name or "\x00" in raw_name:
        raise ValueError(f"Invalid archive member name: {raw_name!r}")
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Unsafe absolute or drive-qualified archive member: {raw_name!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"Unsafe path traversal archive member: {raw_name!r}")
    clean = posixpath.normpath("/".join(parts)) if parts else ""
    if clean in ("", ".") or clean.startswith("../") or clean == "..":
        return ""
    return clean


def _safe_extract_archive(archive_path: Path, extract_dir: Path) -> None:
    """Safely extract a ``.zip`` or ``.tar`` archive after validating every member."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()
    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            seen_casefold: set[str] = set()
            members: list[tuple[zipfile.ZipInfo, str]] = []
            for info in zf.infolist():
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(f"Unsafe symlink member in zip archive: {info.filename!r}")
                clean = _validate_archive_member_path(info.filename)
                if not clean:
                    continue
                if not info.is_dir():
                    key = clean.casefold()
                    if key in seen_casefold:
                        raise ValueError(f"Duplicate/colliding archive member: {info.filename!r}")
                    seen_casefold.add(key)
                members.append((info, clean))

            resolved_root = extract_dir.resolve()
            for info, clean in members:
                target = (resolved_root / clean).resolve()
                if not target.is_relative_to(resolved_root):
                    raise ValueError(f"Archive member escapes target dir: {info.filename!r}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_fh, target.open("wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh, length=_DOWNLOAD_CHUNK_BYTES)
        return

    if name_lower.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive_path, mode="r:*") as tf:
            seen_casefold = set()
            for member in tf.getmembers():
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported non-file tar member: {member.name!r}")
                clean = _validate_archive_member_path(member.name)
                if not clean:
                    continue
                if member.isfile():
                    key = clean.casefold()
                    if key in seen_casefold:
                        raise ValueError(f"Duplicate/colliding tar member: {member.name!r}")
                    seen_casefold.add(key)
            tf.extractall(extract_dir, filter="data")
        return

    raise ValueError(
        f"Unsupported archive format: {archive_path.name!r} "
        f"(supported: {', '.join(_ARCHIVE_SUFFIXES)})"
    )


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that forbids downgrading HTTPS transfers to plaintext HTTP."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: Mapping[str, str],
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(
                f"Refusing non-HTTPS redirect to {newurl!r} (HTTPS is required)"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_https_only(
    url: str,
    dest: Path,
    *,
    timeout: float = 60.0,
    md5: str | None = None,
) -> Path:
    """Download ``url`` strictly over verified HTTPS (never falling back to HTTP)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Download URL must use https://, got {url!r}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    ssl_ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl_ctx),
        _HttpsOnlyRedirectHandler(),
    )
    req = urllib.request.Request(url, headers={"User-Agent": f"landlens/{landlens.__version__}"})
    md5_hash = hashlib.md5() if md5 is not None else None
    with opener.open(req, timeout=timeout) as resp, dest.open("wb") as out_fh:
        while chunk := resp.read(_DOWNLOAD_CHUNK_BYTES):
            out_fh.write(chunk)
            if md5_hash is not None:
                md5_hash.update(chunk)

    if md5 is not None and md5_hash is not None and md5_hash.hexdigest().lower() != md5.lower():
        with contextlib.suppress(OSError):
            dest.unlink()
        raise RuntimeError(
            f"MD5 checksum mismatch for {url}: expected {md5}, got {md5_hash.hexdigest()}"
        )
    return dest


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
        _replace_with_retry(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        temp_copy = staging_parent / f".install-{uuid.uuid4().hex}"
        try:
            shutil.copytree(src, temp_copy)
            _replace_with_retry(temp_copy, dst)
        except Exception:
            _rmtree_best_effort(temp_copy)
            raise
        _rmtree_best_effort(src)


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
        backup = base / f"2750.old-{uuid.uuid4().hex}"
        _replace_with_retry(target, backup)
        try:
            _move_dir_into(class_root, target, base)
        except Exception:
            if not target.exists() and backup.exists():
                with contextlib.suppress(OSError):
                    _replace_with_retry(backup, target)
            raise
        _rmtree_best_effort(backup)
    else:
        _move_dir_into(class_root, target, base)

    return target


def _write_manifest_atomic(records: Sequence[ImageRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_manifest(records, tmp_path)
        _replace_with_retry(tmp_path, path)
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
        _replace_with_retry(tmp_path, info_path)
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


def _publish_verified_dataset(
    staging: Path,
    root: Path,
    *,
    force: bool,
    source: str,
    url: str | None,
    archive_sha256: str | None,
    class_info: ClassInfo,
    hash_files: bool,
) -> VerificationReport:
    """Verify staged images, then publish ``2750/``, ``manifest.csv``, and ``download_info.json``.

    Keeps previous versions of all three artifacts until every publish step succeeds,
    restoring them on failure so images and metadata never drift out of sync.
    """
    class_root = find_class_root(staging, class_names=class_info.names)
    verify_root = staging.parent / f".verify-{uuid.uuid4().hex}"
    verify_eurosat = verify_root / "eurosat"
    base = eurosat_dir(root)
    base.mkdir(parents=True, exist_ok=True)
    target = image_dir(root)
    m_path = manifest_path(root)
    info_path = base / "download_info.json"

    tx_id = uuid.uuid4().hex
    backup_target = base / f"2750.old-{tx_id}"
    backup_manifest = base / f"manifest.csv.old-{tx_id}"
    backup_info = base / f"download_info.json.old-{tx_id}"
    moved_target = False
    moved_manifest = False
    moved_info = False

    try:
        verify_eurosat.mkdir(parents=True, exist_ok=True)
        _replace_with_retry(class_root, verify_eurosat / "2750")
        report, records = _inspect_dataset(
            verify_root,
            class_info=class_info,
            check_torchvision_order=True,
            hash_files=hash_files,
        )
        if not report.ok:
            raise DatasetVerificationError(report)

        if target.exists():
            if not force:
                raise FileExistsError(
                    f"Dataset directory already exists: {target} (pass force=True to replace)"
                )
            _replace_with_retry(target, backup_target)
            moved_target = True
        if m_path.is_file():
            _replace_with_retry(m_path, backup_manifest)
            moved_manifest = True
        if info_path.is_file():
            _replace_with_retry(info_path, backup_info)
            moved_info = True

        try:
            _move_dir_into(verify_eurosat / "2750", target, base)
            _write_manifest_atomic(records, m_path)
            _write_download_info(
                root,
                source=source,
                url=url,
                archive_sha256=archive_sha256,
                class_info=class_info,
            )
        except Exception:
            if target.exists():
                _rmtree_best_effort(target)
            if moved_target and backup_target.exists():
                with contextlib.suppress(OSError):
                    _replace_with_retry(backup_target, target)
            if m_path.exists():
                with contextlib.suppress(OSError):
                    m_path.unlink()
            if moved_manifest and backup_manifest.exists():
                with contextlib.suppress(OSError):
                    _replace_with_retry(backup_manifest, m_path)
            if info_path.exists():
                with contextlib.suppress(OSError):
                    info_path.unlink()
            if moved_info and backup_info.exists():
                with contextlib.suppress(OSError):
                    _replace_with_retry(backup_info, info_path)
            raise

        if moved_target:
            _rmtree_best_effort(backup_target)
        if moved_manifest:
            with contextlib.suppress(OSError):
                backup_manifest.unlink()
        if moved_info:
            with contextlib.suppress(OSError):
                backup_info.unlink()
        return report
    finally:
        _rmtree_best_effort(verify_root)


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
        _safe_extract_archive(archive_path, extract_dir)
        report = _publish_verified_dataset(
            extract_dir,
            root_path,
            force=force,
            source="archive",
            url=None,
            archive_sha256=archive_sha256,
            class_info=class_info,
            hash_files=hash_files,
        )
        return DownloadResult(
            root=root_path,
            source="archive",
            skipped=False,
            archive_sha256=archive_sha256,
            report=report,
        )
    finally:
        _rmtree_best_effort(staging)
        with contextlib.suppress(OSError):
            staging_root.rmdir()


def fetch_torchvision(mirror: Mirror, staging: Path, *, timeout: float = 60.0) -> None:
    """Download EuroSAT RGB into ``staging`` via ``torchvision.datasets.EuroSAT``."""
    del mirror
    staging.mkdir(parents=True, exist_ok=True)
    with _socket_timeout(timeout):
        torchvision.datasets.EuroSAT(root=str(staging), download=True)


def fetch_url(mirror: Mirror, staging: Path, *, timeout: float = 60.0) -> None:
    """Download over HTTPS-only and safely extract a EuroSAT RGB archive into ``staging``."""
    if not mirror.url:
        raise ValueError(f"Mirror {mirror.name!r} has no download URL")
    staging.mkdir(parents=True, exist_ok=True)
    filename = Path(urllib.parse.urlparse(mirror.url).path).name or f"{mirror.name}.zip"
    archive_file = staging / filename
    with _socket_timeout(timeout):
        _download_https_only(mirror.url, archive_file, timeout=timeout, md5=mirror.md5)
    extract_dir = staging / "extracted"
    _safe_extract_archive(archive_file, extract_dir)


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
        existing_report, existing_records = _inspect_dataset(
            root_path,
            class_info=class_info,
            check_torchvision_order=True,
            hash_files=hash_files,
        )
        if existing_report.ok:
            manifest_ok, _ = verify_manifest_matches(
                root_path,
                existing_records,
                check_hashes=hash_files,
            )
            if not manifest_ok:
                _write_manifest_atomic(existing_records, manifest_path(root_path))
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
            staging = staging_root / f"{source_name}-{uuid.uuid4().hex}"
            staging.mkdir(parents=True, exist_ok=True)
            try:
                try:
                    fetcher(mirror, staging)
                except _FETCH_ERRORS as exc:
                    attempts.append((source_name, f"{type(exc).__name__}: {exc}"))
                    continue

                archive_sha256 = _find_archive_sha256(staging)
                try:
                    report = _publish_verified_dataset(
                        staging,
                        root_path,
                        force=True,
                        source=source_name,
                        url=mirror.url,
                        archive_sha256=archive_sha256,
                        class_info=class_info,
                        hash_files=hash_files,
                    )
                except (DatasetVerificationError, FileNotFoundError) as exc:
                    attempts.append((source_name, f"{type(exc).__name__}: {exc}"))
                    continue

                return DownloadResult(
                    root=root_path,
                    source=source_name,
                    skipped=False,
                    archive_sha256=archive_sha256,
                    report=report,
                )
            finally:
                _rmtree_best_effort(staging)
    finally:
        with contextlib.suppress(OSError):
            staging_root.rmdir()

    raise DownloadError(_format_download_error(attempts), attempts=attempts)
