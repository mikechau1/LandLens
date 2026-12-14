"""Unit tests for EuroSAT download, mirror fallback, and atomic installation."""

import errno
import json
import os
import socket
import ssl
import stat
import urllib.error
import zipfile
from pathlib import Path

import pytest
import torchvision.datasets
import torchvision.datasets.utils
from PIL import Image

from landlens.data import download as dl
from landlens.data.download import (
    MIRRORS,
    DownloadError,
    Mirror,
    _rmtree,
    _socket_timeout,
    ensure_dataset,
    fetch_torchvision,
    fetch_url,
    find_class_root,
    install_from_archive,
    install_from_dir,
)
from landlens.data.eurosat import (
    CLASS_INFO,
    CLASS_NAMES,
    ClassInfo,
    DatasetVerificationError,
    eurosat_dir,
    image_dir,
    manifest_path,
    read_manifest,
)


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny_connect(*args, **kwargs):
        raise AssertionError("Real network connections are forbidden in unit tests")

    monkeypatch.setattr(socket.socket, "connect", _deny_connect)


def _tiny_class_info(per_class: int = 2) -> ClassInfo:
    return ClassInfo(
        names=CLASS_NAMES,
        display_names=CLASS_INFO.display_names,
        expected_counts=dict.fromkeys(CLASS_NAMES, per_class),
    )


def _write_tile(
    path: Path,
    *,
    color: tuple[int, int, int] = (20, 80, 140),
    size: tuple[int, int] = (64, 64),
    mode: str = "RGB",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fill: int | tuple[int, int, int] = 100 if mode == "L" else color
    Image.new(mode, size, color=fill).save(path, format="JPEG")


def _populate_class_tree(
    class_root: Path,
    *,
    per_class: int = 2,
    color: tuple[int, int, int] = (20, 80, 140),
    corrupt_first: bool = False,
) -> ClassInfo:
    info = _tiny_class_info(per_class=per_class)
    for class_name in info.names:
        for i in range(1, per_class + 1):
            tile = class_root / class_name / f"{class_name}_{i}.jpg"
            _write_tile(tile, color=color)
    if corrupt_first:
        (class_root / CLASS_NAMES[0] / f"{CLASS_NAMES[0]}_1.jpg").write_bytes(b"corrupt")
    return info


def _build_zip(
    zip_path: Path,
    *,
    prefix: str = "2750",
    per_class: int = 2,
    color: tuple[int, int, int] = (30, 90, 150),
    corrupt_first: bool = False,
) -> ClassInfo:
    tmp_tree = zip_path.parent / f"_zip_src_{zip_path.stem}"
    class_root = tmp_tree / prefix if prefix else tmp_tree
    info = _populate_class_tree(
        class_root,
        per_class=per_class,
        color=color,
        corrupt_first=corrupt_first,
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in sorted(tmp_tree.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(tmp_tree).as_posix())
    _rmtree(tmp_tree)
    return info


def test_mirrors_definition() -> None:
    assert [m.name for m in MIRRORS] == ["torchvision", "zenodo", "dfki"]
    assert MIRRORS[0].url is None
    assert MIRRORS[1].url is not None
    assert "zenodo.org" in MIRRORS[1].url
    assert MIRRORS[2].url is not None
    assert "dfki.de" in MIRRORS[2].url


@pytest.mark.parametrize("layout", ["", "2750", "EuroSAT_RGB", "EuroSAT/2750"])
def test_find_class_root_layouts(tmp_path: Path, layout: str) -> None:
    extract_dir = tmp_path / "extract"
    expected_root = extract_dir / layout if layout else extract_dir
    for name in CLASS_NAMES:
        (expected_root / name).mkdir(parents=True, exist_ok=True)
    assert find_class_root(extract_dir) == expected_root


def test_find_class_root_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        find_class_root(tmp_path / "missing")

    with pytest.raises(ValueError, match="non-empty"):
        find_class_root(tmp_path, class_names=())

    deep = tmp_path / "a" / "b" / "c" / "d"
    for name in CLASS_NAMES:
        (deep / name).mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError, match="max_depth=2"):
        find_class_root(tmp_path, max_depth=2)


def test_rmtree_clears_readonly_files(tmp_path: Path) -> None:
    target = tmp_path / "ro_dir"
    target.mkdir()
    ro_file = target / "locked.txt"
    ro_file.write_text("read-only", encoding="utf-8")
    os.chmod(ro_file, stat.S_IREAD)

    _rmtree(target)
    assert not target.exists()
    # Removing an already-absent directory is a no-op.
    _rmtree(target)


def test_socket_timeout_restores_on_exit_and_validates() -> None:
    original = socket.getdefaulttimeout()
    with _socket_timeout(12.5):
        assert socket.getdefaulttimeout() == 12.5
    assert socket.getdefaulttimeout() == original

    def _raise_inside_timeout() -> None:
        with _socket_timeout(5.0):
            assert socket.getdefaulttimeout() == 5.0
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _raise_inside_timeout()
    assert socket.getdefaulttimeout() == original

    for bad in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout"), _socket_timeout(bad):  # type: ignore[arg-type]
            pass


def test_install_from_dir_fresh_force_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "data"
    src1 = tmp_path / "src1"
    info = _populate_class_tree(src1 / "EuroSAT_RGB", per_class=1, color=(10, 20, 30))
    marker1 = src1 / "EuroSAT_RGB" / "AnnualCrop" / "AnnualCrop_1.jpg"
    bytes1 = marker1.read_bytes()

    installed = install_from_dir(src1, root, class_info=info)
    assert installed == image_dir(root)
    assert (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes() == bytes1

    # Installing onto the exact same target is a no-op.
    assert install_from_dir(eurosat_dir(root), root, class_info=info) == image_dir(root)

    # Without force, existing target raises FileExistsError.
    src2 = tmp_path / "src2"
    _populate_class_tree(src2 / "2750", per_class=1, color=(200, 210, 220))
    bytes2 = (src2 / "2750" / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes()
    with pytest.raises(FileExistsError):
        install_from_dir(src2, root, force=False, class_info=info)

    # Simulated failure during force replacement restores backup 2750.old -> 2750.
    def _fail_move(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(dl, "_move_dir_into", _fail_move)
    with pytest.raises(OSError, match="disk full"):
        install_from_dir(src2, root, force=True, class_info=info)
    assert (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes() == bytes1
    assert not (eurosat_dir(root) / "2750.old").exists()

    # Restore real _move_dir_into and verify force replacement succeeds cleanly.
    monkeypatch.undo()
    install_from_dir(src2, root, force=True, class_info=info)
    assert (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes() == bytes2
    assert not (eurosat_dir(root) / "2750.old").exists()


def test_install_from_dir_exdev_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "data"
    src = tmp_path / "other_vol"
    info = _populate_class_tree(src / "2750", per_class=1)

    real_replace = os.replace
    calls = {"count": 0}

    def _exdev_once(a, b):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_replace(a, b)

    monkeypatch.setattr(os, "replace", _exdev_once)
    installed = install_from_dir(src, root, class_info=info)
    assert installed == image_dir(root)
    assert (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").is_file()
    assert not (src / "2750").exists()


@pytest.mark.parametrize("prefix", ["2750", "EuroSAT_RGB", "EuroSAT/2750"])
def test_install_from_archive_layouts_and_metadata(tmp_path: Path, prefix: str) -> None:
    zip_path = tmp_path / "eurosat.zip"
    info = _build_zip(zip_path, prefix=prefix, per_class=2)
    root = tmp_path / "data"

    result = install_from_archive(zip_path, root, class_info=info)
    assert result.source == "archive"
    assert result.skipped is False
    assert result.archive_sha256 is not None
    assert len(result.archive_sha256) == 64
    assert result.report.ok is True
    assert manifest_path(root).is_file()
    assert len(read_manifest(root)) == 20

    info_path = eurosat_dir(root) / "download_info.json"
    raw = info_path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    meta = json.loads(raw.decode("utf-8"))
    assert meta["source"] == "archive"
    assert meta["archive_sha256"] == result.archive_sha256
    assert meta["class_to_idx"] == info.class_to_idx
    assert not (eurosat_dir(root) / ".staging").exists()


def test_install_from_archive_errors_and_rollback(tmp_path: Path) -> None:
    root = tmp_path / "data"
    with pytest.raises(FileNotFoundError, match="Archive not found"):
        install_from_archive(tmp_path / "nope.zip", root)

    bad_zip = tmp_path / "bad.zip"
    info = _build_zip(bad_zip, prefix="2750", per_class=2, corrupt_first=True)
    with pytest.raises(DatasetVerificationError):
        install_from_archive(bad_zip, root, class_info=info)
    assert not image_dir(root).exists()
    assert not manifest_path(root).exists()
    assert not (eurosat_dir(root) / ".staging").exists()

    # Install a good archive first, then verify force=False raises FileExistsError
    # and force=True with a corrupt archive preserves the existing good dataset!
    good_zip = tmp_path / "good.zip"
    _build_zip(good_zip, prefix="2750", per_class=2, color=(15, 25, 35))
    install_from_archive(good_zip, root, class_info=info)
    good_bytes = (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes()

    with pytest.raises(FileExistsError):
        install_from_archive(good_zip, root, force=False, class_info=info)

    with pytest.raises(DatasetVerificationError):
        install_from_archive(bad_zip, root, force=True, class_info=info)
    assert (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes() == good_bytes
    assert not (eurosat_dir(root) / ".staging").exists()


def test_fetch_torchvision_and_fetch_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def _fake_tv_eurosat(*, root: str, download: bool) -> None:
        seen["tv_root"] = root
        seen["tv_download"] = download
        seen["tv_timeout"] = socket.getdefaulttimeout()

    monkeypatch.setattr(torchvision.datasets, "EuroSAT", _fake_tv_eurosat)
    fetch_torchvision(MIRRORS[0], tmp_path / "tv_stage", timeout=15.0)
    assert seen["tv_root"] == str(tmp_path / "tv_stage")
    assert seen["tv_download"] is True
    assert seen["tv_timeout"] == 15.0

    def _fake_download_https(
        url: str, dest: Path, *, timeout: float = 60.0, md5: str | None = None
    ) -> Path:
        seen["url"] = url
        seen["filename"] = dest.name
        seen["md5"] = md5
        seen["url_timeout"] = timeout
        dest.write_bytes(b"zip-placeholder")
        return dest

    def _fake_extract(from_path: Path, to_path: Path) -> None:
        seen["extract_from"] = str(from_path)
        seen["extract_to"] = str(to_path)

    monkeypatch.setattr(dl, "_download_https_only", _fake_download_https)
    monkeypatch.setattr(dl, "_safe_extract_archive", _fake_extract)

    fetch_url(MIRRORS[1], tmp_path / "url_stage", timeout=22.0)
    assert seen["url"] == MIRRORS[1].url
    assert seen["filename"] == "EuroSAT_RGB.zip"
    assert seen["url_timeout"] == 22.0
    assert seen["extract_from"] == str(tmp_path / "url_stage" / "EuroSAT_RGB.zip")

    with pytest.raises(ValueError, match="no download URL"):
        fetch_url(Mirror("torchvision", None, None), tmp_path / "bad_stage")


def test_safe_extract_rejects_tar_and_zip_traversal(tmp_path: Path) -> None:
    import io
    import tarfile

    info = _populate_class_tree(image_dir(tmp_path / "existing"), per_class=1)
    # 1. Malicious TAR with ../escaped.txt
    bad_tar = tmp_path / "evil.tar"
    with tarfile.open(bad_tar, "w") as tf:
        payload = b"pwned"
        ti = tarfile.TarInfo(name="../escaped.txt")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))

    with pytest.raises(ValueError, match="traversal"):
        install_from_archive(bad_tar, tmp_path / "existing", force=True, class_info=info)
    assert not (tmp_path / "escaped.txt").exists()
    assert image_dir(tmp_path / "existing").is_dir()

    # 2. Malicious ZIP with ../escaped.txt
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escaped_zip.txt", "pwned")
    with pytest.raises(ValueError, match="traversal"):
        install_from_archive(bad_zip, tmp_path / "existing", force=True, class_info=info)
    assert not (tmp_path / "escaped_zip.txt").exists()


def test_https_only_rejects_http_and_downgrade_redirect(tmp_path: Path) -> None:
    import urllib.request

    with pytest.raises(ValueError, match="https://"):
        dl._download_https_only("http://example.com/a.zip", tmp_path / "a.zip")

    handler = dl._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com/a.zip")
    with pytest.raises(urllib.error.URLError, match="non-HTTPS redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://example.com/a.zip")


def test_windows_replace_retry_and_incompleteread_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.client

    # Verify _replace_with_retry retries transient PermissionError on win32
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("ok", encoding="utf-8")

    real_replace = os.replace
    calls = {"n": 0}

    def _flaky_replace(a: os.PathLike[str] | str, b: os.PathLike[str] | str) -> None:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "Sharing violation")
        real_replace(a, b)

    monkeypatch.setattr(dl.sys, "platform", "win32")
    monkeypatch.setattr(dl.os, "replace", _flaky_replace)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    dl._replace_with_retry(src, dst)
    assert calls["n"] == 3
    assert dst.read_text(encoding="utf-8") == "ok"

    # Verify http.client.IncompleteRead triggers mirror fallback
    root = tmp_path / "dl_root"
    info = _tiny_class_info(per_class=1)

    def _incomplete(mirror: Mirror, staging: Path) -> None:
        raise http.client.IncompleteRead(b"partial", expected=100)

    def _good(mirror: Mirror, staging: Path) -> None:
        _populate_class_tree(staging / "2750", per_class=1)

    res = ensure_dataset(
        root,
        sources=("torchvision", "zenodo"),
        fetchers={"torchvision": _incomplete, "zenodo": _good},
        class_info=info,
    )
    assert res.source == "zenodo"
    assert res.report.ok is True


def test_atomic_publish_restores_all_artifacts_on_metadata_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "atomic_root"
    info = _populate_class_tree(image_dir(root), per_class=1)
    # Write initial valid manifest + download_info
    ensure_dataset(root, fetchers={}, class_info=info)
    info_file = eurosat_dir(root) / "download_info.json"
    info_file.write_text('{"source": "original"}\n', encoding="utf-8", newline="\n")
    orig_manifest = manifest_path(root).read_text(encoding="utf-8")

    # Build a new valid archive and inject failure during _write_download_info
    arc = tmp_path / "new.zip"
    _build_zip(arc, prefix="2750", per_class=1)

    def _boom(*args: object, **kwargs: object) -> Path:
        raise OSError("simulated disk full during download_info write")

    monkeypatch.setattr(dl, "_write_download_info", _boom)
    with pytest.raises(OSError, match="simulated disk full"):
        install_from_archive(arc, root, force=True, class_info=info)

    assert image_dir(root).is_dir()
    assert manifest_path(root).read_text(encoding="utf-8") == orig_manifest
    assert info_file.read_text(encoding="utf-8") == '{"source": "original"}\n'


def test_ensure_dataset_existing_skipped_and_regenerates_manifest(tmp_path: Path) -> None:
    root = tmp_path / "data"
    info = _populate_class_tree(image_dir(root), per_class=2)

    called: list[str] = []
    fetchers = {
        name: lambda m, s, n=name: called.append(n) for name in ("torchvision", "zenodo", "dfki")
    }

    result = ensure_dataset(root, fetchers=fetchers, class_info=info)
    assert result.skipped is True
    assert result.source == "existing"
    assert result.archive_sha256 is None
    assert result.report.ok is True
    assert called == []
    assert manifest_path(root).is_file()

    # Second call with manifest already present also skips cleanly.
    result2 = ensure_dataset(root, fetchers=fetchers, class_info=info)
    assert result2.skipped is True
    assert called == []


def test_ensure_dataset_mirror_fallback_and_staged_verification_rollback(tmp_path: Path) -> None:
    root = tmp_path / "data"
    info = _tiny_class_info(per_class=2)
    order: list[str] = []

    def _fail_url(mirror: Mirror, staging: Path) -> None:
        order.append(mirror.name)
        raise urllib.error.URLError("connection refused")

    def _bad_data(mirror: Mirror, staging: Path) -> None:
        order.append(mirror.name)
        _populate_class_tree(staging / "EuroSAT_RGB", per_class=2, corrupt_first=True)

    def _good_dfki(mirror: Mirror, staging: Path) -> None:
        order.append(mirror.name)
        (staging / "EuroSAT.zip").write_bytes(b"fake-zip-bytes")
        _populate_class_tree(staging / "EuroSAT" / "2750", per_class=2)

    result = ensure_dataset(
        root,
        fetchers={"torchvision": _fail_url, "zenodo": _bad_data, "dfki": _good_dfki},
        class_info=info,
    )
    assert order == ["torchvision", "zenodo", "dfki"]
    assert result.source == "dfki"
    assert result.skipped is False
    assert result.archive_sha256 is not None
    assert len(result.archive_sha256) == 64
    assert result.report.ok is True
    assert manifest_path(root).is_file()
    assert not (eurosat_dir(root) / ".staging").exists()

    meta = json.loads((eurosat_dir(root) / "download_info.json").read_text(encoding="utf-8"))
    assert meta["source"] == "dfki"
    assert meta["url"] == MIRRORS[2].url


def test_ensure_dataset_all_fail_ssl_hint_and_existing_preserved(tmp_path: Path) -> None:
    root = tmp_path / "data"
    info = _populate_class_tree(image_dir(root), per_class=2, color=(55, 66, 77))
    original_bytes = (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes()

    def _ssl_fail(mirror: Mirror, staging: Path) -> None:
        raise ssl.SSLError("CERTIFICATE_VERIFY_FAILED")

    def _timeout_fail(mirror: Mirror, staging: Path) -> None:
        raise TimeoutError("timed out")

    def _bad_zip_fail(mirror: Mirror, staging: Path) -> None:
        raise zipfile.BadZipFile("truncated zip")

    with pytest.raises(DownloadError) as exc_info:
        ensure_dataset(
            root,
            force=True,
            fetchers={
                "torchvision": _ssl_fail,
                "zenodo": _timeout_fail,
                "dfki": _bad_zip_fail,
            },
            class_info=info,
        )

    err = exc_info.value
    assert [name for name, _ in err.attempts] == ["torchvision", "zenodo", "dfki"]
    msg = str(err)
    assert "SSLError" in msg
    assert "TimeoutError" in msg
    assert "BadZipFile" in msg
    assert "--archive PATH" in msg
    assert "SSL_CERT_FILE" in msg
    assert "do not disable SSL verification" in msg

    # Existing valid dataset must remain intact after failed force re-download.
    assert (image_dir(root) / "AnnualCrop" / "AnnualCrop_1.jpg").read_bytes() == original_bytes
    assert not (eurosat_dir(root) / ".staging").exists()


def test_ensure_dataset_repairs_broken_existing_and_validates_args(tmp_path: Path) -> None:
    root = tmp_path / "data"
    info = _populate_class_tree(image_dir(root), per_class=2, corrupt_first=True)

    def _good_tv(mirror: Mirror, staging: Path) -> None:
        _populate_class_tree(staging / "eurosat" / "2750", per_class=2)

    result = ensure_dataset(
        root,
        sources=("torchvision",),
        fetchers={"torchvision": _good_tv},
        class_info=info,
    )
    assert result.skipped is False
    assert result.source == "torchvision"
    assert result.report.ok is True

    with pytest.raises(ValueError, match="at least one"):
        ensure_dataset(root, sources=())
    with pytest.raises(ValueError, match="Unknown dataset source"):
        ensure_dataset(root, sources=("bogus",))
    with pytest.raises(ValueError, match="timeout"):
        ensure_dataset(root, timeout=-5.0)
