"""Unit tests for the scripts/download_data.py CLI."""

import importlib.util
import socket
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from landlens.data.download import DownloadError, DownloadResult
from landlens.data.eurosat import (
    CLASS_INFO,
    CLASS_NAMES,
    ClassInfo,
    DatasetVerificationError,
    VerificationReport,
    image_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny_connect(*args, **kwargs):
        raise AssertionError("Real network connections are forbidden in unit tests")

    monkeypatch.setattr(socket.socket, "connect", _deny_connect)


def _load_download_script():
    script_path = REPO_ROOT / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_info(per_class: int = 1) -> ClassInfo:
    return ClassInfo(
        names=CLASS_NAMES,
        display_names=CLASS_INFO.display_names,
        expected_counts=dict.fromkeys(CLASS_NAMES, per_class),
    )


def _ok_report(num_images: int = 10) -> VerificationReport:
    return VerificationReport(
        num_images=num_images,
        class_counts=dict.fromkeys(CLASS_NAMES, num_images // len(CLASS_NAMES)),
        missing_classes=[],
        extra_dirs=[],
        extra_files=[],
        corrupt=[],
        wrong_size=[],
        wrong_mode=[],
        count_mismatches={},
        order_matches_torchvision=True,
    )


def _failed_report() -> VerificationReport:
    return VerificationReport(
        num_images=0,
        class_counts=dict.fromkeys(CLASS_NAMES, 0),
        missing_classes=list(CLASS_NAMES),
        extra_dirs=[],
        extra_files=[],
        corrupt=[],
        wrong_size=[],
        wrong_mode=[],
        count_mismatches=dict.fromkeys(CLASS_NAMES, (0, 1)),
        order_matches_torchvision=None,
    )


def test_cli_verify_only_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_download_script()

    monkeypatch.setattr(
        mod,
        "_inspect_dataset",
        lambda root, *, check_torchvision_order, hash_files: (_ok_report(), []),
    )
    monkeypatch.setattr(
        mod,
        "verify_manifest_matches",
        lambda root, records, *, check_hashes: (True, "Manifest OK: 0 rows verified"),
    )
    assert mod.main(["--root", str(tmp_path), "--verify-only", "--no-hash"]) == 0
    assert "OK" in capsys.readouterr().out

    monkeypatch.setattr(
        mod,
        "verify_manifest_matches",
        lambda root, records, *, check_hashes: (False, "Manifest missing"),
    )
    assert mod.main(["--root", str(tmp_path), "--verify-only"]) == 1
    assert "Manifest verification FAILED" in capsys.readouterr().err

    monkeypatch.setattr(
        mod,
        "_inspect_dataset",
        lambda root, *, check_torchvision_order, hash_files: (_failed_report(), []),
    )
    assert mod.main(["--root", str(tmp_path), "--verify-only"]) == 1
    assert "FAILED" in capsys.readouterr().err


def test_cli_archive_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_download_script()
    archive = tmp_path / "eurosat.zip"
    archive.write_bytes(b"placeholder")

    def _ok_install(arc, root, *, force, hash_files):
        return DownloadResult(
            root=Path(root),
            source="archive",
            skipped=False,
            archive_sha256="a" * 64,
            report=_ok_report(),
        )

    monkeypatch.setattr(mod, "install_from_archive", _ok_install)
    assert mod.main(["--root", str(tmp_path), "--archive", str(archive)]) == 0
    assert "Installed EuroSAT RGB from archive" in capsys.readouterr().out

    def _verify_fail(arc, root, *, force, hash_files):
        raise DatasetVerificationError(_failed_report())

    monkeypatch.setattr(mod, "install_from_archive", _verify_fail)
    assert mod.main(["--root", str(tmp_path), "--archive", str(archive)]) == 1
    assert "FAILED" in capsys.readouterr().err

    def _bad_zip(arc, root, *, force, hash_files):
        raise zipfile.BadZipFile("corrupt archive")

    monkeypatch.setattr(mod, "install_from_archive", _bad_zip)
    assert mod.main(["--root", str(tmp_path), "--archive", str(archive)]) == 2
    assert "Archive install failed" in capsys.readouterr().err


def test_cli_download_exit_codes_and_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_download_script()
    captured: dict[str, object] = {}

    def _fake_ensure(root, *, sources, force, timeout, hash_files):
        captured.update(
            root=root,
            sources=sources,
            force=force,
            timeout=timeout,
            hash_files=hash_files,
        )
        return DownloadResult(
            root=Path(root),
            source=sources[0],
            skipped=False,
            archive_sha256=None,
            report=_ok_report(),
        )

    monkeypatch.setattr(mod, "ensure_dataset", _fake_ensure)
    code = mod.main(
        [
            "--root",
            str(tmp_path),
            "--source",
            "zenodo",
            "--force",
            "--no-hash",
            "--timeout",
            "30",
        ]
    )
    assert code == 0
    assert captured["sources"] == ("zenodo",)
    assert captured["force"] is True
    assert captured["hash_files"] is False
    assert captured["timeout"] == 30.0
    assert "Downloaded (zenodo)" in capsys.readouterr().out

    def _fake_skipped(root, *, sources, force, timeout, hash_files):
        return DownloadResult(
            root=Path(root),
            source="existing",
            skipped=True,
            archive_sha256=None,
            report=_ok_report(),
        )

    monkeypatch.setattr(mod, "ensure_dataset", _fake_skipped)
    assert mod.main(["--root", str(tmp_path)]) == 0
    assert "Verified existing" in capsys.readouterr().out

    def _fake_dl_err(*args, **kwargs):
        raise DownloadError("all mirrors failed", attempts=[("torchvision", "err")])

    monkeypatch.setattr(mod, "ensure_dataset", _fake_dl_err)
    assert mod.main(["--root", str(tmp_path)]) == 2
    assert "all mirrors failed" in capsys.readouterr().err

    def _fake_ver_err(*args, **kwargs):
        raise DatasetVerificationError(_failed_report())

    monkeypatch.setattr(mod, "ensure_dataset", _fake_ver_err)
    assert mod.main(["--root", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--timeout", "0"],
        ["--timeout", "-5"],
        ["--timeout", "nan"],
        ["--verify-only", "--force"],
        ["--verify-only", "--archive", "foo.zip"],
        ["--verify-only", "--source", "zenodo"],
        ["--archive", "foo.zip", "--source", "dfki"],
    ],
)
def test_cli_invalid_arguments_exit_2(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_download_script()
    assert mod.main(argv) == 2
    assert capsys.readouterr().err.strip()


def test_cli_real_verify_only_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise dataset + manifest verification through the CLI on a real tiny dataset on disk."""
    from landlens.data.eurosat import manifest_path, scan_records, write_manifest

    mod = _load_download_script()
    info = _tiny_info(per_class=1)
    for class_name in info.names:
        tile = image_dir(tmp_path) / class_name / f"{class_name}_1.jpg"
        tile.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color=(10, 20, 30)).save(tile, format="JPEG")

    real_inspect = mod._inspect_dataset
    monkeypatch.setattr(
        mod,
        "_inspect_dataset",
        lambda root, *, check_torchvision_order, hash_files: real_inspect(
            root,
            class_info=info,
            check_torchvision_order=check_torchvision_order,
            hash_files=hash_files,
        ),
    )
    # Missing manifest -> exit 1
    assert mod.main(["--root", str(tmp_path), "--verify-only"]) == 1

    # Write matching manifest -> exit 0
    write_manifest(scan_records(tmp_path, class_info=info), manifest_path(tmp_path))
    assert mod.main(["--root", str(tmp_path), "--verify-only"]) == 0
