"""Tests for the Hugging Face Space package and the checkpoint download (always mocked)."""

import importlib.util
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from landlens import inference as inf

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_DIR = REPO_ROOT / "deploy" / "huggingface-space"


def _builder():
    path = REPO_ROOT / "scripts" / "build_space.py"
    spec = importlib.util.spec_from_file_location("build_space", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_package_is_complete_and_up_to_date(tmp_path: Path) -> None:
    files = _builder().build(tmp_path)
    present = {
        p.relative_to(SPACE_DIR).as_posix()
        for p in SPACE_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert present == set(files), "run `python scripts/build_space.py`"
    for name in files:
        # Compare text without line endings: Git may check files out with CRLF on Windows.
        ours, fresh = ((d / name).read_bytes() for d in (SPACE_DIR, tmp_path))
        if not name.endswith(".jpg"):
            ours, fresh = (b.replace(b"\r\n", b"\n") for b in (ours, fresh))
        assert ours == fresh, f"{name} is stale: run `python scripts/build_space.py`"


def test_package_has_no_weights_or_research_outputs(tmp_path: Path) -> None:
    files = _builder().build(tmp_path)
    assert {Path(name).suffix for name in files} == {".py", ".json", ".jpg", ".md", ".txt"}
    assert sum((tmp_path / name).stat().st_size for name in files) < 1_000_000


def test_package_runs_alone_and_stops_without_a_model(tmp_path: Path) -> None:
    """The copied modules are enough to import everything, with nothing from this repository."""
    pytest.importorskip("gradio")
    _builder().build(tmp_path)
    # COV_CORE_DATAFILE: coverage cannot find its settings outside the repository.
    hidden = ("PYTHONPATH", "COV_CORE_DATAFILE", inf.MODEL_REPO_VARIABLE)
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    result = subprocess.run(
        [sys.executable, "app.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert f"Set {inf.MODEL_REPO_VARIABLE}" in result.stderr


def test_space_configuration_matches_the_project() -> None:
    card = yaml.safe_load((SPACE_DIR / "README.md").read_text(encoding="utf-8").split("---")[1])
    assert (card["sdk"], card["python_version"], card["app_file"]) == ("gradio", "3.12", "app.py")
    extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert f"gradio=={card['sdk_version']}" in extras["app"]

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    locked = {(p["name"], p["version"]) for p in lock}
    pins = re.findall(
        r"^([\w-]+)==(\S+)$", (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8"), re.M
    )
    assert len(pins) == 9
    for name, version in pins:
        assert (name, version) in locked or (name, version.split("+")[0]) in locked


# ------------------------------------------------------------------- checkpoint download


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Replace the real download; nothing here contacts Hugging Face."""
    module = pytest.importorskip("huggingface_hub")
    calls = []

    def download(*args, **kwargs):
        calls.append((args, kwargs))
        if isinstance(download.result, Exception):
            raise download.result
        return str(download.result)

    download.result = tmp_path / "best.pt"
    download.result.write_bytes(b"not the real weights")
    download.calls = calls
    monkeypatch.setattr(module, "hf_hub_download", download)
    monkeypatch.delenv(inf.MODEL_REPO_VARIABLE, raising=False)
    monkeypatch.delenv(inf.MODEL_REVISION_VARIABLE, raising=False)
    return download


def test_local_checkpoint_is_used_when_no_repository_is_set(hub, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(inf, "DEFAULT_CHECKPOINT", tmp_path / "best.pt")
    assert inf.resolve_checkpoint() == tmp_path / "best.pt"
    assert hub.calls == []


@pytest.mark.parametrize("revision", [None, "0123abc"])
def test_configured_repository_and_revision_are_used(hub, monkeypatch, revision) -> None:
    monkeypatch.setenv(inf.MODEL_REPO_VARIABLE, "owner/name")
    if revision:
        monkeypatch.setenv(inf.MODEL_REVISION_VARIABLE, revision)
    assert inf.resolve_checkpoint() == hub.result
    assert hub.calls == [(("owner/name", "best.pt"), {"revision": revision, "token": False})]


def test_downloaded_file_with_the_wrong_hash_is_refused(hub, monkeypatch) -> None:
    monkeypatch.setenv(inf.MODEL_REPO_VARIABLE, "owner/name")
    with pytest.raises(inf.ArtifactError, match="SHA-256"):
        inf.load_predictor(inf.resolve_checkpoint(), device="cpu")


@pytest.mark.parametrize("kind", ["network", "missing file", "invalid name"])
def test_failed_downloads_get_a_clear_message(hub, monkeypatch, kind) -> None:
    from huggingface_hub.errors import EntryNotFoundError, HFValidationError

    hub.result = {
        "network": OSError("no network"),
        "missing file": EntryNotFoundError("404"),
        "invalid name": HFValidationError("bad id"),
    }[kind]
    monkeypatch.setenv(inf.MODEL_REPO_VARIABLE, "https://example.com/evil.pt")
    with pytest.raises(inf.ArtifactError, match=inf.MODEL_REPO_VARIABLE):
        inf.resolve_checkpoint()
