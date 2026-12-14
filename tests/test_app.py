"""Tests for scripts/app.py and scripts/restore_model.py. App tests need the ``app`` extra."""

import asyncio
import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from landlens import inference as inf
from landlens.data.eurosat import CLASS_NAMES
from landlens.data.splits import load_split_spec, manifest_sha256, resolve_default_split_path

REPO_ROOT = Path(__file__).resolve().parents[1]
EUROSAT_COUNTS = (3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def app() -> ModuleType:
    pytest.importorskip("gradio")
    return _load("app")


def _prediction(confidence: float) -> inf.Prediction:
    rest = (1 - confidence) / 9
    others = [(name, rest) for name in CLASS_NAMES if name != "SeaLake"]
    return inf.Prediction((("SeaLake", confidence), *others), inf.is_unsure(confidence))


class StubPredictor:
    def predict(self, tile: Image.Image) -> inf.Prediction:
        assert tile.size == (64, 64)
        return _prediction(0.95)

    def explain(self, tile: Image.Image, label: str) -> np.ndarray:
        assert label == "SeaLake"
        return np.zeros((512, 512, 3), dtype=np.uint8)


def test_percent_never_rounds_to_certainty(app: ModuleType) -> None:
    assert [app.percent(p) for p in (0.99999, 0.5, 1e-9)] == [">99.9%", "50.0%", "<0.1%"]


def test_result_card_warns_only_below_the_threshold(app: ModuleType) -> None:
    confident = app.result_card(_prediction(0.995), (64, 64))
    unsure = app.result_card(_prediction(0.95), (64, 64))
    assert "Unsure" in unsure
    assert "Unsure" not in confident
    assert "Sea &amp; Lake" in confident
    assert confident.count("<li>") == 3
    assert "just under 98.9%" in app.result_card(_prediction(0.9888), (64, 64))


def test_card_explains_cropping_and_resizing(app: ModuleType) -> None:
    assert "resized" not in app.result_card(_prediction(0.995), (64, 64))
    assert "cropped" not in app.result_card(_prediction(0.995), (128, 128))
    assert "cropped" in app.result_card(_prediction(0.995), (300, 200))


def test_table_and_chart_cover_all_categories(app: ModuleType) -> None:
    assert set(app.DESCRIPTIONS) == set(CLASS_NAMES)
    assert app.category_table().count("<tr>") == 11
    assert "Probability" not in app.category_table()
    data = app.chart_data(_prediction(0.95))
    assert len(data) == 10
    assert data[app.PROBABILITY].is_monotonic_decreasing


def test_classify_returns_every_output_and_reports_bad_files(
    app: ModuleType, tmp_path: Path
) -> None:
    import gradio as gr

    path = tmp_path / "a.png"
    Image.new("RGB", (200, 100), "green").save(path)
    card, original, overlay, chart, table = app.classify(StubPredictor(), str(path))
    assert "Unsure" in card
    assert original.size == (400, 200)
    assert overlay.shape == (512, 512, 3)
    assert len(chart) == 10
    assert "95.0%" in table

    path.write_bytes(b"broken")
    with pytest.raises(gr.Error, match="not a PNG or JPG"):
        app.classify(StubPredictor(), str(path))
    with pytest.raises(gr.Error, match="upload an image"):
        app.classify(StubPredictor(), None)


def test_app_builds_without_analytics_and_cleans_up_uploads(app: ModuleType) -> None:
    demo = app.build_app(StubPredictor())
    assert demo.analytics_enabled is False
    assert demo.delete_cache == (app.CLEANUP_EVERY, app.UPLOAD_MAX_AGE)
    images = [b for b in demo.blocks.values() if b.get_block_name() == "image"]
    assert all("share" not in (image.buttons or []) for image in images[1:])


def test_samples_are_one_labeled_validation_tile_per_class(app: ModuleType) -> None:
    assert sorted(path.stem.split("_")[0] for path in app.SAMPLES) == sorted(CLASS_NAMES)
    spec = load_split_spec(resolve_default_split_path())
    # EuroSAT numbers each class from 1, so the file list is known without the dataset.
    paths = sorted(
        f"{name}/{name}_{i}.jpg"
        for name, count in zip(CLASS_NAMES, EUROSAT_COUNTS, strict=True)
        for i in range(1, count + 1)
    )
    assert manifest_sha256(paths) == spec.manifest_sha256
    val, test = ({paths[i] for i in spec.indices(s)} for s in ("val", "test"))
    names = {f"{path.stem.split('_')[0]}/{path.name}" for path in app.SAMPLES}
    assert names <= val
    assert not names & test


def test_public_safeguards(app: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    blocks = app.build_app(StubPredictor())
    assert blocks._queue.max_size == app.MAX_QUEUE
    classify = next(fn for fn in blocks.fns.values() if fn.api_name == "classify")
    assert classify.concurrency_limit == 1
    for name in ("SPACE_ID", "HF_SPACE_ID"):
        monkeypatch.delenv(name, raising=False)
    assert app.default_host() == "127.0.0.1"
    monkeypatch.setenv("SPACE_ID", "owner/name")
    assert app.default_host() == "0.0.0.0"


def test_links_are_never_downloaded(app: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    from gradio import processing_utils

    async def download(*args: object, **kwargs: object) -> str:
        raise AssertionError("the server tried to download a visitor's link")

    monkeypatch.setattr(processing_utils, "async_ssrf_protected_download", download)
    blocks = app.build_app(StubPredictor())
    classify = next(fn for fn in blocks.fns.values() if fn.api_name == "classify")
    for link in ("https://example.com/a.png", "HTTP://example.com/a.png"):
        payload = {"path": link, "meta": {"_type": "gradio.FileData"}}
        with pytest.raises(app.gr.Error, match="not a link"):
            asyncio.run(blocks.preprocess_data(classify, [payload], None))


def test_missing_model_stops_the_app_with_a_clear_message(
    app: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(inf.MODEL_REPO_VARIABLE, raising=False)
    monkeypatch.setattr(inf, "DEFAULT_CHECKPOINT", tmp_path / "missing.pt")
    assert app.main([]) == 2
    assert inf.MODEL_REPO_VARIABLE in capsys.readouterr().err


def test_restore_never_overwrites_an_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    restore = _load("restore_model")
    ckpt, calibration = tmp_path / "ckpt" / "best.pt", tmp_path / "cal" / "c.json"
    monkeypatch.setattr(restore, "DEFAULT_CHECKPOINT", ckpt)
    monkeypatch.setattr(restore, "DEFAULT_CALIBRATION", calibration)
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"something else")
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(restore.CHECKPOINT_MEMBER, b"from archive")
        zf.writestr(restore.CALIBRATION_MEMBER, b"{}")
    assert restore.main(["--archive", str(archive)]) == 2
    assert "SHA-256" in capsys.readouterr().err
    assert ckpt.read_bytes() == b"something else"
    assert calibration.read_bytes() == b"{}"
