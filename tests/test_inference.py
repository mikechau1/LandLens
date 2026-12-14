"""Tests for landlens.inference, plus validation-only smoke tests with the real model."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from landlens import inference as inf
from landlens.config import load_config
from landlens.data.dataset import EuroSATDataset, Sample
from landlens.data.eurosat import CLASS_NAMES
from landlens.data.loaders import build_datasets
from landlens.data.splits import default_image_dir
from landlens.data.transforms import NormalizationStats, build_eval_transform
from landlens.models.resnet import build_resnet18

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


class FixedLogits(torch.nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = torch.tensor([logits])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits


def _transform():
    cfg = load_config(REPO_ROOT / "configs" / "resnet18.yaml")
    norm = NormalizationStats((0.34, 0.38, 0.41), (0.2, 0.14, 0.12), "train_stats")
    return build_eval_transform(cfg.data, norm)


def _tile(seed: int = 0, size: tuple[int, int] = (64, 64)) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


# ------------------------------------------------------------------------ preprocessing


@pytest.mark.parametrize("suffix", ["png", "jpg"])
def test_preprocessing_is_identical_to_the_evaluation_dataset(tmp_path: Path, suffix: str) -> None:
    (tmp_path / "Forest").mkdir()
    path = tmp_path / "Forest" / f"a.{suffix}"
    _tile().save(path)
    transform = _transform()
    expected, _ = EuroSATDataset(tmp_path, [Sample(f"Forest/a.{suffix}", 1)], transform)[0]
    predictor = inf.Predictor(FixedLogits([0.0] * 10), transform, torch.device("cpu"))
    actual = predictor.preprocess(inf.to_tile(inf.read_image(path)))
    assert actual.shape == (1, 3, 128, 128)
    assert torch.equal(actual[0], expected)


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "LA", "CMYK"])
def test_other_8_bit_modes_become_rgb(tmp_path: Path, mode: str) -> None:
    path = tmp_path / ("a.jpg" if mode == "CMYK" else "a.png")
    _tile().convert(mode).save(path)
    assert inf.read_image(path).mode == "RGB"


def test_to_tile_keeps_native_tiles_and_center_crops_others() -> None:
    tile = _tile()
    assert inf.to_tile(tile) is tile
    wide = Image.new("RGB", (300, 100), "red")
    wide.paste("blue", (100, 0, 200, 100))
    cropped = np.asarray(inf.to_tile(wide))
    assert cropped.shape == (64, 64, 3)
    assert (cropped == (0, 0, 255)).all()


def test_bad_uploads_get_readable_errors(tmp_path: Path) -> None:
    good = tmp_path / "good.jpg"
    _tile().save(good)
    (tmp_path / "text.png").write_bytes(b"hello")
    (tmp_path / "cut.jpg").write_bytes(good.read_bytes()[:900])
    _tile(size=(64, 8)).save(tmp_path / "small.png")
    _tile().save(tmp_path / "other.gif")
    Image.fromarray(np.full((64, 64), 3000, dtype=np.uint16)).save(tmp_path / "deep.png")
    cases = {
        "text.png": "not a PNG or JPG",
        "other.gif": "not a PNG or JPG",
        "cut.jpg": "damaged",
        "small.png": "too small",
        "deep.png": "8 bits",
        "gone.png": "expired",
    }
    for name, message in cases.items():
        with pytest.raises(inf.ImageInputError, match=message):
            inf.read_image(tmp_path / name)


def test_oversized_image_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inf, "MAX_SIDE", 60)
    _tile().save(tmp_path / "a.png")
    with pytest.raises(inf.ImageInputError, match="too large"):
        inf.read_image(tmp_path / "a.png")


# ---------------------------------------------------------------- calibration, threshold


def test_frozen_values() -> None:
    assert (inf.TEMPERATURE, inf.TAU) == (1.382516, 0.988838)


def test_temperature_scaling_matches_the_formula_and_keeps_the_order() -> None:
    logits = [2.0, -1.0, 0.5]
    scaled = [math.exp(v / 1.382516) for v in logits]
    probs = inf.calibrated_probabilities(torch.tensor(logits))
    assert probs.tolist() == pytest.approx([v / sum(scaled) for v in scaled])
    assert probs.sum().item() == pytest.approx(1.0)
    assert probs.argsort().tolist() == torch.tensor(logits).argsort().tolist()


def test_unsure_is_strictly_below_tau() -> None:
    assert inf.is_unsure(math.nextafter(inf.TAU, 0))
    assert not inf.is_unsure(inf.TAU)


@pytest.mark.parametrize(("confidence", "unsure"), [(0.98, True), (0.99, False)])
def test_prediction_output(confidence: float, unsure: bool) -> None:
    # Logit gap that gives exactly this calibrated confidence against nine equal classes.
    gap = inf.TEMPERATURE * math.log(9 * confidence / (1 - confidence))
    logits = [0.0] * 10
    logits[CLASS_NAMES.index("River")] = gap
    result = inf.Predictor(FixedLogits(logits), _transform(), torch.device("cpu")).predict(_tile())
    assert result.label == "River"
    assert result.confidence == pytest.approx(confidence, abs=1e-6)
    assert result.unsure is unsure
    assert {name for name, _ in result.ranked} == set(CLASS_NAMES)
    probs = [p for _, p in result.ranked]
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) == pytest.approx(1.0)


def test_grad_cam_overlay_is_a_valid_image_and_leaves_no_gradients() -> None:
    torch.manual_seed(0)
    model = build_resnet18(pretrained=False)
    predictor = inf.Predictor(model, _transform(), torch.device("cpu"))
    assert not model.training
    overlay = predictor.explain(_tile(), "Forest")
    assert overlay.shape == (512, 512, 3)
    assert overlay.dtype == np.uint8
    assert all(p.grad is None for p in model.parameters())


# ---------------------------------------------------------------------------- artifacts


def test_changed_artifacts_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt, calibration = tmp_path / "best.pt", tmp_path / "cal.json"
    with pytest.raises(inf.ArtifactError, match="restore_model"):
        inf.verify_artifacts(ckpt, calibration)

    ckpt.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    good = {"temperature": inf.TEMPERATURE, "tau": inf.TAU, "checkpoint_sha256": digest}
    calibration.write_text(json.dumps(good))
    with pytest.raises(inf.ArtifactError, match="SHA-256"):
        inf.verify_artifacts(ckpt, calibration)

    monkeypatch.setattr(inf, "CHECKPOINT_SHA256", digest)
    inf.verify_artifacts(ckpt, calibration)
    for key in ("temperature", "tau"):
        calibration.write_text(json.dumps({**good, key: 0.5}))
        with pytest.raises(inf.ArtifactError, match=key):
            inf.verify_artifacts(ckpt, calibration)


# ---------------------------------------- smoke tests: real model, validation tiles only


@pytest.mark.data
@pytest.mark.skipif(
    not (inf.DEFAULT_CHECKPOINT.is_file() and default_image_dir(DATA_ROOT).is_dir()),
    reason="needs the final checkpoint (scripts/restore_model.py) and the EuroSAT tiles",
)
def test_real_model_on_validation_tiles() -> None:
    predictor = inf.load_predictor(device="cpu")
    cfg = load_config(REPO_ROOT / "configs" / "resnet18.yaml")
    val = build_datasets(cfg)[0]["val"]
    correct = 0
    for i in range(0, len(val), len(val) // 20):
        sample = val.samples[i]
        tile = inf.to_tile(inf.read_image(val.image_dir / sample.relpath))
        assert torch.equal(predictor.preprocess(tile)[0], val[i][0])
        result = predictor.predict(tile)
        assert sum(p for _, p in result.ranked) == pytest.approx(1.0)
        assert result.unsure == (result.confidence < 0.988838)
        correct += result.label == CLASS_NAMES[sample.label]
    assert correct >= 18  # saved validation accuracy is 0.99
    overlay = predictor.explain(tile, result.label)
    assert not np.array_equal(overlay, inf.enlarge(tile))
