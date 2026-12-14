"""Single-image inference with the final, frozen LandLens model (no UI code).

``load_predictor`` checks the checkpoint's SHA-256 and the frozen calibration before anything is
used. The steps for one image are:

1. ``read_image``: accept 8-bit PNG/JPEG files only, convert to RGB.
2. ``to_tile``: center-crop to a square and resize to 64x64, the native EuroSAT size (ADR 0001).
   A 64x64 image passes through unchanged.
3. The evaluation transform used for every reported score: bilinear resize to 128x128, scale to
   [0, 1], normalize with the statistics stored in the checkpoint.
4. ``softmax(logits / T)``; the result is "unsure" when the largest probability is below tau.
"""

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision.transforms import v2

from landlens.data.eurosat import CLASS_NAMES, IMAGE_SIZE
from landlens.data.transforms import NormalizationStats, build_eval_transform
from landlens.interpret import TILE_PX, grad_cam, overlay_rgb, scale_cam
from landlens.training import load_checkpoint, model_from_checkpoint, resolve_device

# Frozen before the test evaluation. Never tune these.
CHECKPOINT_SHA256 = "12d4540ae5f87afcdf37d554f4a782a0f91ba496fdd3358fa969bbd459eb5e5a"
TEMPERATURE = 1.382516
TAU = 0.988838

REPO_ROOT = Path(__file__).resolve().parents[2]
# Not under checkpoints/ablation/: the sweep runner owns that folder and would report a lone
# best.pt there as a conflicting run.
DEFAULT_CHECKPOINT = (
    REPO_ROOT / "checkpoints" / "final" / "resnet18_aug-on_frac-100_seed-0" / "best.pt"
)
# Set by whoever runs the app, never by its visitors. The file name in the repository is fixed.
MODEL_REPO_VARIABLE = "LANDLENS_MODEL_REPO_ID"
MODEL_REVISION_VARIABLE = "LANDLENS_MODEL_REVISION"
MODEL_FILENAME = "best.pt"
DEFAULT_CALIBRATION = REPO_ROOT / "calibration" / "calibration_frozen.json"

# 8x8 cells at 128 px input. layer4 has only 4x4 and peaks at the tile center almost regardless
# of the image, so layer3 says more about the individual tile.
CAM_LAYER = "layer3"
MIN_SIDE = 32
MAX_SIDE = 4096


class ArtifactError(RuntimeError):
    """The checkpoint or calibration file is missing or is not the frozen one."""


class ImageInputError(ValueError):
    """The uploaded file cannot be classified; the message is written for end users."""


@dataclass(frozen=True)
class Prediction:
    """Calibrated probabilities of one image, highest first."""

    ranked: tuple[tuple[str, float], ...]
    unsure: bool

    @property
    def label(self) -> str:
        return self.ranked[0][0]

    @property
    def confidence(self) -> float:
        return self.ranked[0][1]


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def resolve_checkpoint() -> Path:
    """Return the checkpoint file: from the configured Hugging Face repository, else local.

    The result is not trusted yet; ``load_predictor`` checks its SHA-256 before loading it.
    """
    repo_id = os.environ.get(MODEL_REPO_VARIABLE, "").strip()
    revision = os.environ.get(MODEL_REVISION_VARIABLE, "").strip() or None
    if not repo_id:
        if DEFAULT_CHECKPOINT.is_file():
            return DEFAULT_CHECKPOINT
        raise ArtifactError(
            f"no model checkpoint. Set {MODEL_REPO_VARIABLE} to a Hugging Face model repository "
            "(owner/name), or run `python scripts/restore_model.py` for local use."
        )
    from huggingface_hub import hf_hub_download  # part of the `app` extra
    from huggingface_hub.errors import EntryNotFoundError, HFValidationError

    try:
        # token=False: the repository is public, so no stored credentials are ever sent.
        return Path(hf_hub_download(repo_id, MODEL_FILENAME, revision=revision, token=False))
    except (EntryNotFoundError, HFValidationError, OSError) as exc:  # OSError: any HTTP failure
        raise ArtifactError(
            f"could not download {MODEL_FILENAME} from Hugging Face model repository {repo_id!r} "
            f"(revision {revision or 'main'}). Check {MODEL_REPO_VARIABLE} and "
            f"{MODEL_REVISION_VARIABLE}, and that the repository is public. "
            f"Cause: {type(exc).__name__}"
        ) from exc


def verify_artifacts(checkpoint: Path, calibration: Path) -> None:
    """Raise unless both files are the frozen ones."""
    for path in (checkpoint, calibration):
        if not path.is_file():
            raise ArtifactError(f"{path} not found. Run `python scripts/restore_model.py` first.")
    digest = sha256_file(checkpoint)
    if digest != CHECKPOINT_SHA256:
        raise ArtifactError(f"{checkpoint} has SHA-256 {digest}, expected {CHECKPOINT_SHA256}")
    frozen = json.loads(calibration.read_text(encoding="utf-8"))
    expected = {
        "temperature": TEMPERATURE,
        "tau": TAU,
        "checkpoint_sha256": CHECKPOINT_SHA256,
    }
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ArtifactError(f"{calibration}: {key} is {frozen.get(key)!r}, expected {value!r}")


def read_image(path: str | Path) -> Image.Image:
    """Open an uploaded PNG or JPEG as 8-bit RGB, or raise :class:`ImageInputError`."""
    try:
        with Image.open(path, formats=("PNG", "JPEG")) as im:
            width, height = im.size
            if max(width, height) > MAX_SIDE:
                raise ImageInputError(
                    f"This image is too large ({width}×{height} pixels). "  # noqa: RUF001
                    f"Each side can have at most {MAX_SIDE} pixels."
                )
            if min(width, height) < MIN_SIDE:
                raise ImageInputError(
                    f"This image is too small ({width}×{height} pixels). "  # noqa: RUF001
                    f"Each side needs at least {MIN_SIDE} pixels; 64 is ideal."
                )
            if im.mode.startswith(("I", "F")):
                raise ImageInputError(
                    "This image stores more than 8 bits per pixel. "
                    "Please export it as a normal 8-bit RGB PNG or JPG."
                )
            # Match what browsers display. EuroSAT tiles carry no orientation tag.
            return ImageOps.exif_transpose(im).convert("RGB")
    except ImageInputError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageInputError("This image is too large. Please crop it first.") from exc
    except UnidentifiedImageError as exc:
        raise ImageInputError("This file is not a PNG or JPG image.") from exc
    except FileNotFoundError as exc:  # removed by the app's periodic cleanup
        raise ImageInputError("This upload has expired. Please upload the image again.") from exc
    except (OSError, SyntaxError, ValueError) as exc:  # truncated or damaged files
        raise ImageInputError("This image file is damaged and cannot be read.") from exc


def to_tile(image: Image.Image) -> Image.Image:
    """Center-crop to a square and resize to the native 64x64; 64x64 input is returned as is."""
    size = (IMAGE_SIZE, IMAGE_SIZE)
    if image.size == size:
        return image
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    square = image.crop((left, top, left + side, top + side))
    return square.resize(size, Image.Resampling.BILINEAR)


def calibrated_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.double() / TEMPERATURE, dim=-1)


def is_unsure(confidence: float) -> bool:
    return confidence < TAU


class Predictor:
    """The loaded model plus its evaluation transform. Safe to share between requests."""

    def __init__(self, model: nn.Module, transform: v2.Compose, device: torch.device) -> None:
        self.model = model.eval().to(device)
        self.transform = transform
        self.device = device
        self._lock = threading.Lock()  # Grad-CAM hooks must not see another request's forward

    def preprocess(self, tile: Image.Image) -> torch.Tensor:
        return self.transform(tile)[None].to(self.device)

    def predict(self, tile: Image.Image) -> Prediction:
        with self._lock, torch.inference_mode():
            logits = self.model(self.preprocess(tile))[0].cpu()
        probs = calibrated_probabilities(logits).tolist()
        ranked = sorted(zip(CLASS_NAMES, probs, strict=True), key=lambda item: -item[1])
        return Prediction(tuple(ranked), is_unsure(ranked[0][1]))

    def explain(self, tile: Image.Image, label: str) -> np.ndarray:
        """Grad-CAM overlay for ``label`` on the enlarged tile, ``(512, 512, 3)`` uint8."""
        with self._lock:
            target = [CLASS_NAMES.index(label)]
            _, maps = grad_cam(self.model, self.preprocess(tile), target, (CAM_LAYER,))
        return overlay_rgb(enlarge(tile), scale_cam(maps[CAM_LAYER][0].cpu()))


def enlarge(tile: Image.Image) -> np.ndarray:
    """The tile at display size with its real pixels visible."""
    return np.asarray(tile.resize((TILE_PX, TILE_PX), Image.Resampling.NEAREST))


def load_predictor(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    calibration: Path = DEFAULT_CALIBRATION,
    device: str = "auto",
) -> Predictor:
    """Verify the frozen artifacts and load the model once."""
    verify_artifacts(checkpoint, calibration)
    ckpt = load_checkpoint(checkpoint)
    if tuple(ckpt["class_names"]) != CLASS_NAMES:
        raise ArtifactError("checkpoint class order differs from the package's class list")
    model, cfg = model_from_checkpoint(ckpt)
    norm = ckpt["normalization"]
    transform = build_eval_transform(
        cfg.data, NormalizationStats(tuple(norm["mean"]), tuple(norm["std"]), norm["source"])
    )
    return Predictor(model, transform, resolve_device(device))
