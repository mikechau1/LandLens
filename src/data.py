"""EuroSAT RGB data pipeline: download, splits, normalization, transforms, datasets.

This module is the single source of truth for preprocessing. train.py, evaluate.py,
predict.py and the Gradio app must all build their transforms through it.

Paths default to <repo>/data and <repo>/splits and can be overridden with the
LANDLENS_DATA_DIR / LANDLENS_SPLITS_DIR environment variables or explicit arguments.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.datasets import EuroSAT
from torchvision.transforms import v2
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]

SPLIT_SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15
TRAIN_FRACTIONS = (10, 50, 100)  # percent of the training split

# Folder names in EuroSAT (torchvision's sorted ImageFolder order = label index).
CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
DISPLAY_NAMES = {
    "AnnualCrop": "Annual Crop", "Forest": "Forest",
    "HerbaceousVegetation": "Herbaceous Vegetation", "Highway": "Highway",
    "Industrial": "Industrial", "Pasture": "Pasture", "PermanentCrop": "Permanent Crop",
    "Residential": "Residential", "River": "River", "SeaLake": "Sea/Lake",
}
NUM_CLASSES = len(CLASS_NAMES)

NATIVE_SIZE = 64
INPUT_SIZE = {"cnn": 64, "resnet18": 224}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NORM_STATS_FILE = "norm_stats.json"


# --------------------------------------------------------------------------- paths
def default_data_dir() -> Path:
    return Path(os.environ.get("LANDLENS_DATA_DIR", REPO_ROOT / "data"))


def default_splits_dir() -> Path:
    return Path(os.environ.get("LANDLENS_SPLITS_DIR", REPO_ROOT / "splits"))


def find_image_root(data_dir: str | Path | None = None) -> Path:
    """Locate the folder holding the 10 class sub-folders.

    Supports torchvision's layout (<data_dir>/eurosat/2750) and common manual/Kaggle
    layouts (<data_dir>/2750, <data_dir>/EuroSAT, or <data_dir> itself).
    """
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    for cand in (data_dir / "eurosat" / "2750", data_dir / "2750", data_dir / "EuroSAT", data_dir):
        if (cand / CLASS_NAMES[0]).is_dir():
            return cand
    raise FileNotFoundError(
        f"EuroSAT images not found under {data_dir}. Run scripts/prepare_data.py "
        "or pass --data-dir / set LANDLENS_DATA_DIR."
    )


# ------------------------------------------------------------------------ dataset
def load_eurosat(data_dir: str | Path | None = None, download: bool = False) -> EuroSAT:
    """Load (and optionally download) EuroSAT RGB via torchvision into <data_dir>/eurosat."""
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    ds = EuroSAT(root=str(data_dir), download=download)
    if ds.classes != CLASS_NAMES:
        raise RuntimeError(f"Unexpected EuroSAT classes: {ds.classes}")
    return ds


def eurosat_index(ds: EuroSAT) -> pd.DataFrame:
    """Table of all images: filename relative to the image root (posix), label, class_name."""
    root = Path(ds.root) / "eurosat" / "2750"
    rows = [
        (Path(p).relative_to(root).as_posix(), label, CLASS_NAMES[label])
        for p, label in ds.samples
    ]
    return pd.DataFrame(rows, columns=["filename", "label", "class_name"])


# ------------------------------------------------------------------------- splits
def stratified_split(
    labels: np.ndarray, seed: int = SPLIT_SEED,
    val_frac: float = VAL_FRAC, test_frac: float = TEST_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/val/test index split with exact sizes (70/15/15 by default)."""
    labels = np.asarray(labels)
    idx = np.arange(len(labels))
    n_val = round(len(labels) * val_frac)
    n_test = round(len(labels) * test_frac)
    train_idx, hold_idx = train_test_split(
        idx, test_size=n_val + n_test, stratify=labels, random_state=seed)
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=n_test, stratify=labels[hold_idx], random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def nested_train_subsets(
    train_idx: np.ndarray, labels: np.ndarray,
    fractions: tuple[int, ...] = TRAIN_FRACTIONS, seed: int = SPLIT_SEED,
) -> dict[int, np.ndarray]:
    """Stratified, nested subsets of the training indices (10% ⊂ 50% ⊂ 100%).

    Each smaller subset is sampled from the next larger one, so nesting holds by
    construction. Only training indices are ever used.
    """
    labels = np.asarray(labels)
    current = np.asarray(train_idx)
    n_total = len(current)
    subsets = {}
    for frac in sorted(fractions, reverse=True):
        n = round(n_total * frac / 100)
        if n < len(current):
            current, _ = train_test_split(
                current, train_size=n, stratify=labels[current], random_state=seed)
        subsets[frac] = np.sort(current)
    return subsets


def split_csv_name(split: str, fraction: int = 100) -> str:
    if split == "train":
        return "train.csv" if fraction == 100 else f"train_{fraction}.csv"
    if split in ("val", "test"):
        return f"{split}.csv"
    raise ValueError(f"Unknown split: {split}")


def make_split_files(
    data_dir: str | Path | None = None, splits_dir: str | Path | None = None,
    seed: int = SPLIT_SEED, download: bool = True,
) -> dict[str, pd.DataFrame]:
    """Create train/val/test CSVs plus nested training-subset CSVs and a class-count summary."""
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir()
    splits_dir.mkdir(parents=True, exist_ok=True)

    index = eurosat_index(load_eurosat(data_dir, download=download))
    labels = index["label"].to_numpy()
    train_idx, val_idx, test_idx = stratified_split(labels, seed=seed)
    subsets = nested_train_subsets(train_idx, labels, seed=seed)

    tables = {"val": index.iloc[val_idx], "test": index.iloc[test_idx]}
    for frac, sub_idx in subsets.items():
        tables[f"train_{frac}"] = index.iloc[sub_idx]

    files = {"val": "val.csv", "test": "test.csv"}
    files.update({f"train_{f}": split_csv_name("train", f) for f in subsets})
    for key, df in tables.items():
        df.to_csv(splits_dir / files[key], index=False, lineterminator="\n")

    summary = pd.DataFrame({key: df["class_name"].value_counts() for key, df in tables.items()})
    summary = summary.reindex(CLASS_NAMES)
    summary.loc["TOTAL"] = summary.sum()
    summary.index.name = "class_name"
    summary.to_csv(splits_dir / "split_summary.csv", lineterminator="\n")
    return tables


def read_split(split: str, fraction: int = 100, splits_dir: str | Path | None = None) -> pd.DataFrame:
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir()
    path = splits_dir / split_csv_name(split, fraction)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run scripts/prepare_data.py first.")
    return pd.read_csv(path)


# ------------------------------------------------------------------ normalization
def compute_norm_stats(image_root: Path, filenames) -> dict:
    """Exact per-channel mean/std (pixel values in [0, 1]) over the given images."""
    filenames = list(filenames)
    total = np.zeros(3)
    total_sq = np.zeros(3)
    n_pixels = 0
    for name in tqdm(filenames, desc="norm stats"):
        x = np.asarray(Image.open(image_root / name).convert("RGB"), dtype=np.float64) / 255.0
        total += x.sum(axis=(0, 1))
        total_sq += (x ** 2).sum(axis=(0, 1))
        n_pixels += x.shape[0] * x.shape[1]
    mean = total / n_pixels
    std = np.sqrt(total_sq / n_pixels - mean ** 2)
    return {"mean": mean.round(6).tolist(), "std": std.round(6).tolist(),
            "n_images": len(filenames), "computed_on": "train split (train.csv) only"}


def make_norm_stats(data_dir=None, splits_dir=None) -> dict:
    """Compute normalization stats from the full training split and save them as JSON."""
    splits_dir = Path(splits_dir) if splits_dir else default_splits_dir()
    train = read_split("train", 100, splits_dir)
    stats = compute_norm_stats(find_image_root(data_dir), train["filename"])
    (splits_dir / NORM_STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def get_normalization(model_name: str, splits_dir=None) -> tuple[tuple, tuple]:
    """(mean, std): ImageNet for ResNet-18, training-split stats for the custom CNN."""
    if model_name == "resnet18":
        return IMAGENET_MEAN, IMAGENET_STD
    if model_name == "cnn":
        splits_dir = Path(splits_dir) if splits_dir else default_splits_dir()
        path = splits_dir / NORM_STATS_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run scripts/prepare_data.py first.")
        stats = json.loads(path.read_text())
        return tuple(stats["mean"]), tuple(stats["std"])
    raise ValueError(f"Unknown model: {model_name}")


# --------------------------------------------------------------------- transforms
class RandomRot90(torch.nn.Module):
    """Rotate a CHW tensor by a random multiple of 90 degrees."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(0, 4, (1,)))
        return torch.rot90(x, k, dims=(-2, -1))


def build_transform(model_name: str, augment: bool = False, splits_dir=None) -> v2.Compose:
    """Preprocessing for one model. augment=True only for the training split.

    Pipeline: PIL -> float [0,1] -> resize to native 64x64 (no-op for EuroSAT, makes
    arbitrary uploads match training data) -> [flips + rot90] -> [resize 224 for ResNet]
    -> normalize.
    """
    if model_name not in INPUT_SIZE:
        raise ValueError(f"Unknown model: {model_name}")
    mean, std = get_normalization(model_name, splits_dir)
    steps = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.ToPureTensor(),
        v2.Resize((NATIVE_SIZE, NATIVE_SIZE), antialias=True),
    ]
    if augment:
        steps += [v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.5), RandomRot90()]
    size = INPUT_SIZE[model_name]
    if size != NATIVE_SIZE:
        steps.append(v2.Resize((size, size), antialias=True))
    steps.append(v2.Normalize(mean, std))
    return v2.Compose(steps)


def preprocess_image(image: Image.Image, model_name: str, splits_dir=None) -> torch.Tensor:
    """Inference preprocessing for a single PIL image -> batch tensor [1, 3, H, W]."""
    transform = build_transform(model_name, augment=False, splits_dir=splits_dir)
    return transform(image.convert("RGB")).unsqueeze(0)


# ----------------------------------------------------------------------- datasets
class EuroSATSplit(Dataset):
    """Images listed in a split DataFrame (filename, label), loaded from image_root."""

    def __init__(self, image_root: Path, table: pd.DataFrame, transform=None):
        self.image_root = Path(image_root)
        self.filenames = table["filename"].tolist()
        self.labels = table["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, i: int):
        with Image.open(self.image_root / self.filenames[i]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def build_dataset(
    split: str, model_name: str, augment: bool = False, fraction: int = 100,
    data_dir=None, splits_dir=None,
) -> EuroSATSplit:
    """Dataset for one split and model. Augmentation and fractions are train-only."""
    if split != "train" and augment:
        raise ValueError("Augmentation may only be applied to the training split.")
    if split != "train" and fraction != 100:
        raise ValueError("Training fractions apply only to the training split.")
    if fraction not in TRAIN_FRACTIONS:
        raise ValueError(f"fraction must be one of {TRAIN_FRACTIONS}")
    table = read_split(split, fraction, splits_dir)
    transform = build_transform(model_name, augment=augment, splits_dir=splits_dir)
    return EuroSATSplit(find_image_root(data_dir), table, transform)
