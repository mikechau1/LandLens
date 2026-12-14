"""Container steps of the Vertex AI pipeline: thin wrappers around the existing LandLens scripts.

``prepare``, ``train`` and ``evaluate`` run ``scripts/download_data.py``, ``scripts/train.py`` and
``scripts/evaluate.py``. The scripts work in a scratch directory inside the container, with the
same relative paths as a local run; results are then copied to the paths given by the pipeline
(Cloud Storage, which Vertex AI mounts at ``/gcs``).

Only the validation split is ever evaluated: no option here selects another split.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(os.environ.get("LANDLENS_WORK_DIR", "/tmp/landlens"))
GCS_MOUNT = Path("/gcs")

ARCHIVE = "EuroSAT_RGB.zip"
DATASET_INFO = "dataset.json"
TRAINING_INFO = "training.json"
EXPERIMENT = "vertex"

# SHA-256 of data/eurosat/manifest.csv, which lists every tile with its label and own SHA-256.
# It identifies the exact images used by the completed experiments.
TILES_SHA256 = "f045c8fc0eed328e7a18a2cdf3dad3a5f6ecffad35396f32d621084c9c4d472d"

TENSORBOARD_SYNC_SECONDS = 30
# Parallel data loading needs shared memory, which containers may limit (Docker: 64 MB).
MIN_SHARED_MEMORY = 1 << 30
SPLIT_FLAGS: list[str] = []  # tests only: files describing their synthetic dataset


class StepError(RuntimeError):
    """Raised when a pipeline step cannot continue safely."""


def local_path(uri: str) -> Path:
    """Map ``gs://bucket/x`` to its mounted path; leave ordinary paths unchanged."""
    return GCS_MOUNT / uri.removeprefix("gs://") if uri.startswith("gs://") else Path(uri)


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_script(name: str, *args: str) -> None:
    command = [sys.executable, str(REPO_ROOT / "scripts" / name), *args]
    print("+", *command, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    code = subprocess.run(command, cwd=WORK_DIR, check=False).returncode
    if code != 0:
        raise StepError(f"{name} failed with exit code {code}")


# ----------------------------------------------------------------------------- dataset


def check_dataset() -> dict[str, Any]:
    """Require exactly the tiles, file list and split of the completed experiments."""
    from landlens.data.splits import default_image_dir, load_split_spec, scan_manifest

    tiles = sha256(WORK_DIR / "data" / "eurosat" / "manifest.csv")
    if tiles != TILES_SHA256:
        raise StepError(f"dataset differs from the one used so far: {tiles} != {TILES_SHA256}")
    manifest = scan_manifest(default_image_dir(WORK_DIR / "data"))
    spec = load_split_spec(REPO_ROOT / "splits" / "eurosat_70_15_15.json")
    spec.verify_manifest(manifest)
    return {
        "tiles": len(manifest),
        "tiles_sha256": tiles,
        "manifest_sha256": spec.manifest_sha256,
        "train_indices_sha256": spec.train_indices_sha256,
        "split_seed": spec.split_seed,
    }


def prepare(dataset_dir: Path) -> None:
    """Download and verify EuroSAT, then store it as one archive for the next steps."""
    run_script("download_data.py", "--root", "data")
    info = check_dataset()
    images = WORK_DIR / "data" / "eurosat" / "2750"
    archive = WORK_DIR / ARCHIVE
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:  # JPEGs do not compress
        for path in sorted(images.rglob("*.jpg")):
            zf.write(path, f"2750/{path.relative_to(images).as_posix()}")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, dataset_dir / ARCHIVE)
    write_json(dataset_dir / DATASET_INFO, {**info, "archive_sha256": sha256(archive)})


def install_dataset(dataset_dir: Path) -> None:
    """Unpack the prepared archive; ``download_data.py`` verifies every tile again."""
    archive = WORK_DIR / ARCHIVE
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dataset_dir / ARCHIVE, archive)
    run_script("download_data.py", "--root", "data", "--archive", str(archive))
    archive.unlink()
    check_dataset()


# ----------------------------------------------------------------------------- training


def loader_workers(shm: Path = Path("/dev/shm")) -> int:
    """The project default of 4 workers, or 0 if the container has too little shared memory."""
    if shm.is_dir() and shutil.disk_usage(shm).total < MIN_SHARED_MEMORY:
        print("# little shared memory: loading data in the main process", flush=True)
        return 0
    return 4


def train_overrides(
    *,
    device: str,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    patience: int,
    train_fraction: float,
    seed: int,
    num_workers: int = 4,
) -> list[str]:
    """Overrides for ``scripts/train.py``; everything else comes from ``configs/<model>.yaml``."""
    gpu = device == "gpu"
    return [
        f"seed={seed}",
        f"data.train_fraction={train_fraction}",
        f"data.num_workers={num_workers}",
        f"optimizer.lr={learning_rate}",
        f"train.batch_size={batch_size}",
        f"train.epochs={epochs}",
        f"train.early_stopping_patience={patience if patience > 0 else 'null'}",
        # "cuda", not "auto": stop at once instead of training on the CPU of a paid GPU machine.
        f"train.device={'cuda' if gpu else 'cpu'}",
        f"train.amp={'true' if gpu else 'false'}",
        f"logging.experiment={EXPERIMENT}",
    ]


def config_path(architecture: str) -> Path:
    return REPO_ROOT / "configs" / f"{architecture}.yaml"


class EventMirror(threading.Thread):
    """Copy a run's TensorBoard event files to another directory while training writes them.

    Training always logs to its normal local run directory. Whole files are copied because Cloud
    Storage objects cannot be appended to; they stay small (about 26 KB for the 30-epoch run).
    """

    def __init__(self, source: Path, target: Path, every: float = TENSORBOARD_SYNC_SECONDS):
        super().__init__(daemon=True)
        self.source, self.target, self.every = source, target, every
        self._sizes: dict[Path, int] = {}
        self._stop_requested = threading.Event()

    def sync(self) -> None:
        for path in self.source.glob("events.out.tfevents.*"):
            size = path.stat().st_size
            if self._sizes.get(path) == size:
                continue
            try:
                self.target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, self.target / path.name)
                self._sizes[path] = size
            except OSError as exc:  # charts must never stop a training run
                print(f"# TensorBoard copy failed, will retry: {exc}", flush=True)

    def run(self) -> None:
        while not self._stop_requested.wait(self.every):
            self.sync()

    def __enter__(self) -> "EventMirror":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop_requested.set()
        self.join()
        self.sync()


def train(dataset_dir: Path, model_dir: Path, *, architecture: str, **params: Any) -> None:
    """Train with ``scripts/train.py`` and save the best checkpoint, history and provenance."""
    from landlens.config import load_config

    config = config_path(architecture)
    overrides = train_overrides(**params, num_workers=loader_workers())
    cfg = load_config(config, overrides=overrides)  # stop on bad values before any work
    if cfg.train.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise StepError("no usable GPU: check the accelerator and the NVIDIA driver path")
    install_dataset(dataset_dir)

    flags = [flag for item in overrides for flag in ("-o", item)]
    arguments = ["--config", str(config), *flags, *SPLIT_FLAGS]
    run_dir = WORK_DIR / cfg.run_dir
    tensorboard_dir = os.environ.get("AIP_TENSORBOARD_LOG_DIR")  # set by Vertex AI
    if tensorboard_dir:
        with EventMirror(run_dir, local_path(tensorboard_dir) / cfg.run_name):
            run_script("train.py", *arguments)
    else:
        run_script("train.py", *arguments)

    checkpoint = WORK_DIR / cfg.checkpoint_dir / "best.pt"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, model_dir / checkpoint.name)
    for path in sorted(run_dir.iterdir()):
        if path.is_file():
            shutil.copyfile(path, model_dir / path.name)
    write_json(
        model_dir / TRAINING_INFO,
        {
            "source_commit": os.environ.get("LANDLENS_SOURCE_COMMIT", "unknown"),
            "seed": cfg.seed,
            "effective_config": cfg.to_dict(),
            "checkpoint_sha256": sha256(checkpoint),
        },
    )


# ----------------------------------------------------------------------------- evaluation


def evaluate(dataset_dir: Path, model_dir: Path, evaluation_dir: Path) -> None:
    """Score the best checkpoint on the validation split with ``scripts/evaluate.py``."""
    checkpoint = WORK_DIR / "best.pt"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_dir / checkpoint.name, checkpoint)
    expected = json.loads((model_dir / TRAINING_INFO).read_text("utf-8"))["checkpoint_sha256"]
    if sha256(checkpoint) != expected:
        raise StepError("the checkpoint changed between training and evaluation")
    install_dataset(dataset_dir)

    out = WORK_DIR / "evaluation"
    # Small batches fit into a container's default shared memory and do not change the metrics.
    run_script(
        "evaluate.py",
        *("--checkpoint", str(checkpoint), "--split", "val", "--out-dir", str(out)),
        *("--device", "auto", "--batch-size", "16", *SPLIT_FLAGS),
    )
    report = json.loads((out / "metrics.json").read_text("utf-8"))
    if report["split"] != "val" or report["checkpoint"]["sha256"] != expected:
        raise StepError("the evaluation report is not for this checkpoint on the validation split")
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(out.iterdir()):
        shutil.copyfile(path, evaluation_dir / path.name)


# ----------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)

    sub = steps.add_parser("prepare")
    sub.add_argument("--dataset", type=Path, required=True)

    sub = steps.add_parser("train")
    sub.add_argument("--dataset", type=Path, required=True)
    sub.add_argument("--model", type=Path, required=True)
    sub.add_argument("--architecture", choices=("resnet18", "smallcnn"), required=True)
    sub.add_argument("--device", choices=("gpu", "cpu"), required=True)
    sub.add_argument("--learning-rate", type=float, required=True)
    sub.add_argument("--batch-size", type=int, required=True)
    sub.add_argument("--epochs", type=int, required=True)
    sub.add_argument("--patience", type=int, required=True, help="0 turns early stopping off.")
    sub.add_argument("--train-fraction", type=float, required=True)
    sub.add_argument("--seed", type=int, required=True)

    sub = steps.add_parser("evaluate")
    sub.add_argument("--dataset", type=Path, required=True)
    sub.add_argument("--model", type=Path, required=True)
    sub.add_argument("--evaluation", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = vars(build_parser().parse_args(argv))
    step = args.pop("step")
    if step == "prepare":
        prepare(args["dataset"])
    elif step == "train":
        train(args.pop("dataset"), args.pop("model"), **args)
    else:
        evaluate(args["dataset"], args["model"], args["evaluation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
