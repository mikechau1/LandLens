"""Vertex AI container steps on synthetic tiles. No Google Cloud access, no real dataset."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from landlens.config import load_config
from landlens.training import load_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]

# The selected experiment, as stored in its checkpoint (see also the data test below).
SELECTED = {
    "learning_rate": 0.0003,
    "batch_size": 64,
    "epochs": 30,
    "patience": 5,
    "train_fraction": 1.0,
    "seed": 0,
}


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load(REPO_ROOT / "cloud" / "vertex_ai" / "steps.py")
    monkeypatch.setattr(module, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(module, "GCS_MOUNT", tmp_path / "gcs")
    monkeypatch.delenv("AIP_TENSORBOARD_LOG_DIR", raising=False)
    # The steps start scripts outside the repository, where coverage cannot find its settings and
    # would write data that pytest-cov fails to combine. Do not measure those processes.
    monkeypatch.delenv("COV_CORE_DATAFILE", raising=False)
    return module


@pytest.fixture
def tiny(steps: ModuleType, synthetic_data, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Steps that read the synthetic tiles instead of installing EuroSAT."""
    data_root, split_path, stats_path = synthetic_data

    def install(dataset_dir: Path) -> None:
        steps.WORK_DIR.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(steps, "install_dataset", install)
    monkeypatch.setattr(steps, "loader_workers", lambda: 0)
    flags = ["--split-path", str(split_path), "--stats-path", str(stats_path)]
    monkeypatch.setattr(steps, "SPLIT_FLAGS", flags)
    plain = steps.train_overrides
    monkeypatch.setattr(
        steps, "train_overrides", lambda **kw: [*plain(**kw), f"data.root={data_root.as_posix()}"]
    )
    return steps


def _train(steps: ModuleType, model_dir: Path) -> None:
    args = ["--architecture", "smallcnn", "--device", "cpu", "--learning-rate", "0.001"]
    args += ["--batch-size", "32", "--epochs", "2", "--patience", "0"]
    args += ["--train-fraction", "1.0", "--seed", "3"]
    assert steps.main(["train", "--dataset", "unused", "--model", str(model_dir), *args]) == 0


def _tags(folder: Path) -> set[str]:
    events = EventAccumulator(str(folder))
    events.Reload()
    return set(events.Tags()["scalars"])


def test_train_and_evaluate_with_the_real_scripts(
    tiny: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIP_TENSORBOARD_LOG_DIR", "gs://bucket/runs/one/logs")
    monkeypatch.setenv("LANDLENS_SOURCE_COMMIT", "abc123")
    model, evaluation = tmp_path / "model", tmp_path / "evaluation"
    _train(tiny, model)

    saved = {p.name for p in model.iterdir() if not p.name.startswith("events")}
    assert saved == {
        *("best.pt", "config.yaml", "history.jsonl", "meta.json", "summary.json", "training.json")
    }
    info = json.loads((model / "training.json").read_text("utf-8"))
    digest = hashlib.sha256((model / "best.pt").read_bytes()).hexdigest()
    assert (info["checkpoint_sha256"], info["seed"]) == (digest, 3)
    assert info["source_commit"] == "abc123"
    assert info["effective_config"] == load_checkpoint(model / "best.pt")["config"]
    assert info["effective_config"]["logging"]["experiment"] == "vertex"

    # Vertex AI TensorBoard gets the same events that the local log keeps.
    cloud = tmp_path / "gcs/bucket/runs/one/logs/smallcnn_aug-on_frac-100_seed-3"
    expected = {"train/loss", "train/macro_f1", "val/loss", "val/acc", "val/macro_f1", "val/ece"}
    assert expected <= _tags(cloud)
    assert _tags(cloud) == _tags(model)

    steps_args = ["--model", str(model), "--evaluation", str(evaluation)]
    assert tiny.main(["evaluate", "--dataset", "unused", *steps_args]) == 0
    report = json.loads((evaluation / "metrics.json").read_text("utf-8"))
    assert (report["split"], report["num_samples"]) == ("val", 30)
    assert report["checkpoint"]["sha256"] == digest
    assert (evaluation / "confusion_matrix.csv").is_file()

    (model / "best.pt").write_bytes(b"changed")
    with pytest.raises(tiny.StepError, match="checkpoint changed"):
        tiny.main(["evaluate", "--dataset", "unused", *steps_args])


def test_without_vertex_only_the_local_log_is_written(tiny: ModuleType, tmp_path: Path) -> None:
    _train(tiny, tmp_path / "model")
    run_dir = tiny.WORK_DIR / "runs/vertex/smallcnn_aug-on_frac-100_seed-3"
    assert "val/macro_f1" in _tags(run_dir)
    assert not (tmp_path / "gcs").exists()


def test_events_are_copied_while_training_runs(steps: ModuleType, tmp_path: Path) -> None:
    source, target = tmp_path / "run", tmp_path / "cloud"
    source.mkdir()
    event_file = source / "events.out.tfevents.1"
    mirror = steps.EventMirror(source, target, every=3600)
    mirror.sync()
    assert not target.exists()
    for content in (b"epoch 1", b"epoch 1, epoch 2"):
        event_file.write_bytes(content)
        (source / "best.pt").write_bytes(b"weights")
        mirror.sync()
        assert [p.read_bytes() for p in target.iterdir()] == [content]


def test_a_failed_copy_does_not_stop_training(
    steps: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "events.out.tfevents.1").write_bytes(b"x")

    def fail(*args: object) -> None:
        raise OSError("storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(steps.shutil, "copyfile", fail)
        mirror = steps.EventMirror(tmp_path, tmp_path / "cloud", every=3600)
        mirror.sync()
    mirror.sync()
    assert (tmp_path / "cloud/events.out.tfevents.1").read_bytes() == b"x"


def test_defaults_only_change_the_documented_settings(steps: ModuleType) -> None:
    overrides = steps.train_overrides(device="gpu", **SELECTED)
    cloud = load_config(steps.config_path("resnet18"), overrides=overrides)
    expected = load_config(
        REPO_ROOT / "configs" / "resnet18.yaml",
        overrides=[
            *("train.device=cuda", "train.amp=true", "train.early_stopping_patience=5"),
            "logging.experiment=vertex",
        ],
    )
    assert cloud == expected


@pytest.mark.data
@pytest.mark.skipif(
    not (REPO_ROOT / "checkpoints/final/resnet18_aug-on_frac-100_seed-0/best.pt").is_file(),
    reason="final checkpoint not restored",
)
def test_defaults_repeat_the_selected_experiment(steps: ModuleType) -> None:
    path = REPO_ROOT / "checkpoints/final/resnet18_aug-on_frac-100_seed-0/best.pt"
    selected = load_checkpoint(path)["config"]
    overrides = steps.train_overrides(device="gpu", **SELECTED)
    cloud = load_config(steps.config_path("resnet18"), overrides=overrides).to_dict()
    selected["logging"]["experiment"] = "vertex"
    assert cloud == selected


def test_cpu_option_and_small_shared_memory(
    steps: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(
        steps.config_path("smallcnn"),
        overrides=steps.train_overrides(device="cpu", **{**SELECTED, "patience": 0}),
    )
    assert (cfg.train.device, cfg.train.amp) == ("cpu", False)
    assert cfg.train.early_stopping_patience is None
    assert steps.loader_workers(tmp_path / "missing") == 4
    monkeypatch.setattr(steps, "MIN_SHARED_MEMORY", 1 << 60)
    assert steps.loader_workers(tmp_path) == 0


@pytest.mark.parametrize("gpu_visible", [False, True])
@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_only_gpu_training_needs_a_visible_gpu(
    steps: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    gpu_visible: bool,
) -> None:
    class DatasetReachedError(Exception):
        pass

    def install(dataset_dir: Path) -> None:
        raise DatasetReachedError

    monkeypatch.setattr(steps, "install_dataset", install)
    monkeypatch.setattr("torch.cuda.is_available", lambda: gpu_visible)
    stops = device == "gpu" and not gpu_visible
    # Without a GPU, the step must stop before it touches the dataset.
    with pytest.raises(steps.StepError if stops else DatasetReachedError) as error:
        steps.train(tmp_path, tmp_path, architecture="resnet18", device=device, **SELECTED)
    assert ("no usable GPU" in str(error.value)) == stops


def test_image_sets_the_nvidia_driver_environment() -> None:
    docker = (REPO_ROOT / "cloud" / "vertex_ai" / "Dockerfile").read_text("utf-8")
    settings = {
        word for line in docker.splitlines() if line.startswith("ENV ") for word in line.split()[1:]
    }
    assert {
        "LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
        "NVIDIA_VISIBLE_DEVICES=all",
        "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
    } <= settings
    assert docker.count("--extra cu126") == 2
    assert "--extra cpu" not in docker


def test_the_test_split_cannot_be_selected(steps: ModuleType) -> None:
    common = ["evaluate", "--dataset", "d", "--model", "m", "--evaluation", "e"]
    with pytest.raises(SystemExit):
        steps.build_parser().parse_args([*common, "--split", "test"])
    for name in ("steps.py", "pipeline.py", "launch.py"):
        source = (REPO_ROOT / "cloud" / "vertex_ai" / name).read_text("utf-8")
        assert '"test"' not in source


def test_wrong_dataset_and_failed_scripts_stop_the_step(steps: ModuleType) -> None:
    folder = steps.WORK_DIR / "data" / "eurosat"
    folder.mkdir(parents=True)
    (folder / "manifest.csv").write_text("different tiles")
    with pytest.raises(steps.StepError, match="dataset differs"):
        steps.check_dataset()
    with pytest.raises(steps.StepError, match="exit code 2"):
        steps.run_script("train.py", "--config", "missing.yaml")


def test_container_holds_every_file_the_steps_use() -> None:
    docker = (REPO_ROOT / "cloud" / "vertex_ai" / "Dockerfile").read_text("utf-8")
    allowed = (REPO_ROOT / "cloud" / "vertex_ai" / ".gcloudignore").read_text("utf-8").split("\n")
    for name in ("download_data.py", "train.py", "evaluate.py"):
        assert f"scripts/{name}" in docker
        assert f"!/scripts/{name}" in allowed
    for name in ("configs", "splits", "src"):
        assert f"COPY {name} {name}" in docker
        assert f"!/{name}/" in allowed
    assert "/*" in allowed
    assert sys.version_info[:2] == (3, 12)
    assert "FROM python:3.12" in docker
