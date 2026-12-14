"""Compile and launch checks for the Vertex AI pipeline. Google Cloud is always mocked.

Run in the environment from ``requirements.txt``: ``python -m pytest cloud/vertex_ai``. The tests of
the container steps need PyTorch instead and are in ``tests/test_vertex_steps.py``.
"""

import importlib
import inspect
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CLOUD = {
    "--project": "my-project",
    "--bucket": "my-bucket",
    "--image": "us-central1-docker.pkg.dev/my-project/landlens/trainer:0123abc",
    "--service-account": "landlens-pipeline@my-project.iam.gserviceaccount.com",
    "--tensorboard": "projects/123/locations/us-central1/tensorboards/456",
}
CLOUD_ARGS = [part for pair in CLOUD.items() for part in pair]


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(HERE))
    module = importlib.import_module("launch")
    monkeypatch.setattr(module, "BUILD_DIR", tmp_path / "build")
    return module


def _compiled(launch) -> dict:
    (path,) = launch.BUILD_DIR.glob("*.json")
    return json.loads(path.read_text("utf-8"))


def _training_job(spec: dict) -> dict:
    inputs = spec["components"]["comp-train-model"]["inputDefinitions"]["parameters"]
    return {name: value.get("defaultValue") for name, value in inputs.items()}


def _parameters(output: str) -> dict:
    return json.loads(re.search(r"# parameters: (\{.*?\n\})", output, re.DOTALL)[1])


def test_dry_run_compiles_and_never_contacts_google_cloud(launch, monkeypatch, capsys) -> None:
    def forbidden(*args: object) -> None:
        raise AssertionError("a dry run must not submit")

    monkeypatch.setattr(launch, "submit", forbidden)
    assert launch.main([]) == 0
    output = capsys.readouterr().out
    assert "dry run" in output
    parameters = _parameters(output)
    selected = {"architecture": "resnet18", "learning_rate": 0.0003, "batch_size": 64}
    selected |= {"epochs": 30, "patience": 5, "train_fraction": 1.0, "seed": 0}
    assert selected.items() <= parameters.items()
    # Every pipeline input gets a value, and nothing else is passed.
    assert set(_compiled(launch)["root"]["inputDefinitions"]["parameters"]) == set(parameters)


def test_steps_are_connected(launch) -> None:
    launch.main([])
    tasks = _compiled(launch)["root"]["dag"]["tasks"]
    assert set(tasks) == {"prepare-data", "train-model", "evaluate-model", "export-run"}

    def producers(task: str) -> dict[str, str]:
        inputs = tasks[task]["inputs"]["artifacts"]
        return {k: v["taskOutputArtifact"]["producerTask"] for k, v in inputs.items()}

    data, model = {"dataset": "prepare-data"}, {"model": "train-model"}
    assert producers("train-model") == data
    assert producers("evaluate-model") == data | model
    assert producers("export-run") == data | model | {"evaluation": "evaluate-model"}
    for task in tasks.values():
        assert not task["cachingOptions"].get("enableCache")
        assert "retryPolicy" not in task
    logs = tasks["train-model"]["inputs"]["parameters"]
    assert logs["tensorboard"] == {"componentInputParameter": "tensorboard"}
    assert logs["base_output_directory"] == {"componentInputParameter": "run_dir"}


@pytest.mark.parametrize(
    ("device", "machine", "gpu", "timeout"),
    [
        ("gpu", "n1-standard-4", "NVIDIA_TESLA_T4", "7200s"),
        ("cpu", "n1-standard-8", None, "43200s"),
    ],
)
def test_one_worker_with_a_time_limit(launch, device, machine, gpu, timeout) -> None:
    launch.main(["--device", device])
    job = _training_job(_compiled(launch))
    (worker,) = job["worker_pool_specs"]
    assert worker["replica_count"] == 1
    assert worker["machine_spec"]["machine_type"] == machine
    assert worker["machine_spec"].get("accelerator_type") == gpu
    assert worker["machine_spec"].get("accelerator_count") == (1 if gpu else None)
    assert job["timeout"] == timeout
    assert job["restart_job_on_worker_restart"] is False


def test_container_arguments_match_the_step_parser_and_train_script(launch, capsys) -> None:
    """Fill the placeholders as Vertex AI does, then parse the result with the real parsers."""
    steps = importlib.import_module("steps")
    launch.main(["--epochs", "7", "--seed", "2"])
    parameters = _parameters(capsys.readouterr().out)
    spec = _compiled(launch)

    def resolve(args: list[str]) -> list[str]:
        def value(match: re.Match) -> str:
            kind, name = match[1], match[2]
            return str(parameters[name]) if kind == "parameters" else f"/gcs/{name}"

        pattern = r"\{\{\$\.(?:in|out)puts\.(parameters|artifacts)\['(\w+)'\](?:\.path)?\}\}"
        resolved = [re.sub(pattern, value, arg) for arg in args]
        assert not any("{{" in arg for arg in resolved)
        return resolved

    executors = spec["deploymentSpec"]["executors"]
    containers = {
        "prepare": executors["exec-prepare-data"]["container"],
        "train": _training_job(spec)["worker_pool_specs"][0]["container_spec"],
        "evaluate": executors["exec-evaluate-model"]["container"],
    }
    parsed = {}
    for step, container in containers.items():
        assert container["command"] == ["python", "/app/cloud/vertex_ai/steps.py"]
        parsed[step] = vars(steps.build_parser().parse_args(resolve(container["args"])))
        assert parsed[step].pop("step") == step
        assert parsed[step].pop("dataset") == Path("/gcs/dataset")
    train = parsed["train"]
    assert train.pop("model") == parsed["evaluate"]["model"] == Path("/gcs/model")
    cfg = launch.load_config(
        steps.config_path(train.pop("architecture")), overrides=steps.train_overrides(**train)
    )
    assert (cfg.train.epochs, cfg.seed, cfg.optimizer.lr) == (7, 2, 0.0003)
    assert (cfg.train.device, cfg.train.amp) == ("cuda", True)


def test_every_run_gets_its_own_folder(launch, capsys) -> None:
    folders = set()
    for _ in range(3):
        launch.main([])
        parameters = _parameters(capsys.readouterr().out)
        assert parameters["run_dir"].endswith(f"/landlens/runs/{parameters['run_id']}")
        assert re.fullmatch(r"[a-z][-a-z0-9]{0,127}", parameters["run_id"])  # Vertex AI job ID
        folders.add(parameters["run_dir"])
    assert len(folders) == 3


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--submit"], "--submit also needs --project"),
        (["--image", CLOUD["--image"].replace("0123abc", "latest")], "--image"),
        (["--region", "europe-west4"], "same region"),
        (["--learning-rate", "-1"], "optimizer.lr"),
        (["--train-fraction", "1.5"], "data.train_fraction"),
        (["--max-hours", "0"], "--max-hours"),
        (["--patience", "-1"], "--patience"),
    ],
)
def test_bad_settings_stop_before_compiling(launch, capsys, args, message) -> None:
    assert launch.main(args) == 2
    assert message in capsys.readouterr().err
    assert not launch.BUILD_DIR.exists()


def test_submit_sends_one_uncached_run(launch, monkeypatch, capsys) -> None:
    from google.cloud import aiplatform

    real = aiplatform.PipelineJob
    calls = {}

    class FakeJob:
        def __init__(self, **kwargs):
            inspect.signature(real.__init__).bind(None, **kwargs)
            calls["init"] = kwargs

        def submit(self, **kwargs):
            inspect.signature(real.submit).bind(None, **kwargs)
            calls["submit"] = kwargs

        def _dashboard_uri(self):
            return "https://console.example"

    assert callable(real._dashboard_uri)
    monkeypatch.setattr(aiplatform, "PipelineJob", FakeJob)
    assert launch.main([*CLOUD_ARGS, "--submit"]) == 0
    job = calls["init"]
    run_id = job["job_id"]
    assert job["pipeline_root"] == f"gs://my-bucket/landlens/runs/{run_id}/pipeline"
    assert (job["project"], job["location"]) == ("my-project", "us-central1")
    assert job["enable_caching"] is False
    assert calls["submit"] == {"service_account": CLOUD["--service-account"]}
    assert "https://console.example" in capsys.readouterr().out


# ----------------------------------------------------------------------------- export


class Recorder:
    def __init__(self, path: Path | None = None):
        self.path, self.metrics, self.matrix = str(path), {}, None

    def log_metric(self, name: str, value: float) -> None:
        self.metrics[name] = value

    def log_confusion_matrix(self, names: list[str], matrix: list[list[int]]) -> None:
        self.matrix = (names, matrix)


def _export(tmp_path: Path, split: str = "val", checkpoint: str = "abc"):
    """Run the export function on a small finished run; return its folder and the metrics."""
    import pipeline

    scores = {"accuracy": 0.9, "macro_f1": 0.8, "macro_precision": 0.7, "macro_recall": 0.6}
    report = {
        "split": split,
        "num_samples": 2,
        "nll": 0.4,
        "checkpoint": {"sha256": checkpoint, "epoch": 3},
        "metrics": {
            **scores,
            "ece": 0.5,
            "class_names": ["a", "b"],
            "confusion_matrix": [[1, 0], [0, 1]],
        },
    }
    training = {"source_commit": "c", "seed": 0, "effective_config": {}, "checkpoint_sha256": "abc"}
    contents = {
        "dataset": {"dataset.json": {"tiles": 27000}},
        "model": {"training.json": training, "best.pt": "weights", "history.jsonl": "row"},
        "evaluation": {"metrics.json": report, "confusion_matrix.csv": "csv"},
    }
    inputs = {}
    for folder, files in contents.items():
        (tmp_path / folder).mkdir(exist_ok=True)
        for name, data in files.items():
            (tmp_path / folder / name).write_text(json.dumps(data), encoding="utf-8")
        inputs[folder] = Recorder(tmp_path / folder)
    metrics, matrix = Recorder(), Recorder()
    pipeline.export_run.python_func(
        run_id="run-1",
        run_dir=str(tmp_path / "run-1"),
        metrics=metrics,
        confusion_matrix=matrix,
        **inputs,
    )
    return tmp_path / "run-1", metrics.metrics, matrix.matrix


def test_export_writes_a_complete_run_once(launch, tmp_path: Path) -> None:
    run_dir, metrics, matrix = _export(tmp_path)
    names = {p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file()}
    assert names == {
        *("run.json", "training/best.pt", "training/history.jsonl", "training/training.json"),
        *("evaluation/metrics.json", "evaluation/confusion_matrix.csv"),
    }
    summary = json.loads((run_dir / "run.json").read_text("utf-8"))
    assert summary["checkpoint_sha256"] == "abc"
    assert summary["dataset"]["tiles"] == 27000
    assert summary["validation"]["nll"] == metrics["val_nll"] == 0.4
    assert set(metrics) == {
        *("val_accuracy", "val_macro_f1", "val_macro_precision", "val_macro_recall"),
        *("val_ece", "val_nll"),
    }
    assert matrix == (["a", "b"], [[1, 0], [0, 1]])
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _export(tmp_path)


@pytest.mark.parametrize("change", [{"split": "test"}, {"checkpoint": "other"}])
def test_export_refuses_wrong_reports(launch, tmp_path: Path, change: dict) -> None:
    with pytest.raises(ValueError, match="validation metrics|different checkpoint"):
        _export(tmp_path, **change)
    assert not (tmp_path / "run-1" / "run.json").exists()


def test_exported_function_is_self_contained(launch) -> None:
    """Vertex AI runs only the source of this function, so it may not use module globals."""
    import pipeline

    used = set(pipeline.export_run.python_func.__code__.co_names) & set(vars(pipeline))
    assert used <= {"Path"}  # imported again inside the function
    assert "from pathlib import Path" in inspect.getsource(pipeline.export_run.python_func)
    assert "torch" not in sys.modules
