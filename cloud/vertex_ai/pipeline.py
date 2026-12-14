"""Vertex AI pipeline definition: prepare -> train (Custom Job) -> evaluate -> export.

Compiling needs only the packages in ``requirements.txt`` and never contacts Google Cloud.
"""

from dataclasses import dataclass
from pathlib import Path

from google_cloud_pipeline_components.v1.custom_job import create_custom_training_job_from_component
from kfp import compiler, dsl

STEPS = ["python", "/app/cloud/vertex_ai/steps.py"]


@dataclass(frozen=True)
class Hardware:
    """One training machine. It exists only while the training job runs."""

    machine_type: str
    accelerator_type: str
    max_hours: float  # hard limit: Vertex AI stops the job (and its cost) after this time


HARDWARE = {
    "gpu": Hardware("n1-standard-4", "NVIDIA_TESLA_T4", 2),
    "cpu": Hardware("n1-standard-8", "", 12),
}


@dsl.component(base_image="python:3.12-slim")
def export_run(
    run_id: str,
    run_dir: str,
    dataset: dsl.Input[dsl.Dataset],
    model: dsl.Input[dsl.Model],
    evaluation: dsl.Input[dsl.Artifact],
    metrics: dsl.Output[dsl.Metrics],
    confusion_matrix: dsl.Output[dsl.ClassificationMetrics],
) -> None:
    """Copy all results into the run's own folder and show the metrics in the console."""
    import json
    import shutil
    from pathlib import Path

    target = Path(run_dir.replace("gs://", "/gcs/", 1))
    if (target / "run.json").exists():
        raise FileExistsError(f"refusing to overwrite the finished run in {run_dir}")

    def read(folder: str, name: str) -> dict:
        return json.loads((Path(folder) / name).read_text(encoding="utf-8"))

    training = read(model.path, "training.json")
    report = read(evaluation.path, "metrics.json")
    if report["split"] != "val":
        raise ValueError(f"expected validation metrics, got split {report['split']!r}")
    if report["checkpoint"]["sha256"] != training["checkpoint_sha256"]:
        raise ValueError("the metrics belong to a different checkpoint")

    for source, folder in ((model.path, "training"), (evaluation.path, "evaluation")):
        (target / folder).mkdir(parents=True, exist_ok=True)
        for path in sorted(Path(source).iterdir()):
            if path.is_file():
                shutil.copyfile(path, target / folder / path.name)

    scores = {
        name: report["metrics"][name]
        for name in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "ece")
    }
    scores["nll"] = report["nll"]
    for name, value in scores.items():
        metrics.log_metric(f"val_{name}", value)
    confusion_matrix.log_confusion_matrix(
        report["metrics"]["class_names"], report["metrics"]["confusion_matrix"]
    )
    summary = {
        "run_id": run_id,
        **training,
        "checkpoint": "training/best.pt",
        "best_epoch": report["checkpoint"]["epoch"],
        "dataset": read(dataset.path, "dataset.json"),
        "validation": {"num_samples": report["num_samples"], **scores},
    }
    # Written last: its presence marks a complete run.
    (target / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def build_pipeline(image: str, device: str, hardware: Hardware):
    """Return the pipeline function for one container image and one kind of machine."""

    @dsl.container_component
    def prepare_data(dataset: dsl.Output[dsl.Dataset]):
        return dsl.ContainerSpec(
            image=image, command=STEPS, args=["prepare", "--dataset", dataset.path]
        )

    @dsl.container_component
    def train_model(
        architecture: str,
        learning_rate: float,
        batch_size: int,
        epochs: int,
        patience: int,
        train_fraction: float,
        seed: int,
        dataset: dsl.Input[dsl.Dataset],
        model: dsl.Output[dsl.Model],
    ):
        return dsl.ContainerSpec(
            image=image,
            command=STEPS,
            args=[
                *("train", "--device", device),
                *("--dataset", dataset.path, "--model", model.path),
                *("--architecture", architecture, "--learning-rate", learning_rate),
                *("--batch-size", batch_size, "--epochs", epochs, "--patience", patience),
                *("--train-fraction", train_fraction, "--seed", seed),
            ],
        )

    @dsl.container_component
    def evaluate_model(
        dataset: dsl.Input[dsl.Dataset],
        model: dsl.Input[dsl.Model],
        evaluation: dsl.Output[dsl.Artifact],
    ):
        return dsl.ContainerSpec(
            image=image,
            command=STEPS,
            args=[
                *("evaluate", "--dataset", dataset.path, "--model", model.path),
                *("--evaluation", evaluation.path),
            ],
        )

    train_job = create_custom_training_job_from_component(
        train_model,
        display_name="landlens-train",
        replica_count=1,
        machine_type=hardware.machine_type,
        accelerator_type=hardware.accelerator_type,
        accelerator_count=1,
        boot_disk_type="pd-ssd",
        boot_disk_size_gb=100,
        timeout=f"{round(hardware.max_hours * 3600)}s",
        restart_job_on_worker_restart=False,
    )

    @dsl.pipeline(
        name="landlens-training",
        description="Train LandLens once and evaluate it on the validation split.",
    )
    def landlens_training(
        run_id: str,
        run_dir: str,
        service_account: str,
        tensorboard: str,
        architecture: str,
        learning_rate: float,
        batch_size: int,
        epochs: int,
        patience: int,
        train_fraction: float,
        seed: int,
    ):
        prepared = prepare_data()
        trained = train_job(
            architecture=architecture,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            train_fraction=train_fraction,
            seed=seed,
            dataset=prepared.outputs["dataset"],
            service_account=service_account,
            tensorboard=tensorboard,
            base_output_directory=run_dir,
        )
        evaluated = evaluate_model(
            dataset=prepared.outputs["dataset"], model=trained.outputs["model"]
        )
        exported = export_run(
            run_id=run_id,
            run_dir=run_dir,
            dataset=prepared.outputs["dataset"],
            model=trained.outputs["model"],
            evaluation=evaluated.outputs["evaluation"],
        )
        for task in (prepared, evaluated):
            task.set_cpu_limit("4").set_memory_limit("16G")
        for task in (prepared, trained, evaluated, exported):
            task.set_caching_options(False)

    return landlens_training


def compile_pipeline(path: Path, *, image: str, device: str, hardware: Hardware) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(build_pipeline(image, device, hardware), str(path))
