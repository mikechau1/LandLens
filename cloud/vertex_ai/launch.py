"""Check the settings, compile the pipeline and show the plan. Submits only with ``--submit``.

Without ``--submit`` nothing contacts Google Cloud, so no credentials are needed and nothing is
billed. The defaults repeat the selected ResNet-18 experiment.
"""

import argparse
import json
import re
import secrets
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import pipeline  # noqa: E402
import steps  # noqa: E402

from landlens.config import ConfigError, load_config  # noqa: E402

BUILD_DIR = HERE / "build"  # ignored by Git
PATIENCE = 5  # early stopping of the selected experiment; configs/*.yaml leave it off

FORMATS = {
    "project": r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
    "region": r"[a-z]+-[a-z]+[0-9]+",
    "bucket": r"[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]",
    "image": r"[a-z0-9-]+-docker\.pkg\.dev/\S+(:(?!latest$)[\w.-]+|@sha256:[0-9a-f]{64})",
    "service_account": r"[a-z0-9-]+@[a-z0-9.-]+\.iam\.gserviceaccount\.com",
    "tensorboard": r"projects/[^/]+/locations/[^/]+/tensorboards/[0-9]+",
}
PLACEHOLDERS = {
    "project": "example-project",
    "bucket": "example-bucket",
    "image": "us-central1-docker.pkg.dev/example-project/landlens/trainer:example",
    "service_account": "landlens-pipeline@example-project.iam.gserviceaccount.com",
    "tensorboard": "projects/0/locations/us-central1/tensorboards/0",
}


class LaunchError(ValueError):
    """Raised for settings that must be fixed before launching."""


def new_run_id() -> str:
    """A unique, sortable name, also used as the Vertex AI job ID, which cannot be reused."""
    return f"landlens-{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    cloud = parser.add_argument_group("Google Cloud (required with --submit)")
    cloud.add_argument("--project")
    cloud.add_argument("--region", default="us-central1")
    cloud.add_argument("--bucket", help="Bucket name without gs://")
    cloud.add_argument("--image", help="Image with a commit tag or digest; 'latest' is refused.")
    cloud.add_argument("--service-account")
    cloud.add_argument("--tensorboard", help="projects/.../locations/.../tensorboards/ID")

    run = parser.add_argument_group("Training (unset values come from configs/<model>.yaml)")
    run.add_argument("--model", choices=("resnet18", "smallcnn"), default="resnet18")
    run.add_argument("--learning-rate", type=float)
    run.add_argument("--batch-size", type=int)
    run.add_argument("--epochs", type=int)
    run.add_argument("--patience", type=int, default=PATIENCE, help="0 turns early stopping off.")
    run.add_argument("--train-fraction", type=float)
    run.add_argument("--seed", type=int)

    machine = parser.add_argument_group("Machine")
    machine.add_argument("--device", choices=tuple(pipeline.HARDWARE), default="gpu")
    machine.add_argument("--machine-type")
    machine.add_argument("--max-hours", type=float, help="Hard time limit for the training job.")
    parser.add_argument("--submit", action="store_true", help="Start the pipeline. This is billed.")
    return parser


def cloud_settings(args: argparse.Namespace) -> dict[str, str]:
    settings = {name: getattr(args, name) for name in FORMATS}
    missing = [f"--{name.replace('_', '-')}" for name, value in settings.items() if not value]
    if missing and args.submit:
        raise LaunchError(f"--submit also needs {', '.join(missing)}")
    settings = {name: value or PLACEHOLDERS[name] for name, value in settings.items()}
    for name, value in settings.items():
        if not re.fullmatch(FORMATS[name], value):
            raise LaunchError(f"--{name.replace('_', '-')} has an unexpected form: {value!r}")
    if f"/locations/{settings['region']}/" not in settings["tensorboard"]:
        raise LaunchError("--tensorboard must be in the same region as --region")
    return settings


def training_parameters(args: argparse.Namespace) -> dict[str, str | int | float]:
    """Fill unset values from the project's YAML file and validate the resulting config."""
    path = steps.config_path(args.model)
    base = load_config(path)

    def pick(value: float | None, default: float) -> float:
        return default if value is None else value

    if args.patience < 0:
        raise LaunchError("--patience must be 0 (off) or more")
    values = {
        "learning_rate": pick(args.learning_rate, base.optimizer.lr),
        "batch_size": pick(args.batch_size, base.train.batch_size),
        "epochs": pick(args.epochs, base.train.epochs),
        "patience": args.patience,
        "train_fraction": pick(args.train_fraction, base.data.train_fraction),
        "seed": pick(args.seed, base.seed),
    }
    load_config(path, overrides=steps.train_overrides(device=args.device, **values))
    return {"architecture": args.model, **values}


def submit(template: Path, settings: dict[str, str], parameters: dict) -> str:
    """Start one pipeline run and return its console link."""
    from google.cloud import aiplatform

    job = aiplatform.PipelineJob(
        display_name=parameters["run_id"],
        job_id=parameters["run_id"],
        template_path=str(template),
        pipeline_root=f"{parameters['run_dir']}/pipeline",
        parameter_values=parameters,
        enable_caching=False,
        failure_policy="fast",
        project=settings["project"],
        location=settings["region"],
    )
    job.submit(service_account=settings["service_account"])
    return job._dashboard_uri()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = cloud_settings(args)
        training = training_parameters(args)
        hardware = pipeline.HARDWARE[args.device]
        hardware = replace(
            hardware,
            machine_type=args.machine_type or hardware.machine_type,
            max_hours=hardware.max_hours if args.max_hours is None else args.max_hours,
        )
        if not 0 < hardware.max_hours <= 24:
            raise LaunchError("--max-hours must be more than 0 and at most 24")
    except (ConfigError, LaunchError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    run_id = new_run_id()
    parameters = {
        "run_id": run_id,
        "run_dir": f"gs://{settings['bucket']}/landlens/runs/{run_id}",
        "service_account": settings["service_account"],
        "tensorboard": settings["tensorboard"],
        **training,
    }
    template = BUILD_DIR / f"{run_id}.json"
    pipeline.compile_pipeline(
        template, image=settings["image"], device=args.device, hardware=hardware
    )
    accelerator = hardware.accelerator_type or "no GPU"
    print(f"# compiled:  {template}")
    print(
        f"# machine:   1 x {hardware.machine_type}, {accelerator}, stops after {hardware.max_hours:g} h"
    )
    print("# parameters:", json.dumps(parameters, indent=2))
    if not args.submit:
        print("# dry run: nothing was sent to Google Cloud. Add --submit to start a billed run.")
        return 0
    print(f"# submitted: {submit(template, settings, parameters)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
