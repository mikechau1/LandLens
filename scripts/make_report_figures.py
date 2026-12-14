"""Write the evaluation figures and tables in ``results/evaluation/`` from saved outputs.

Reads the experiment archives next to the repository and never modifies them. Nothing is trained,
no model is loaded, and no test tile is scored again. The script stops if the saved predictions do
not reproduce the frozen calibration results.
"""

import argparse
import hashlib
import io
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from PIL import Image

from landlens.aggregate import COLOR_CONTROL, COLOR_RESNET, COLOR_SMALLCNN, GRID_COLOR
from landlens.data.splits import default_image_dir, load_split_spec, scan_manifest
from landlens.interpret import short
from landlens.metrics import reliability_bins

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL = "ablation/resnet18_aug-on_frac-100_seed-0"
TEXT, MUTED = "#222222", "#6b6b6b"
MODELS = {  # name: (model, pretrained, color, marker)
    "ResNet-18, ImageNet": ("resnet18", True, COLOR_RESNET, "o"),
    "ResNet-18, from scratch": ("resnet18", False, COLOR_CONTROL, "^"),
    "SmallCNN, from scratch": ("smallcnn", False, COLOR_SMALLCNN, "s"),
}
FRACTIONS = (0.1, 0.5, 1.0)
FRACTION_LABELS = ("10%\n(1,890)", "50%\n(9,450)", "100%\n(18,900)")


def _axes(ax: Any, title: str, xlabel: str = "", ylabel: str = "", grid: str = "y") -> None:
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(axis=grid, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8.5, labelcolor=TEXT)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color("#bdbdbd")


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white", metadata={"Software": None})
    print(f"# {path}")


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------------------- experiments


def load_runs(archive: zipfile.ZipFile) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per run (validation scores) and one row per run and epoch (history)."""
    runs, curves = [], []
    for name in sorted(n for n in archive.namelist() if n.endswith("/config.yaml")):
        folder = name.removesuffix("/config.yaml")
        cfg = yaml.safe_load(archive.read(name))
        report = json.loads(archive.read(f"{folder}/eval/val/metrics.json"))
        if report["split"] != "val":
            raise ValueError(f"{folder}: expected a validation report")
        history = pd.read_json(io.BytesIO(archive.read(f"{folder}/history.jsonl")), lines=True)
        run = {
            "run": folder.removeprefix("runs/"),
            "model": cfg["model"]["name"],
            "pretrained": cfg["model"]["pretrained"],
            "augmentation": cfg["augmentation"]["enabled"],
            "train_fraction": cfg["data"]["train_fraction"],
            "learning_rate": cfg["optimizer"]["lr"],
            "batch_size": cfg["train"]["batch_size"],
            "seed": cfg["seed"],
        }
        metrics = report["metrics"]
        runs.append(
            run
            | {
                "epochs_run": len(history),
                "best_epoch": report["checkpoint"]["epoch"],
                "train_minutes": round(history.seconds.sum() / 60, 1),
                "val_macro_f1": metrics["macro_f1"],
                "val_accuracy": metrics["accuracy"],
                "val_ece": metrics["ece"],
                "val_worst_class": metrics["worst_class_recall"]["name"],
                "val_worst_recall": metrics["worst_class_recall"]["recall"],
            }
        )
        curves.append(history.assign(run=run["run"]))
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


def _pick(runs: pd.DataFrame, model: str, pretrained: bool, aug: bool) -> pd.DataFrame:
    """The three data fractions of one setup, without the two learning-rate checks."""
    grid = runs[~runs.run.str.startswith("lr_check/")]
    rows = grid[
        (grid.model == model) & (grid.pretrained == pretrained) & (grid.augmentation == aug)
    ].sort_values("train_fraction")
    if tuple(rows.train_fraction) != FRACTIONS:
        raise ValueError(f"expected one run per data fraction, got {list(rows.run)}")
    return rows


def plot_ablation(runs: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(11, 4.9), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1, 1.2])
    for label, (model, pretrained, color, marker) in MODELS.items():
        scores = _pick(runs, model, pretrained, True).val_macro_f1.to_numpy()
        left.plot(range(3), scores, color=color, marker=marker, ms=7, lw=2, label=label)
    best = _pick(runs, "resnet18", True, True).val_macro_f1.to_numpy()
    for x, y in enumerate(best):
        left.annotate(
            f"{y:.3f}", (x, y), (0, 8), textcoords="offset points", ha="center", fontsize=8.5
        )
    left.set(xticks=range(3), xlim=(-0.25, 2.25), ylim=(0.87, 1.0))
    left.set_xticklabels(FRACTION_LABELS)
    _axes(
        left,
        "Transfer learning and data size (augmentation on)",
        "Training data (tiles)",
        "Validation macro F1",
    )
    left.legend(frameon=False, fontsize=8.5, loc="lower right")

    ticks, labels = [], []
    for group, (label, (model, pretrained, color, _)) in enumerate(MODELS.items()):
        off = _pick(runs, model, pretrained, False).val_macro_f1.to_numpy()
        on = _pick(runs, model, pretrained, True).val_macro_f1.to_numpy()
        for i in range(3):
            y = -(group * 3.8 + i)
            right.plot([off[i], on[i]], [y, y], color=color, lw=2.5, alpha=0.45, zorder=1)
            right.scatter(off[i], y, s=48, facecolor="white", edgecolor=color, lw=1.8, zorder=2)
            right.scatter(on[i], y, s=48, color=color, zorder=2)
            gain = f"{100 * (on[i] - off[i]):+.1f}"
            right.text(1.008, y, gain, va="center", fontsize=8.5, color=TEXT)
            ticks.append(y)
            labels.append(f"{label}  {FRACTIONS[i]:.0%}" if i == 0 else f"{FRACTIONS[i]:.0%}")
    right.text(1.008, 0.95, "Gain (pp)", fontsize=8.5, color=MUTED, va="center")
    right.set(yticks=ticks, xlim=(0.72, 1.04), ylim=(min(ticks) - 0.8, 1.5))
    right.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.0])
    right.set_yticklabels(labels)
    _axes(right, "Effect of augmentation (flips, 90° turns)", "Validation macro F1", grid="x")
    right.scatter([], [], s=48, facecolor="white", edgecolor=MUTED, lw=1.8, label="off")
    right.scatter([], [], s=48, color=MUTED, label="on")
    right.legend(
        frameon=False, fontsize=8.5, loc="lower left", title="Augmentation", title_fontsize=8.5
    )
    fig.suptitle(
        "Ablation study: 18 runs, one run per point (seed 0), validation split",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    _save(fig, path)


def plot_learning_curves(runs: pd.DataFrame, curves: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(10.5, 7.6), layout="constrained")
    grid = fig.subplots(3, 3, sharex=True, sharey=True)
    for row, (label, (model, pretrained, color, _)) in enumerate(MODELS.items()):
        for aug, style in ((True, "-"), (False, "--")):
            for col, run in enumerate(_pick(runs, model, pretrained, aug).itertuples()):
                ax, data = grid[row, col], curves[curves.run == run.run]
                name = f"Augmentation {'on' if aug else 'off'}"
                ax.plot(data.epoch, data.val_macro_f1, color=color, ls=style, lw=1.8, label=name)
                best = data[data.epoch == run.best_epoch].iloc[0]
                ax.scatter(
                    best.epoch,
                    best.val_macro_f1,
                    s=34,
                    color=color if aug else "white",
                    edgecolor=color,
                    lw=1.5,
                    zorder=3,
                )
        grid[row, 2].legend(frameon=False, fontsize=8.5, loc="lower right")
        for col in range(3):
            _axes(
                grid[row, col],
                f"{label}, {FRACTIONS[col]:.0%} of data",
                "Epoch" if row == 2 else "",
                "Validation macro F1" if col == 0 else "",
            )
    grid[0, 0].set(ylim=(0.5, 1.005), xlim=(0, 31))
    fig.suptitle(
        "Learning curves of the 18 ablation runs (dot = saved checkpoint; values below 0.5 cut off)",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    _save(fig, path)


def plot_training(history: pd.DataFrame, best_epoch: int, title: str, path: Path) -> None:
    """Loss and macro F1 of one run, training against validation."""
    fig = Figure(figsize=(10, 3.9), layout="constrained")
    loss, score = fig.subplots(1, 2)
    for ax, key in ((loss, "loss"), (score, "macro_f1")):
        ax.plot(history.epoch, history[f"train_{key}"], color=MUTED, lw=1.8, ls="--")
        ax.plot(history.epoch, history[f"val_{key}"], color=COLOR_RESNET, lw=2)
        ax.axvline(best_epoch, color="#bdbdbd", lw=1, zorder=0)
    _axes(loss, "Cross-entropy loss", "Epoch")
    _axes(score, "Macro F1", "Epoch")
    loss.legend(["Training", "Validation"], frameon=False, fontsize=8.5)
    score.legend(["Training", "Validation"], frameon=False, fontsize=8.5, loc="lower center")
    score.annotate(
        f"saved: epoch {best_epoch}",
        (best_epoch, score.get_ylim()[0]),
        (-4, 60),
        textcoords="offset points",
        rotation=90,
        ha="right",
        fontsize=8,
        color=MUTED,
    )
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    _save(fig, path)


# ------------------------------------------------------------------------------- final model


def plot_per_class(table: pd.DataFrame, path: Path) -> None:
    table = table.sort_values("f1").reset_index(drop=True)
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.add_subplot()
    y = np.arange(len(table))
    ax.hlines(
        y,
        table[["precision", "recall"]].min(axis=1),
        table[["precision", "recall"]].max(axis=1),
        color="#d0d0d0",
        lw=2.5,
        zorder=1,
    )
    ax.scatter(table.precision, y, s=55, color=COLOR_SMALLCNN, marker="s", label="Precision")
    ax.scatter(table.recall, y, s=60, color=COLOR_RESNET, label="Recall")
    ax.scatter(table.f1, y, s=150, color=TEXT, marker="|", lw=2, label="F1", zorder=3)
    for i, value in enumerate(table.f1):
        ax.text(1.0025, i, f"{value:.3f}", va="center", fontsize=8.5, color=TEXT)
    ax.text(1.0025, len(table) - 0.35, "F1", fontsize=8.5, color=MUTED)
    ax.set_yticks(
        y, [f"{short(c)}  (n={n})" for c, n in zip(table["class"], table.support, strict=True)]
    )
    ax.set(xlim=(0.969, 1.006), ylim=(-0.6, len(table)))
    ax.set_xticks([0.97, 0.98, 0.99, 1.0])
    _axes(ax, "Precision, recall and F1 per class (test split, axis starts at 0.97)", grid="x")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, path)


def plot_reliability(
    labels: np.ndarray, logits: np.ndarray, scored: dict[str, Any], path: Path
) -> None:
    fig = Figure(figsize=(9.5, 5.4), layout="constrained")
    axes = fig.subplots(2, 2, height_ratios=[3, 1], sharex=True, sharey="row")
    settings = (("Before: T = 1", 1.0, "uncalibrated"), ("After: T = ", None, "calibrated"))
    for col, (title, temperature, key) in enumerate(settings):
        temperature = temperature or scored["temperature"]
        bins = reliability_bins(labels, _softmax(logits, temperature))
        if abs(bins.ece - scored[key]["ece_15_bins"]) > 1e-6:
            raise ValueError(f"{key} ECE {bins.ece} differs from the saved test result")
        counts = np.array(bins.counts)
        used = counts > 0
        conf, acc = np.array(bins.mean_confidence)[used], np.array(bins.accuracy)[used]
        enough = counts[used] >= 20
        top, bottom = axes[:, col]
        top.plot([0, 1], [0, 1], color="#9a9a9a", lw=1, ls="--")
        top.scatter(conf[enough], acc[enough], s=55, color=COLOR_RESNET, label="20 tiles or more")
        top.scatter(
            conf[~enough],
            acc[~enough],
            s=45,
            facecolor="white",
            edgecolor=COLOR_RESNET,
            lw=1.5,
            label="Fewer than 20 tiles",
        )
        shown = title if title.endswith("1") else f"{title}{temperature:.4f}"
        _axes(
            top,
            f"{shown}   (ECE {bins.ece:.4f})",
            "",
            "Share actually correct" if col == 0 else "",
        )
        centers = (np.array(bins.edges[:-1]) + np.array(bins.edges[1:])) / 2
        bottom.bar(centers[used], counts[used] - 0.5, width=0.058, bottom=0.5, color="#b9cfe9")
        bottom.set_yscale("log")
        bottom.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        bottom.minorticks_off()
        _axes(bottom, "", "Confidence", "Tiles (log)" if col == 0 else "")
    axes[0, 0].set(xlim=(0.25, 1.02), ylim=(0.0, 1.05))
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle(
        "Reliability on the test split: points on the dashed line are perfectly calibrated",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    _save(fig, path)


def plot_risk_coverage(
    curve: pd.DataFrame, frozen: dict[str, Any], scored: dict[str, Any], path: Path
) -> None:
    val, test = frozen["val_at_tau"], scored["unsure_flag"]
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.add_subplot()
    ax.plot(100 * curve.coverage, 100 * curve.unflagged_error_rate, color=COLOR_RESNET, lw=2)
    ax.axvspan(90, 100.5, color="#f2f6fb", zorder=0)
    ax.text(90.3, 0.97, "Target zone:\nflag at most 10%", fontsize=8.5, color=MUTED, va="top")
    points = (
        (val, "Validation", COLOR_RESNET, "o", 0.24),
        (test, "Test", COLOR_SMALLCNN, "s", 0.15),
    )
    for at, name, color, marker, height in points:
        coverage = 100 * (1 - at["flag_rate"])
        risk = 100 * at["unflagged_error_rate"]
        caught = at.get("errors_flagged", at.get("errors_caught"))
        ax.scatter(coverage, risk, s=75, color=color, marker=marker, zorder=3)
        ax.annotate(
            f"{name}: {at['flagged']} tiles flagged, {caught} of {at['errors_total']} errors caught",
            (coverage, risk),
            (89, height),
            ha="right",
            va="center",
            fontsize=8.5,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9, "relpos": (1, 0.5)},
        )
    ax.set(xlim=(60, 100.5), ylim=(0, 1.08))
    _axes(
        ax,
        f"Error rate among accepted tiles (curve: validation; points: τ = {frozen['tau']})",
        "Coverage: tiles not marked “Unsure” (%)",
        "Wrong among accepted tiles (%)",
    )
    _save(fig, path)


# ------------------------------------------------------------------------------ augmentation


def plot_augmentation(data_root: Path, path: Path) -> None:
    """The eight equally likely versions of three training tiles."""
    manifest = scan_manifest(default_image_dir(data_root))
    train = load_split_spec(REPO_ROOT / "splits" / "eurosat_70_15_15.json").indices("train")
    wanted = ("Highway", "Residential", "River")
    fig = Figure(figsize=(10.5, 4.5), layout="constrained")
    grid = fig.subplots(3, 8)
    turns = ("90° turn", "180° turn", "270° turn")
    names = ["Original", *turns, "Flip", *(f"Flip, {t}" for t in turns)]
    for row, wanted_class in zip(grid, wanted, strict=True):
        relpath = next(
            p for p in (manifest.paths[i] for i in train) if p.startswith(f"{wanted_class}/")
        )
        with Image.open(default_image_dir(data_root) / relpath) as image:
            tile = np.asarray(image.convert("RGB"))
        for i, ax in enumerate(row):
            version = np.rot90(tile[:, ::-1] if i >= 4 else tile, i % 4)
            ax.imshow(version, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if ax in grid[0]:
                ax.set_title(names[i], fontsize=8.5, color=TEXT)
        row[0].set_ylabel(wanted_class, fontsize=9, color=TEXT)
    fig.suptitle(
        "Training augmentation: each time a tile is used, one of these eight versions is picked at random",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    _save(fig, path)


# ------------------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=REPO_ROOT.parent)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "evaluation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.archives / "landlens_group4_cumulative_outputs.zip") as archive:
        runs, curves = load_runs(archive)
    if len(runs) != 20:
        raise ValueError(f"expected 20 runs, found {len(runs)}")
    runs.sort_values("val_macro_f1", ascending=False).to_csv(
        out / "experiments.csv", index=False, float_format="%.6g", lineterminator="\n"
    )
    curves.to_csv(
        out / "learning_curves.csv", index=False, float_format="%.6g", lineterminator="\n"
    )
    plot_ablation(runs, out / "ablation.png")
    plot_learning_curves(runs, curves, out / "learning_curves.png")
    final = runs[runs.run == FINAL].iloc[0]
    plot_training(
        curves[curves.run == FINAL],
        int(final.best_epoch),
        "Final model: ResNet-18, ImageNet, augmentation on, 100% of the data",
        out / "final_model_training.png",
    )

    with zipfile.ZipFile(args.archives / "landlens_final_test_outputs.zip") as archive:
        test = f"runs/{FINAL}/eval/test"
        raw = archive.read(f"{test}/predictions.npz")
        scored = json.loads(archive.read("calibration/calibrated_test_results.json"))
        frozen = json.loads(archive.read("calibration/calibration_frozen.json"))
        if hashlib.sha256(raw).hexdigest() != scored["test_predictions_sha256"]:
            raise ValueError("test predictions differ from the ones that were scored")
        for source, target in (
            (f"{test}/metrics.json", "test_metrics.json"),
            (f"{test}/confusion_matrix.png", "test_confusion_matrix.png"),
            (f"{test}/confusion_matrix.csv", "test_confusion_matrix.csv"),
            ("calibration/calibrated_test_results.json", "test_calibrated_results.json"),
        ):
            (out / target).write_bytes(archive.read(source))  # exact copies
        metrics = json.loads(archive.read(f"{test}/metrics.json"))["metrics"]
        curve = pd.read_csv(io.BytesIO(archive.read("calibration/risk_coverage_val.csv")))

    per_class = pd.DataFrame(metrics["per_class"]).rename(columns={"name": "class"})
    per_class.drop(columns="index").to_csv(
        out / "test_per_class.csv", index=False, float_format="%.4f", lineterminator="\n"
    )
    plot_per_class(per_class, out / "test_per_class.png")
    with np.load(io.BytesIO(raw)) as npz:
        plot_reliability(npz["labels"], npz["logits"], scored, out / "test_reliability.png")
    plot_risk_coverage(curve, frozen, scored, out / "risk_coverage.png")

    cloud = REPO_ROOT / "results" / "cloud" / "resnet18-full"
    if cloud.is_dir():
        history = pd.read_json(cloud / "training" / "history.jsonl", lines=True)
        best = json.loads((cloud / "run.json").read_text(encoding="utf-8"))["best_epoch"]
        plot_training(
            history,
            best,
            "Vertex AI run: ResNet-18 on a T4, batch size 128 (validation only, not the final model)",
            cloud.parent / "resnet18_training.png",
        )
    plot_augmentation(
        args.data_root, REPO_ROOT / "docs/crisp-dm/figures/03-augmentation-examples.png"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
