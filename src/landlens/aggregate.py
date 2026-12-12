"""Aggregate ablation ``metrics.json`` files into tables and report figures (M4-03).

Inputs are the evaluation reports written by :mod:`landlens.evaluation` under
``runs/<experiment>/<run_name>/eval/<split>/metrics.json`` for the ``ablation`` grid and the
``ablation_control`` runs. Outputs (by default in ``results/<split>/``):

* ``ablation.csv``: one row per run (identity, checkpoint, macro F1, accuracy, ECE, NLL, ...).
* ``summary.csv``: mean, std (ddof=1), min, max and n over seeds for macro F1, accuracy and ECE
  per (group, model, pretrained, augmentation, train fraction); ``complete`` marks n = 3.
* ``gains.csv``: seed-paired macro F1 differences per train fraction for the Phase 1 contrasts:
  transfer learning (H1a, ResNet-18 - SmallCNN), augmentation (H2, on - off), and isolated
  pretraining (H1b, ImageNet ResNet-18 - scratch ResNet-18, aug-on).
* ``figures/f1_vs_fraction.png`` and ``figures/gains.png``.

Every run must have been evaluated on the identical, identically ordered tiles
(``sample_ids_sha256``); otherwise contrasts would not be paired and aggregation fails.
Bootstrap confidence intervals and hypothesis decisions are M4-04's job.
"""

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from landlens.evaluation import EVAL_SCHEMA_VERSION, METRICS_FILE
from landlens.sweep import CONTROL_EXPERIMENT, GRID_EXPERIMENT

Split = Literal["val", "test"]
METRIC_COLUMNS = ("macro_f1", "accuracy", "ece")
CELL_KEYS = ["group", "model", "pretrained", "augmentation", "train_fraction"]
SEEDS_PER_CELL = 3
DECISION_THRESHOLD = 0.010  # Phase 1: a contrast needs a mean paired gain >= 1 pp

# Validated categorical slots (light surface): blue, orange, aqua.
COLOR_RESNET = "#257de0"
COLOR_SMALLCNN = "#f47230"
COLOR_CONTROL = "#00b894"
COLOR_NEUTRAL = "#4a4a4a"
TEXT_SECONDARY = "#6b6b6b"
GRID_COLOR = "#e6e6e6"


class AggregationError(RuntimeError):
    """Raised when the evaluation reports cannot be aggregated consistently."""


def collect_metrics(
    runs_dir: str | Path,
    split: Split = "val",
    experiments: tuple[str, ...] = (GRID_EXPERIMENT, CONTROL_EXPERIMENT),
) -> pd.DataFrame:
    """Load every ``metrics.json`` for ``split`` into one row per run (sorted)."""
    runs_dir = Path(runs_dir)
    rows: list[dict[str, Any]] = []
    for experiment in experiments:
        for path in sorted((runs_dir / experiment).glob(f"*/eval/{split}/{METRICS_FILE}")):
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("schema_version") != EVAL_SCHEMA_VERSION or report.get("split") != split:
                raise AggregationError(
                    f"{path} is not a {split} report with schema {EVAL_SCHEMA_VERSION}"
                )
            run, metrics, ckpt = report["run"], report["metrics"], report["checkpoint"]
            rows.append(
                {
                    "experiment": run["experiment"],
                    "group": "control" if run["experiment"] == CONTROL_EXPERIMENT else "grid",
                    "run_name": run["run_name"],
                    "model": run["model"],
                    "pretrained": bool(run["pretrained"]),
                    "augmentation": bool(run["augmentation"]),
                    "train_fraction": float(run["train_fraction"]),
                    "seed": int(run["seed"]),
                    "tag": run["tag"],
                    "image_size": int(run["image_size"]),
                    "split": split,
                    "num_samples": int(report["num_samples"]),
                    "sample_ids_sha256": report["sample_ids_sha256"],
                    "checkpoint_epoch": int(ckpt["epoch"]),
                    "checkpoint_sha256": ckpt["sha256"],
                    "macro_f1": float(metrics["macro_f1"]),
                    "accuracy": float(metrics["accuracy"]),
                    "ece": float(metrics["ece"]),
                    "nll": float(report["nll"]),
                    "worst_class": metrics["worst_class_recall"]["name"],
                    "worst_class_recall": float(metrics["worst_class_recall"]["recall"]),
                }
            )
    if not rows:
        raise AggregationError(f"no {split} metrics.json found under {runs_dir} for {experiments}")
    df = pd.DataFrame(rows)
    fingerprints = df["sample_ids_sha256"].unique()
    if len(fingerprints) != 1:
        counts = df.groupby("sample_ids_sha256")["run_name"].apply(list).to_dict()
        raise AggregationError(
            f"runs were evaluated on different {split} tiles, so contrasts cannot be paired: {counts}"
        )
    return df.sort_values(
        ["group", "model", "augmentation", "train_fraction", "seed"],
        ascending=[False, True, False, True, True],
    ).reset_index(drop=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std/min/max/n over seeds per cell for macro F1, accuracy and ECE."""
    grouped = df.groupby(CELL_KEYS, sort=False)
    out = grouped.size().rename("n").to_frame()
    for metric in METRIC_COLUMNS:
        stats = grouped[metric].agg(["mean", "std", "min", "max"])
        stats.columns = [f"{metric}_{c}" for c in stats.columns]
        out = out.join(stats)
    out["seeds"] = grouped["seed"].apply(lambda s: " ".join(str(v) for v in sorted(s)))
    out["complete"] = out["n"] == SEEDS_PER_CELL
    return out.reset_index()


def _paired(df: pd.DataFrame, a: pd.Series, b: pd.Series, keys: list[str]) -> pd.DataFrame:
    left = df[a].set_index(keys)["macro_f1"]
    right = df[b].set_index(keys)["macro_f1"]
    joined = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="inner")
    return (joined["a"] - joined["b"]).rename("gain").reset_index()


def paired_gains(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-paired macro F1 differences per train fraction for H1a, H2 and H1b."""
    grid = df["group"] == "grid"
    parts: list[pd.DataFrame] = []

    transfer = _paired(
        df,
        grid & (df["model"] == "resnet18"),
        grid & (df["model"] == "smallcnn"),
        ["augmentation", "train_fraction", "seed"],
    )
    transfer["contrast"] = "transfer (H1a)"
    transfer["condition"] = np.where(transfer["augmentation"], "aug-on", "aug-off")
    parts.append(transfer)

    augmentation = _paired(
        df,
        grid & df["augmentation"],
        grid & ~df["augmentation"],
        ["model", "train_fraction", "seed"],
    )
    augmentation["contrast"] = "augmentation (H2)"
    augmentation["condition"] = augmentation["model"]
    parts.append(augmentation)

    pretraining = _paired(
        df,
        grid & (df["model"] == "resnet18") & df["augmentation"],
        (df["group"] == "control") & df["augmentation"],
        ["train_fraction", "seed"],
    )
    pretraining["contrast"] = "pretraining (H1b)"
    pretraining["condition"] = "resnet18 aug-on"
    parts.append(pretraining)

    pairs = pd.concat(parts, ignore_index=True)
    columns = ["contrast", "condition", "train_fraction", "n_pairs", "mean", "std", "min", "max"]
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    summary = (
        pairs.groupby(["contrast", "condition", "train_fraction"], sort=False)["gain"]
        .agg(n_pairs="size", mean="mean", std="std", min="min", max="max")
        .reset_index()
    )
    return summary[columns]


# ----------------------------------------------------------------------------- figures


def _style_axes(ax: Any) -> None:
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)


_SERIES = [
    # (group, model, pretrained, augmentation, label, color, linestyle, marker, filled)
    ("grid", "resnet18", True, True, "ResNet-18 (ImageNet), aug on", COLOR_RESNET, "-", "o", True),
    (
        "grid",
        "resnet18",
        True,
        False,
        "ResNet-18 (ImageNet), aug off",
        COLOR_RESNET,
        "--",
        "o",
        False,
    ),
    ("grid", "smallcnn", False, True, "SmallCNN (scratch), aug on", COLOR_SMALLCNN, "-", "s", True),
    (
        "grid",
        "smallcnn",
        False,
        False,
        "SmallCNN (scratch), aug off",
        COLOR_SMALLCNN,
        "--",
        "s",
        False,
    ),
    (
        "control",
        "resnet18",
        False,
        True,
        "ResNet-18 (scratch control), aug on",
        COLOR_CONTROL,
        ":",
        "^",
        True,
    ),
]


def plot_f1_vs_fraction(summary: pd.DataFrame, path: str | Path, split: Split = "val") -> Path:
    """Macro F1 (mean ± std over seeds) vs train fraction, one line per model x augmentation."""
    from matplotlib.figure import Figure

    fractions = sorted(summary["train_fraction"].unique())
    xpos = {f: i for i, f in enumerate(fractions)}
    fig = Figure(figsize=(8.5, 5.2), dpi=150)
    ax = fig.add_subplot()
    for group, model, pretrained, aug, label, color, ls, marker, filled in _SERIES:
        cell = summary[
            (summary["group"] == group)
            & (summary["model"] == model)
            & (summary["pretrained"] == pretrained)
            & (summary["augmentation"] == aug)
        ].sort_values("train_fraction")
        if cell.empty:
            continue
        x = [xpos[f] for f in cell["train_fraction"]]
        y = cell["macro_f1_mean"].to_numpy()
        err = cell["macro_f1_std"].fillna(0.0).to_numpy()
        ax.errorbar(
            x,
            y,
            yerr=err,
            color=color,
            linestyle=ls,
            linewidth=2,
            marker=marker,
            markersize=8,
            markerfacecolor=color if filled else "white",
            markeredgewidth=2,
            capsize=3,
            elinewidth=1,
            label=label,
        )
        ax.annotate(
            f"{y[-1]:.3f}",
            (x[-1], y[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    ax.set_xticks(range(len(fractions)), [f"{f:.0%}" for f in fractions])
    ax.set_xlim(-0.3, len(fractions) - 0.55)
    ax.set_xlabel("Training data used", color=TEXT_SECONDARY)
    ax.set_ylabel(f"Macro F1 ({split}, mean ± std over seeds)", color=TEXT_SECONDARY)
    ax.set_title("Macro F1 vs. training-data fraction", loc="left", fontsize=12)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


MINUS = chr(0x2212)  # typographic minus for chart labels

_GAIN_PANELS = [
    (
        "transfer (H1a)",
        f"Transfer learning\n(ResNet-18 {MINUS} SmallCNN)",
        [("aug-on", "aug on", COLOR_NEUTRAL, True), ("aug-off", "aug off", COLOR_NEUTRAL, False)],
    ),
    (
        "augmentation (H2)",
        f"Augmentation\n(on {MINUS} off)",
        [
            ("resnet18", "ResNet-18", COLOR_RESNET, True),
            ("smallcnn", "SmallCNN", COLOR_SMALLCNN, True),
        ],
    ),
    (
        "pretraining (H1b)",
        "ImageNet pretraining\n(ResNet-18, aug on)",
        [("resnet18 aug-on", f"pretrained {MINUS} scratch", COLOR_RESNET, True)],
    ),
]


def plot_gains(gains: pd.DataFrame, path: str | Path, split: Split = "val") -> Path:
    """Seed-paired gains (percentage points, mean ± std) per fraction, one panel per contrast."""
    from matplotlib.figure import Figure

    fractions = sorted(gains["train_fraction"].unique()) if not gains.empty else [0.1, 0.5, 1.0]
    xpos = {f: i for i, f in enumerate(fractions)}
    fig = Figure(figsize=(11, 4.4), dpi=150)
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (contrast, title, series) in zip(axes, _GAIN_PANELS, strict=True):
        ax.axhline(0.0, color="#9e9e9e", linewidth=1)
        ax.axhline(100 * DECISION_THRESHOLD, color="#9e9e9e", linewidth=1, linestyle=(0, (4, 3)))
        offsets = np.linspace(-0.12, 0.12, len(series)) if len(series) > 1 else [0.0]
        for (condition, label, color, filled), dx in zip(series, offsets, strict=True):
            rows = gains[(gains["contrast"] == contrast) & (gains["condition"] == condition)]
            rows = rows.sort_values("train_fraction")
            if rows.empty:
                continue
            x = [xpos[f] + dx for f in rows["train_fraction"]]
            ax.errorbar(
                x,
                100 * rows["mean"],
                yerr=100 * rows["std"].fillna(0.0),
                color=color,
                linestyle="none",
                marker="o",
                markersize=8,
                markeredgewidth=2,
                markerfacecolor=color if filled else "white",
                capsize=3,
                elinewidth=1.5,
                label=label,
            )
        ax.set_xticks(range(len(fractions)), [f"{f:.0%}" for f in fractions])
        ax.set_xlim(-0.5, len(fractions) - 0.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Training data used", color=TEXT_SECONDARY)
        _style_axes(ax)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel(f"Macro F1 gain, percentage points ({split})", color=TEXT_SECONDARY)
    axes[0].annotate(
        "1 pp decision threshold",
        (-0.5, 100 * DECISION_THRESHOLD),
        xytext=(4, 3),
        textcoords="offset points",
        ha="left",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    fig.suptitle("Seed-paired macro F1 gains (mean ± std over 3 seeds)", x=0.01, ha="left")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def aggregate(runs_dir: str | Path, out_dir: str | Path, split: Split = "val") -> dict[str, Any]:
    """Write ``ablation.csv``, ``summary.csv``, ``gains.csv`` and the two figures to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = collect_metrics(runs_dir, split)
    summary = summarize(df)
    gains = paired_gains(df)
    df.to_csv(out / "ablation.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    gains.to_csv(out / "gains.csv", index=False)
    figures = [
        plot_f1_vs_fraction(summary, out / "figures" / "f1_vs_fraction.png", split),
        plot_gains(gains, out / "figures" / "gains.png", split),
    ]
    incomplete = summary.loc[~summary["complete"], [*CELL_KEYS, "n"]]
    return {
        "runs": len(df),
        "cells": len(summary),
        "incomplete": incomplete.to_dict("records"),
        "figures": figures,
        "out_dir": out,
    }
