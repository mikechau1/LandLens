"""Grad-CAM and failure analysis of one evaluated checkpoint.

Everything about *errors* is computed from the saved evaluation files (``predictions.npz`` /
``predictions.csv``) and the frozen temperature and threshold. The model is only run on the few
tiles that get a heatmap, and its logits there must match the saved ones.

Grad-CAM (Selvaraju et al., 2017) weights a layer's channels by the mean gradient of one class
logit and keeps the positive part of the weighted sum. For ResNet-18 the last convolutional
stage is ``layer4`` (output taken after the residual addition and ReLU): 4x4 cells for a 128 px
input, i.e. 16x16 native pixels per cell. ``layer3`` gives 8x8 cells of less class-specific
features. A heatmap shows where a score is sensitive at that coarse scale; it is not proof of
why the model decided something.
"""

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image
from torch import nn

from landlens.data.eurosat import CONFUSABLE_PAIRS

TILE_PX = 512  # saved tile size: 8x the native 64 px
CAM_CMAP = "inferno"
OVERLAY_ALPHA = 0.4
DPI = 300

# Same validated colours as landlens.aggregate.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
TEXT, TEXT_SECONDARY, GRID_COLOR = "#222222", "#6b6b6b", "#e6e6e6"

SHORT_NAMES = {
    "AnnualCrop": "Annual crop",
    "HerbaceousVegetation": "Herbaceous veg.",
    "PermanentCrop": "Permanent crop",
    "SeaLake": "Sea/lake",
}


class InterpretError(RuntimeError):
    """Raised when the saved artifacts are inconsistent or a figure cannot be produced."""


def short(name: str) -> str:
    return SHORT_NAMES.get(name, name)


# ---------------------------------------------------------------------------- Grad-CAM


def grad_cam(
    model: nn.Module, x: torch.Tensor, targets: Sequence[int], layers: Sequence[str] = ("layer4",)
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return ``(logits, {layer: maps})``; maps are non-negative, unnormalized, ``(N, h, w)``.

    Weights, buffers and ``.grad`` fields of ``model`` are left untouched.
    """
    if model.training:
        raise InterpretError("grad_cam needs model.eval(): train mode would change BatchNorm stats")
    acts: dict[str, torch.Tensor] = {}
    hooks = [
        model.get_submodule(name).register_forward_hook(
            lambda _m, _i, out, name=name: acts.__setitem__(name, out)
        )
        for name in layers
    ]
    try:
        with torch.enable_grad():
            logits = model(x)
            # Tiles are independent in eval mode, so one backward pass serves the whole batch.
            score = logits[torch.arange(len(x)), torch.as_tensor(targets)].sum()
            grads = torch.autograd.grad(score, [acts[name] for name in layers])
    finally:
        for hook in hooks:
            hook.remove()
    maps = {
        name: (grad.mean(dim=(2, 3), keepdim=True) * acts[name]).sum(dim=1).relu().detach()
        for name, grad in zip(layers, grads, strict=True)
    }
    return logits.detach(), maps


def scale_cam(cam: torch.Tensor, size: int = TILE_PX) -> np.ndarray:
    """Bilinearly upsample one ``(h, w)`` map and divide by its own maximum (all-zero stays 0)."""
    up = nn.functional.interpolate(
        cam[None, None].float(), size=(size, size), mode="bilinear", align_corners=False
    )[0, 0]
    return (up / up.max().clamp_min(1e-12)).numpy()


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    return (colormaps[CAM_CMAP](cam)[..., :3] * 255).round().astype(np.uint8)


def overlay_rgb(tile: np.ndarray, cam: np.ndarray) -> np.ndarray:
    mixed = (1 - OVERLAY_ALPHA) * tile + OVERLAY_ALPHA * heatmap_rgb(cam)
    return mixed.round().astype(np.uint8)


def load_tile(path: Path, size: int = TILE_PX) -> np.ndarray:
    """Native tile enlarged with nearest-neighbour, so no detail is invented."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.NEAREST))


def randomization_check(
    model: nn.Module, x: torch.Tensor, targets: Sequence[int], *, seeds: int = 5
) -> list[dict[str, Any]]:
    """Correlate ``layer4`` maps with those of copies whose weights are re-initialized.

    Maps that ignored the trained weights would stay highly correlated (Adebayo et al., 2018).
    """

    def maps(net: nn.Module) -> np.ndarray:
        return grad_cam(net, x, targets)[1]["layer4"].flatten(1).double().numpy()

    reference = maps(model)
    rows = []
    for scope in (("fc",), ("fc", "layer4"), ("",)):  # "" = the whole network
        values = []
        for seed in range(seeds):
            net = copy.deepcopy(model)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                for name in scope:
                    for module in net.get_submodule(name).modules():
                        if hasattr(module, "reset_parameters"):
                            module.reset_parameters()
            for a, b in zip(reference, maps(net), strict=True):
                if a.std() > 0 and b.std() > 0:  # correlation is undefined for a flat map
                    values.append(float(np.corrcoef(a, b)[0, 1]))
        rows.append(
            {
                "randomized": "+".join(scope) or "all layers",
                "median_correlation": float(np.median(values)) if values else None,
                "maps_compared": len(values),
                "maps_total": seeds * len(x),
            }
        )
    return rows


def center_bias(maps: torch.Tensor) -> dict[str, float]:
    """How often maps peak in the central quarter of the cells, and center/border mean ratio.

    Maps without positional preference would peak there 25% of the time. Comparing normal tiles
    with the same tiles wrapped around by half their size separates position from content: content
    from the center then sits at the borders, so maps that follow content should follow it there.
    """
    _, h, w = maps.shape
    center = torch.zeros(h, w, dtype=torch.bool)
    center[h // 4 : h - h // 4, w // 4 : w - w // 4] = True
    peaks = center.flatten()[maps.flatten(1).argmax(dim=1)]
    scaled = maps / maps.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    return {
        "peak_in_central_quarter": float(peaks.double().mean()),
        "center_to_border_mean_ratio": float(scaled[:, center].mean() / scaled[:, ~center].mean()),
    }


# -------------------------------------------------------------------- failure analysis


def prediction_table(npz: Any, temperature: float, tau: float) -> pd.DataFrame:
    """One row per tile from saved logits: classes, raw/calibrated confidence, unsure flag."""
    names = np.asarray(npz["class_names"])
    labels = np.asarray(npz["labels"])
    logits = np.asarray(npz["logits"], dtype=np.float64)

    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    raw, cal = softmax(logits), softmax(logits / temperature)
    pred = logits.argmax(axis=1)
    rows = np.arange(len(labels))
    true_rank = (logits > logits[rows, labels][:, None]).sum(axis=1) + 1
    return pd.DataFrame(
        {
            "sample_id": np.asarray(npz["sample_ids"]).astype(str),
            "true": names[labels],
            "pred": names[pred],
            "correct": pred == labels,
            "confidence_raw": raw[rows, pred],
            "confidence": cal[rows, pred],
            "prob_true": cal[rows, labels],
            "true_class_rank": true_rank,
            "flagged_unsure": cal[rows, pred] < tau,
        }
    )


def _pair(a: str, b: str) -> str:
    return " / ".join(sorted((a, b)))


def pair_table(
    test: pd.DataFrame, val: pd.DataFrame, names: Sequence[str], distance: np.ndarray
) -> pd.DataFrame:
    """All unordered class pairs with error counts and their pre-training similarity measures."""
    documented = {_pair(a, b) for a, b in CONFUSABLE_PAIRS}
    errors, val_errors = test[~test.correct], val[~val.correct]
    rows = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            a_to_b = int(((errors.true == a) & (errors.pred == b)).sum())
            b_to_a = int(((errors.true == b) & (errors.pred == a)).sum())
            rows.append(
                {
                    "pair": _pair(a, b),
                    "class_a": a,
                    "class_b": b,
                    "test_errors": a_to_b + b_to_a,
                    "a_predicted_as_b": a_to_b,
                    "b_predicted_as_a": b_to_a,
                    "val_errors": int(
                        (
                            ((val_errors.true == a) & (val_errors.pred == b))
                            | ((val_errors.true == b) & (val_errors.pred == a))
                        ).sum()
                    ),
                    "documented_confusable": _pair(a, b) in documented,
                    "rgb_distance": float(distance[i, j]),
                }
            )
    table = pd.DataFrame(rows)
    table["rgb_distance_rank"] = table.rgb_distance.rank(method="first").astype(int)
    return table.sort_values(["test_errors", "pair"], ascending=[False, True], ignore_index=True)


def class_table(test: pd.DataFrame, val: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Per-class missed tiles (by true class) and false alarms (by predicted class)."""

    def top(series: pd.Series) -> str:
        counts = series.value_counts()
        # Name every class tied for first place instead of picking one arbitrarily.
        tied = sorted(counts.index[counts == counts.max()]) if len(counts) else []
        return "; ".join(f"{name} ({counts[name]})" for name in tied)

    rows = []
    for name in names:
        truth, guess = test[test.true == name], test[test.pred == name]
        missed, false_alarms = truth[~truth.correct], guess[~guess.correct]
        rows.append(
            {
                "class": name,
                "tiles": len(truth),
                "missed": len(missed),
                "recall": truth.correct.mean(),
                "missed_as": top(missed.pred),
                "false_alarms": len(false_alarms),
                "precision": guess.correct.mean() if len(guess) else float("nan"),
                "false_alarms_from": top(false_alarms.true),
                "missed_flagged_unsure": int(missed.flagged_unsure.sum()),
                "median_confidence_when_missed": missed.confidence.median(),
                "val_missed": int((~val[val.true == name].correct).sum()),
            }
        )
    return pd.DataFrame(rows)


def similarity_summary(errors: pd.DataFrame, pairs: pd.DataFrame) -> list[dict[str, Any]]:
    """Share of errors inside sets of 'similar' class pairs.

    The first two sets were fixed before any model was trained. The third was chosen after seeing
    the errors, so it describes this test set and is not evidence for a prior hypothesis.

    ``expected_share`` is what would result if every wrong tile kept its true class but its wrong
    prediction were drawn uniformly from the other nine classes.
    """
    farmland = {"AnnualCrop", "HerbaceousVegetation", "Pasture", "PermanentCrop"}
    sets = {
        "documented confusable pairs (5 of 45)": pairs[pairs.documented_confusable],
        "10 closest pairs by RGB histogram (10 of 45)": pairs[pairs.rgb_distance_rank <= 10],
        "crop, pasture and herbaceous classes, post hoc (6 of 45)": pairs[
            pairs.class_a.isin(farmland) & pairs.class_b.isin(farmland)
        ],
    }
    n_classes = len(set(pairs.class_a) | set(pairs.class_b))
    rows = []
    for label, subset in sets.items():
        partners = pd.concat([subset.class_a, subset.class_b]).value_counts()
        expected = errors.true.map(partners).fillna(0).sum() / (n_classes - 1)
        observed = int(subset.test_errors.sum())
        rows.append(
            {
                "pair_set": label,
                "errors": observed,
                "errors_total": len(errors),
                "observed_share": observed / len(errors),
                "expected_share": float(expected) / len(errors),
                "val_errors": int(subset.val_errors.sum()),
                "val_errors_total": int(pairs.val_errors.sum()),
            }
        )
    return rows


def select_correct(test: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Per class: the correct tiles with median ('typical') and lowest ('least confident') score."""
    picks = []
    for name in names:
        ranked = test[(test.true == name) & test.correct].sort_values(["confidence", "sample_id"])
        if len(ranked) < 2:
            raise InterpretError(f"fewer than two correct tiles for {name}")
        picks.append(ranked.iloc[[len(ranked) // 2]].assign(group="correct-typical"))
        picks.append(ranked.iloc[[0]].assign(group="correct-least-confident"))
    return pd.concat(picks, ignore_index=True)


def select_error_examples(errors: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Two errors for every pair at least as frequent as the fifth: most confident per direction."""
    cutoff = max(1, int(pairs.test_errors.iloc[min(4, len(pairs) - 1)]))
    picks = []
    for pair in pairs[pairs.test_errors >= cutoff].pair:
        ranked = errors[errors.pair == pair].sort_values("confidence", ascending=False)
        first_per_direction = ranked.drop_duplicates("true")
        rest = ranked.drop(first_per_direction.index)
        picks.append(pd.concat([first_per_direction, rest]).head(2))
    return pd.concat(picks, ignore_index=True)


# ----------------------------------------------------------------------------- figures


def save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    return path


def _show(ax: Any, image: np.ndarray, title: str = "") -> None:
    ax.imshow(image, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=TEXT_SECONDARY, pad=4)


def _colorbar(fig: Figure, axes: Any, **kwargs: Any) -> None:
    bar = fig.colorbar(ScalarMappable(cmap=CAM_CMAP), ax=axes, **kwargs)
    bar.set_ticks([0, 1], labels=["none", "highest\nin tile"])
    bar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY, length=0)
    bar.outline.set_visible(False)


def caption(row: Any) -> str:
    """True class, predicted class and calibrated confidence, for any tile figure."""
    flag = "  (unsure)" if row.flagged_unsure else ""
    confidence = ">99.9%" if row.confidence >= 0.9995 else f"{row.confidence:.1%}"
    return f"True: {short(row.true)}\nPredicted: {short(row.pred)}\nConfidence: {confidence}{flag}"


def plot_tile_panel(row: Any, images: dict[str, np.ndarray], path: Path) -> Path:
    """One tile: every image in ``images`` side by side, with classes and confidence."""
    fig = Figure(figsize=(1.9 * len(images) + 0.5, 2.7), layout="constrained")
    axes = fig.subplots(1, len(images))
    for ax, (title, image) in zip(axes, images.items(), strict=True):
        _show(ax, image, title)
    verdict = "Correct" if row.correct else "Misclassified"
    fig.suptitle(f"{verdict}  |  " + caption(row).replace("\n", "  |  "), fontsize=8.5, color=TEXT)
    _colorbar(fig, axes, shrink=0.75, pad=0.02, aspect=14)
    return save_figure(fig, path)


def plot_cam_grid(
    rows: Sequence[Any],
    images: dict[str, dict[str, np.ndarray]],
    columns: Sequence[str],
    path: Path,
    *,
    title: str,
    blocks: int = 2,
) -> Path:
    """Grid of tiles (``blocks`` per line), each with a caption and the images in ``columns``."""
    n_lines = -(-len(rows) // blocks)
    width = 1.45 + 1.15 * len(columns)
    fig = Figure(figsize=(width * blocks + 0.5, 1.08 * n_lines + 0.7), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.01, hspace=0.01)
    grid = fig.add_gridspec(
        n_lines, blocks * (len(columns) + 1), width_ratios=([1.25] + [1] * len(columns)) * blocks
    )
    axes = []
    for k, row in enumerate(rows):
        line, block = divmod(k, blocks)
        start = block * (len(columns) + 1)
        text = fig.add_subplot(grid[line, start])
        text.axis("off")
        text.text(0.98, 0.5, caption(row), ha="right", va="center", fontsize=6.8, color=TEXT)
        for c, column in enumerate(columns):
            ax = fig.add_subplot(grid[line, start + 1 + c])
            _show(ax, images[row.sample_id][column], column if line == 0 else "")
            axes.append(ax)
    fig.suptitle(title, fontsize=10, color=TEXT)
    _colorbar(fig, axes, shrink=0.35, pad=0.01, aspect=18)
    return save_figure(fig, path)


def plot_error_gallery(errors: pd.DataFrame, tiles: dict[str, np.ndarray], path: Path) -> Path:
    """Every misclassified tile, ordered by true then predicted class."""
    columns = 8
    lines = -(-len(errors) // columns)
    fig = Figure(figsize=(1.32 * columns, 1.68 * lines + 0.5), layout="constrained")
    axes = np.atleast_1d(fig.subplots(lines, columns)).ravel()
    for ax in axes[len(errors) :]:
        ax.axis("off")
    for ax, row in zip(axes, errors.itertuples(), strict=False):
        _show(ax, tiles[row.sample_id])
        ax.set_title(caption(row).replace("Confidence", "Conf."), fontsize=5.8, loc="left", pad=3)
    fig.suptitle(
        f"All {len(errors)} misclassified test tiles, ordered by true and predicted class",
        fontsize=10,
        color=TEXT,
    )
    return save_figure(fig, path)


def _bar_axes(ax: Any) -> None:
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.tick_params(length=0, labelsize=8, labelcolor=TEXT)


def plot_class_errors(classes: pd.DataFrame, path: Path) -> Path:
    """Missed tiles and false alarms per class."""
    table = classes.iloc[::-1]
    y = np.arange(len(table))
    fig = Figure(figsize=(6.6, 4.4), layout="constrained")
    ax = fig.add_subplot()
    series = (("missed", "Missed (true class)", BLUE), ("false_alarms", "False alarms", ORANGE))
    for offset, (column, label, color) in zip((0.2, -0.2), series, strict=True):
        bars = ax.barh(y + offset, table[column], height=0.34, color=color, label=label)
        ax.bar_label(bars, padding=3, fontsize=8, color=TEXT)
    ax.set_yticks(
        y, [f"{short(c)}  (n={n})" for c, n in zip(table["class"], table.tiles, strict=True)]
    )
    _bar_axes(ax)
    ax.set_xlabel("Test tiles", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title("Test errors per class", fontsize=10, color=TEXT, loc="left")
    ax.legend(framealpha=1, edgecolor="white", fontsize=8, loc="lower right")
    return save_figure(fig, path)


def plot_confusion_patterns(
    errors: pd.DataFrame, pairs: pd.DataFrame, names: Sequence[str], path: Path
) -> Path:
    """Left: which true class became which prediction. Right: errors per unordered pair."""
    counts = pd.crosstab(errors.true, errors.pred).reindex(index=names, columns=names, fill_value=0)
    fig = Figure(figsize=(11, 4.9), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1.15, 1])
    values = counts.to_numpy()
    left.imshow(np.where(values > 0, values, np.nan), cmap="Blues", vmin=0, vmax=values.max())
    for i, j in np.argwhere(values > 0):
        dark = values[i, j] > 0.55 * values.max()
        left.text(
            j,
            i,
            values[i, j],
            ha="center",
            va="center",
            fontsize=9,
            color="white" if dark else TEXT,
        )
    for i in range(len(names)):  # correct predictions are left out on purpose
        left.text(i, i, "·", ha="center", va="center", color=GREY)
    labels = [short(n) for n in names]
    left.set_xticks(range(len(names)), labels, rotation=40, ha="right")
    left.set_yticks(range(len(names)), labels)
    left.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
    left.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    left.grid(which="minor", color=GRID_COLOR, linewidth=0.8)
    left.tick_params(which="both", length=0, labelsize=8, labelcolor=TEXT)
    for spine in left.spines.values():
        spine.set_visible(False)
    left.set_xlabel("Predicted class", fontsize=8, color=TEXT_SECONDARY)
    left.set_ylabel("True class", fontsize=8, color=TEXT_SECONDARY)
    left.set_title("Errors only (correct tiles omitted)", fontsize=10, color=TEXT, loc="left")

    shown = pairs[pairs.test_errors > 0].iloc[::-1]
    bars = right.barh(
        np.arange(len(shown)),
        shown.test_errors,
        height=0.62,
        color=[BLUE if d else GREY for d in shown.documented_confusable],
    )
    right.bar_label(bars, padding=3, fontsize=8, color=TEXT)
    right.set_yticks(
        np.arange(len(shown)),
        [f"{short(a)} & {short(b)}" for a, b in zip(shown.class_a, shown.class_b, strict=True)],
    )
    _bar_axes(right)
    right.set_xlabel("Test errors, both directions", fontsize=8, color=TEXT_SECONDARY)
    right.set_title("Errors per class pair", fontsize=10, color=TEXT, loc="left")
    right.legend(
        handles=[
            Patch(color=BLUE, label="Listed as confusable before training"),
            Patch(color=GREY, label="Not listed"),
        ],
        framealpha=1,
        edgecolor="white",
        fontsize=8,
        loc="lower right",
    )
    return save_figure(fig, path)
