"""Write Grad-CAM galleries and the failure analysis for the final, already evaluated model.

Reads ``landlens_final_test_outputs.zip`` (never modified) and the local EuroSAT tiles. The test
split is not re-evaluated: error statistics come from the saved predictions, and the model only
sees the tiles that get a heatmap.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from landlens import interpret as it
from landlens.data import DataError
from landlens.data.dataset import EuroSATDataset, Sample
from landlens.data.splits import default_image_dir
from landlens.data.transforms import NormalizationStats, build_eval_transform
from landlens.training import TrainingError, load_checkpoint, model_from_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN = "ablation/resnet18_aug-on_frac-100_seed-0"
LOGIT_TOLERANCE = 0.05  # saved logits come from a GPU and another torch version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=REPO_ROOT.parent / "landlens_final_test_outputs.zip"
    )
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "interpretability")
    return parser


def write_publication_copy(png: Path) -> Path:
    """Save a JPEG at 80% size next to a large PNG. Git ignores the PNG (1 MB limit in CI)."""
    target = png.with_suffix(".jpg")
    with Image.open(png) as image:
        size = (round(image.width * 0.8), round(image.height * 0.8))
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
            target, quality=88, subsampling=0, optimize=True, progressive=True
        )
    return target


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise it.InterpretError(message)


def load_saved(root: Path) -> dict[str, Any]:
    """Load the saved evaluation and check that all files belong to the same frozen model."""
    test_dir, val_dir = (root / "runs" / RUN / "eval" / split for split in ("test", "val"))
    checkpoint = root / "checkpoints" / RUN / "best.pt"
    metrics = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
    frozen = json.loads((root / "calibration/calibration_frozen.json").read_text(encoding="utf-8"))
    scored = json.loads(
        (root / "calibration/calibrated_test_results.json").read_text(encoding="utf-8")
    )
    digest = _sha256(checkpoint)
    _require(
        digest == metrics["checkpoint"]["sha256"] == frozen["checkpoint_sha256"],
        "checkpoint differs from the one that was evaluated and calibrated",
    )
    _require(
        _sha256(test_dir / "predictions.npz") == scored["test_predictions_sha256"],
        "predictions.npz differs from the one used for the calibrated test results",
    )
    temperature, tau = frozen["temperature"], frozen["tau"]
    tables = {}
    for split, folder in (("test", test_dir), ("val", val_dir)):
        with np.load(folder / "predictions.npz") as npz:
            tables[split] = it.prediction_table(npz, temperature, tau)
            if split == "test":
                names, logits = npz["class_names"].tolist(), npz["logits"]
    test = tables["test"]
    csv = pd.read_csv(test_dir / "predictions.csv")
    _require(
        csv.sample_id.tolist() == test.sample_id.tolist()
        and csv.pred_name.tolist() == test.pred.tolist()
        and csv.label_name.tolist() == test.true.tolist(),
        "predictions.csv and predictions.npz disagree",
    )
    confusion = pd.crosstab(test.true, test.pred).reindex(index=names, columns=names, fill_value=0)
    _require(
        confusion.to_numpy().tolist() == metrics["metrics"]["confusion_matrix"],
        "predictions do not reproduce the saved confusion matrix",
    )
    _require(
        int(test.flagged_unsure.sum()) == scored["unsure_flag"]["flagged"],
        "unsure flags do not reproduce the saved calibrated results",
    )
    return {
        "names": names,
        "logits": dict(zip(test.sample_id, logits, strict=True)),
        "test": test,
        "val": tables["val"],
        "checkpoint": load_checkpoint(checkpoint),
        "identity": {"checkpoint_sha256": digest, "temperature": temperature, "tau": tau},
    }


def run(archive: Path, data_root: Path, out: Path) -> dict[str, Any]:
    _require(archive.is_file(), f"archive not found: {archive}")
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        saved = load_saved(Path(tmp))
    names, test = saved["names"], saved["test"]
    similarity = json.loads(
        (REPO_ROOT / "docs/crisp-dm/artifacts/eda_summary.json").read_text(encoding="utf-8")
    )
    _require(similarity["class_names"] == names, "class order differs from the EDA summary")

    # --- failure analysis: saved predictions only
    distance = np.asarray(similarity["class_similarity"]["distance_matrix"])
    pairs = it.pair_table(test, saved["val"], names, distance)
    classes = it.class_table(test, saved["val"], names)
    errors = test[~test.correct].copy()
    errors["pair"] = [" / ".join(sorted(p)) for p in zip(errors.true, errors.pred, strict=True)]
    errors = errors.merge(pairs[["pair", "documented_confusable", "rgb_distance_rank"]], on="pair")
    errors = errors.sort_values(["true", "pred", "confidence"], ignore_index=True)

    # --- Grad-CAM: all errors plus two correct tiles per class
    selected = pd.concat(
        [errors.assign(group="misclassified"), it.select_correct(test, names)], ignore_index=True
    )
    selected = selected[[*test.columns, "group"]]
    model, cfg = model_from_checkpoint(saved["checkpoint"])
    model.eval()
    norm = saved["checkpoint"]["normalization"]
    dataset = EuroSATDataset(
        default_image_dir(data_root),
        [Sample(s, names.index(t)) for s, t in zip(selected.sample_id, selected.true, strict=True)],
        transform=build_eval_transform(
            cfg.data,
            NormalizationStats(tuple(norm["mean"]), tuple(norm["std"]), norm["source"]),
        ),
    )
    x = torch.stack([dataset[i][0] for i in range(len(dataset))])
    pred_idx = [names.index(p) for p in selected.pred]
    logits, cam_pred = it.grad_cam(model, x, pred_idx, ("layer4", "layer3"))
    _, cam_true = it.grad_cam(model, x, [names.index(t) for t in selected.true])
    half = x.shape[-1] // 2
    _, cam_wrapped = it.grad_cam(model, x.roll((half, half), (2, 3)), pred_idx, tuple(cam_pred))
    expected = np.stack([saved["logits"][s] for s in selected.sample_id])
    logit_diff = np.abs(logits.numpy() - expected).max(axis=1)
    _require(
        logit_diff.max() <= LOGIT_TOLERANCE and logits.argmax(1).tolist() == pred_idx,
        f"model does not reproduce the saved test logits (max difference {logit_diff.max():.4f})",
    )

    out.mkdir(parents=True, exist_ok=True)
    images: dict[str, dict[str, np.ndarray]] = {}
    stems = []
    for i, row in enumerate(selected.itertuples()):
        tile = it.load_tile(dataset.image_dir / row.sample_id)
        cam = it.scale_cam(cam_pred["layer4"][i])
        images[row.sample_id] = {
            "Tile": tile,
            "Heatmap": it.heatmap_rgb(cam),
            "Overlay": it.overlay_rgb(tile, cam),
            "Overlay,\ntrue class": it.overlay_rgb(tile, it.scale_cam(cam_true["layer4"][i])),
            "Overlay,\nlayer3": it.overlay_rgb(tile, it.scale_cam(cam_pred["layer3"][i])),
        }
        stem = f"{Path(row.sample_id).stem}__pred-{row.pred}"
        stems.append(f"gradcam/{row.group}/{stem}")
        folder = out / "gradcam" / row.group / stem
        folder.mkdir(parents=True, exist_ok=True)
        for key in ("Tile", "Heatmap", "Overlay"):
            name = {"Tile": "original"}.get(key, key.lower())
            Image.fromarray(images[row.sample_id][key]).save(folder / f"{name}.png", optimize=True)
        shown = ["Tile", "Heatmap", "Overlay"] + ([] if row.correct else ["Overlay,\ntrue class"])
        it.plot_tile_panel(row, {k: images[row.sample_id][k] for k in shown}, folder / "panel.png")

    # --- figures
    correct = selected[selected.group != "misclassified"]
    it.plot_cam_grid(
        list(correct.itertuples()),
        images,
        ["Tile", "Heatmap", "Overlay"],
        out / "gradcam_correct.png",
        title="Grad-CAM (layer4) for correct test tiles: typical (left) and least confident (right)",
    )
    examples = it.select_error_examples(errors, pairs)
    it.plot_cam_grid(
        list(examples.itertuples()),
        images,
        ["Tile", "Heatmap", "Overlay", "Overlay,\ntrue class", "Overlay,\nlayer3"],
        out / "gradcam_errors.png",
        title="Grad-CAM for errors in the most confused class pairs (predicted class at layer4 unless noted)",
    )
    for name in ("gradcam_correct.png", "gradcam_errors.png"):
        write_publication_copy(out / name)
    it.plot_error_gallery(
        errors, {s: im["Tile"] for s, im in images.items()}, out / "misclassified_gallery.png"
    )
    it.plot_class_errors(classes, out / "per_class_errors.png")
    it.plot_confusion_patterns(errors, pairs, names, out / "confusion_patterns.png")

    # --- tables
    def write(table: pd.DataFrame, name: str) -> None:
        table.to_csv(out / name, index=False, float_format="%.6f", lineterminator="\n")

    write(errors, "misclassified.csv")
    write(classes, "per_class_errors.csv")
    write(pairs, "confusion_pairs.csv")
    write(
        errors.groupby(["true", "pred"])
        .agg(
            errors=("sample_id", "size"),
            median_confidence=("confidence", "median"),
            flagged_unsure=("flagged_unsure", "sum"),
        )
        .reset_index()
        .sort_values(["errors", "true", "pred"], ascending=[False, True, True]),
        "confusion_directions.csv",
    )
    write(
        selected.assign(
            in_error_figure=selected.sample_id.isin(examples.sample_id),
            max_logit_difference=logit_diff,
            folder=stems,
        ),
        "gradcam_tiles.csv",
    )
    summary = {
        **saved["identity"],
        "test_tiles": len(test),
        "test_errors": len(errors),
        "errors_flagged_unsure": int(errors.flagged_unsure.sum()),
        "errors_with_true_class_ranked_second": int((errors.true_class_rank == 2).sum()),
        "median_confidence_errors": float(errors.confidence.median()),
        "median_confidence_correct": float(test[test.correct].confidence.median()),
        "similarity": it.similarity_summary(errors, pairs),
        "gradcam": {
            "layer": "layer4",
            "map_size": list(cam_pred["layer4"].shape[1:]),
            "comparison_layer": "layer3",
            "comparison_map_size": list(cam_pred["layer3"].shape[1:]),
            "tiles_run_through_model": len(selected),
            "max_logit_difference_from_saved": float(logit_diff.max()),
            "empty_maps": int((cam_pred["layer4"].amax(dim=(1, 2)) == 0).sum()),
            "center_bias": {name: it.center_bias(maps) for name, maps in cam_pred.items()},
            "center_bias_tiles_wrapped_by_half": {
                name: it.center_bias(maps) for name, maps in cam_wrapped.items()
            },
            "weight_randomization": it.randomization_check(model, x, pred_idx),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run(args.archive, args.data_root, args.out_dir)
    except (it.InterpretError, DataError, TrainingError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    cam = summary["gradcam"]
    print(f"# errors analysed: {summary['test_errors']} of {summary['test_tiles']} saved tiles")
    print(
        f"# Grad-CAM tiles: {cam['tiles_run_through_model']} "
        f"(max logit difference {cam['max_logit_difference_from_saved']:.1e})"
    )
    print(f"# out_dir: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
