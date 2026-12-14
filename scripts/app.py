"""LandLens web app: upload a satellite tile, get its land-use class, confidence and heatmap."""

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

from landlens.data.eurosat import CLASS_INFO, CLASS_NAMES
from landlens.inference import (
    DEFAULT_CALIBRATION,
    REPO_ROOT,
    TAU,
    ArtifactError,
    ImageInputError,
    Prediction,
    Predictor,
    load_predictor,
    read_image,
    resolve_checkpoint,
    to_tile,
)
from landlens.interpret import TILE_PX
from landlens.training import TrainingError

DISPLAY = dict(zip(CLASS_NAMES, CLASS_INFO.display_names, strict=True))
DESCRIPTIONS = {
    "AnnualCrop": "Fields replanted every year, such as wheat, maize or vegetables.",
    "Forest": "Areas covered by trees.",
    "HerbaceousVegetation": "Natural grass, herbs and low shrubs that are not farmed.",
    "Highway": "Major roads and the land right beside them.",
    "Industrial": "Factories, warehouses and other large commercial buildings.",
    "Pasture": "Grassland used for grazing animals or cutting hay.",
    "PermanentCrop": "Crops that stay for years, such as vineyards, orchards and olive groves.",
    "Residential": "Houses, apartment blocks, gardens and local streets.",
    "River": "Rivers and canals with their banks.",
    "SeaLake": "Open water: seas, lakes and reservoirs.",
}

CATEGORY, PROBABILITY = "Category", "Probability (%)"

# Uploaded and generated images live in a temporary folder that is removed when the app stops;
# while it runs, files older than UPLOAD_MAX_AGE seconds are deleted every CLEANUP_EVERY seconds.
CLEANUP_EVERY, UPLOAD_MAX_AGE = 60, 600
MAX_UPLOAD = "10mb"
MAX_QUEUE = 20  # visitors waiting; one image is classified at a time (about 0.25 s on CPU)
MAX_DISPLAY_PX = 1024

# One validation tile per class, named <class>_<number>.jpg: the tile whose confidence is the
# median of its class. Test tiles must never be added here.
SAMPLES = sorted((REPO_ROOT / "examples").glob("*.jpg"))

INTRO = """
# LandLens
Upload a satellite image and LandLens tells you what kind of land it shows, how sure it is, and
which parts of the image mattered most.

It is built for **EuroSAT-style satellite tiles** (Sentinel-2, true color). It is not a
general-purpose photo classifier.
"""

UPLOAD_HINT = """
**Best results:** a Sentinel-2 color tile of 64×64 pixels, about 640 m across, in Europe. Other
images are cropped to a square and shrunk to 64×64, and their results are less reliable.
"""  # noqa: RUF001

HEATMAP_NOTE = """
Brighter areas had more influence on the result. This heatmap (Grad-CAM) is a rough picture of
what the model was sensitive to. It does not prove how the model reached its answer.
"""

HOW_IT_WORKS = f"""
**Confidence.** LandLens gives each of the 10 categories a probability. Together they add up to
100%. The raw probabilities were slightly overconfident, so they are adjusted with one fixed
correction that never changes which category comes first.

**The "Unsure" label.** When the top probability is below **{TAU:.1%}**, LandLens adds an "Unsure"
warning. You still get a predicted category, but you should check the image yourself. The bar is
high on purpose. On 4,050 test tiles it flagged about 8% of them, and those included 39 of the
model's 40 mistakes.

**What it cannot do.** LandLens always picks one of its 10 categories, even for a photo of a cat.
It does not detect unsuitable images, and "Unsure" is not a test for them: it can be confident
and wrong about images unlike its training data. It learned from European
Sentinel-2 tiles, and it can struggle where a tile mixes several kinds of land. Do not
use it for legal, safety or planning decisions.
"""

PRIVACY = f"""
**Your images.** Uploads are used only to produce your result. They are deleted automatically
after about {UPLOAD_MAX_AGE // 60} minutes, and when the app is shut down.
"""

ATTRIBUTION = """
Trained on EuroSAT (Helber et al., 2019). Contains modified Copernicus Sentinel data [2015–2018].
"""  # noqa: RUF001

CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
.ll-card { border: 1px solid var(--border-color-primary); border-left: 6px solid var(--ll-mark);
  border-radius: 10px; padding: 18px 20px; background: var(--background-fill-secondary); }
.ll-ok { --ll-mark: #257de0; }
.ll-unsure { --ll-mark: #d98200; }
.ll-empty { --ll-mark: var(--border-color-primary); }
.ll-status { font-weight: 600; margin: 0 0 6px; }
.ll-label { font-size: 1.9rem; font-weight: 700; line-height: 1.2; margin: 0; }
.ll-card p { margin: 6px 0 0; }
.ll-card ol { margin: 4px 0 0; padding-left: 1.3em; list-style: decimal; }
.ll-card .ll-sub { font-weight: 600; margin-top: 14px; }
#ll-samples .grid-wrap { max-height: none !important; }
#ll-samples .grid-container { grid-template-columns: repeat(5, minmax(0, 1fr)) !important; }
@media (max-width: 640px) {
  #ll-samples .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
}
.ll-note { font-size: 0.9rem; }
.ll-table { width: 100%; border-collapse: collapse; }
.ll-table, .ll-table thead, .ll-table tr { border: 0 !important; }
.ll-table th, .ll-table td { text-align: left; vertical-align: top; padding: 7px 10px !important;
  border: 0 !important; border-bottom: 1px solid var(--border-color-primary) !important; }
.ll-table .ll-num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
"""


def percent(p: float) -> str:
    """One decimal, without rounding to a misleading 0% or 100%."""
    if p >= 0.9995:
        return ">99.9%"
    return "<0.1%" if p < 0.0005 else f"{p:.1%}"


def _html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


EMPTY_CARD = (
    '<div class="ll-card ll-empty"><p class="ll-status">No result yet</p>'
    "<p>Upload an image and press <b>Predict</b>.</p></div>"
)


def result_card(prediction: Prediction, size: tuple[int, int]) -> str:
    name = _html(DISPLAY[prediction.label])
    confidence = _html(percent(prediction.confidence))
    if prediction.unsure:
        css, status = "ll-unsure", "⚠ Unsure: please check this one yourself"
        if confidence == f"{TAU:.1%}":  # would read as if the threshold had been reached
            confidence = f"just under {confidence}"
        detail = (
            f"This is still LandLens's predicted category, but only a best guess with {confidence} "
            f"confidence. It needs at least {TAU:.1%} to be shown without this warning."
        )
    else:
        css, status, detail = "ll-ok", "✓ Confident result", f"{confidence} confidence"
    top = "".join(
        f"<li>{_html(DISPLAY[c])}: {_html(percent(p))}</li>" for c, p in prediction.ranked[:3]
    )
    note = ""
    if size != (64, 64):
        cropped = "cropped to a square and " if size[0] != size[1] else ""
        note = (
            f'<p class="ll-note">Your image is {size[0]}×{size[1]} pixels. It was {cropped}'  # noqa: RUF001
            "resized to 64×64 before classification, so treat the result with extra care.</p>"  # noqa: RUF001
        )
    return (
        f'<div class="ll-card {css}" role="status"><p class="ll-status">{status}</p>'
        f'<p class="ll-label">{name}</p><p>{detail}</p>'
        f'<p class="ll-sub">Top three</p><ol>{top}</ol>{note}</div>'
    )


def category_table(prediction: Prediction | None = None) -> str:
    """All 10 categories with descriptions, plus sorted probabilities once there is a result."""
    if prediction is None:
        ranked = [(name, None) for name in CLASS_NAMES]
    else:
        ranked = list(prediction.ranked)
    head = "<th>Category</th>"
    head += "" if prediction is None else '<th class="ll-num">Probability</th>'
    rows = ""
    for name, p in ranked:
        cell = "" if p is None else f'<td class="ll-num">{_html(percent(p))}</td>'
        rows += (
            f"<tr><td><b>{_html(DISPLAY[name])}</b></td>{cell}<td>{DESCRIPTIONS[name]}</td></tr>"
        )
    return (
        f'<table class="ll-table"><thead><tr>{head}<th>What it means</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )


def chart_data(prediction: Prediction) -> pd.DataFrame:
    return pd.DataFrame(
        {
            CATEGORY: [DISPLAY[name] for name, _ in prediction.ranked],
            PROBABILITY: [round(100 * p, 2) for _, p in prediction.ranked],
        }
    )


def display_image(image: Image.Image) -> Image.Image:
    """Enlarge small tiles without smoothing; shrink very large images for display."""
    if max(image.size) >= TILE_PX:
        shown = image.copy()
        shown.thumbnail((MAX_DISPLAY_PX, MAX_DISPLAY_PX))
        return shown
    factor = TILE_PX // max(image.size)
    return image.resize((image.width * factor, image.height * factor), Image.Resampling.NEAREST)


def classify(predictor: Predictor, path: str | None) -> tuple:
    """Run one upload through the model and return a value for every output component."""
    if path is None:
        raise gr.Error("Please upload an image first.", print_exception=False)
    try:
        image = read_image(path)
    except ImageInputError as exc:
        raise gr.Error(str(exc), print_exception=False) from exc
    tile = to_tile(image)
    prediction = predictor.predict(tile)
    return (
        result_card(prediction, image.size),
        display_image(image),
        predictor.explain(tile, prediction.label),
        chart_data(prediction),
        category_table(prediction),
    )


def refuse_urls(component: gr.Image) -> None:
    """Accept uploaded files only.

    Through the API, Gradio would otherwise download any web address a visitor sends as the
    image, without applying the upload size limit.
    """
    store = component.async_move_resource_to_block_cache

    async def store_local_file(path: str | Path | None) -> str | None:
        if path is not None and str(path).strip().lower().startswith(("http:", "https:")):
            raise gr.Error("Please upload an image file, not a link.", print_exception=False)
        return await store(path)

    component.async_move_resource_to_block_cache = store_local_file


def pick_sample(event: gr.SelectData) -> str:
    """Put the clicked sample into the upload box. Only the index comes from the browser."""
    return str(SAMPLES[event.index])


def build_app(predictor: Predictor) -> gr.Blocks:
    with gr.Blocks(
        title="LandLens", analytics_enabled=False, delete_cache=(CLEANUP_EVERY, UPLOAD_MAX_AGE)
    ) as app:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(min_width=300):
                upload = gr.Image(
                    label="Satellite image (PNG or JPG)",
                    type="filepath",
                    sources=["upload"],
                    height=300,
                )
                # Hand over the raw file: Gradio would otherwise decode it first and turn a
                # damaged upload into an unhelpful generic error.
                upload.preprocess = lambda payload: None if payload is None else payload.path
                refuse_urls(upload)
                button = gr.Button("Predict", variant="primary", size="lg")
                gr.Markdown(UPLOAD_HINT)
            with gr.Column(min_width=300):
                card = gr.HTML(EMPTY_CARD, padding=False)
        gr.Markdown(
            "**No image at hand?** Click a sample, then press **Predict**. The captions are the "
            "true categories. The model was not trained on these tiles."
        )
        samples = gr.Gallery(
            [(path, DISPLAY[path.stem.split("_")[0]]) for path in SAMPLES],
            show_label=False,
            columns=5,
            height="auto",
            elem_id="ll-samples",
            allow_preview=False,
            interactive=False,
            buttons=[],
        )
        with gr.Column(visible=False) as details:
            gr.Markdown("## Which parts of the image mattered")
            with gr.Row():
                # No "share" button: it would publish the user's image on Hugging Face.
                original, overlay = (
                    gr.Image(
                        label=label,
                        format="png",
                        interactive=False,
                        height=340,
                        buttons=["download", "fullscreen"],
                    )
                    for label in ("Your image", "Grad-CAM heatmap (approximate)")
                )
            gr.Markdown(HEATMAP_NOTE)
            gr.Markdown("## Probability of each category")
            chart = gr.BarPlot(
                x=CATEGORY,
                y=PROBABILITY,
                sort="-y",
                y_lim=[0, 100],
                x_title=" ",
                x_label_angle=-40,
                height=320,
            )
        gr.Markdown("## The 10 categories")
        table = gr.HTML(category_table(), padding=False)
        with gr.Accordion("How it works and what it cannot do", open=True):
            gr.Markdown(HOW_IT_WORKS)
            gr.Markdown(PRIVACY)
        gr.Markdown(ATTRIBUTION)

        button.click(
            lambda path: classify(predictor, path),
            upload,
            [card, original, overlay, chart, table],
            api_name="classify",
            concurrency_limit=1,
        ).success(lambda: gr.Column(visible=True), None, details, api_visibility="private")
        samples.select(pick_sample, None, upload, api_visibility="private", show_progress="hidden")
        # Never leave the previous result next to a new image.
        upload.change(
            lambda: (EMPTY_CARD, gr.Column(visible=False), category_table()),
            None,
            [card, details, table],
            api_visibility="private",
            show_progress="hidden",
        )
    return app.queue(max_size=MAX_QUEUE)


def default_host() -> str:
    """This computer only, except inside a Hugging Face Space, which must accept its proxy."""
    in_space = "SPACE_ID" in os.environ or "HF_SPACE_ID" in os.environ
    return "0.0.0.0" if in_space else "127.0.0.1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Default: the repository in LANDLENS_MODEL_REPO_ID, else checkpoints/final/.",
    )
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda[:n].")
    parser.add_argument("--host", default=default_host(), help="0.0.0.0 to accept other machines.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="Open the app in the browser.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        checkpoint = args.checkpoint or resolve_checkpoint()
        predictor = load_predictor(checkpoint, args.calibration, args.device)
    except (ArtifactError, TrainingError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"# model verified and loaded on {predictor.device}")
    with tempfile.TemporaryDirectory(prefix="landlens-", ignore_cleanup_errors=True) as tmp:
        os.environ["GRADIO_TEMP_DIR"] = tmp
        build_app(predictor).launch(
            server_name=args.host,
            server_port=args.port,
            inbrowser=args.open,
            share=False,
            ssr_mode=False,
            allowed_paths=[str(path) for path in SAMPLES],
            max_file_size=MAX_UPLOAD,
            footer_links=[],
            run_history=False,
            enable_monitoring=False,
            css=CSS,
            theme=gr.themes.Default(primary_hue="blue", font=["system-ui", "sans-serif"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
