# LandLens

[![CI](https://github.com/mikechau1/LandLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mikechau1/LandLens/actions/workflows/ci.yml)

LandLens is an end-to-end satellite land-use classification project on EuroSAT RGB
(Sentinel-2, 64×64 px, 10 m/px, 10 classes). The finished system will classify tiles,
report calibrated confidence with an `"unsure"` flag, and explain predictions with
Grad-CAM, backed by a 36-run ablation study answering:

> How much do transfer learning and data augmentation improve land use classification,
> and does their value grow when labeled data is scarce?

## Status & Planned Deliverables
- **Implemented (M1):** repository skeleton, `uv` lockfile, Ruff/pre-commit/CI, typed YAML config & override system, deterministic seeding, run naming, TensorBoard tracking, and CRISP-DM Phase 1 documentation.
- **Planned (M2–M5):** EuroSAT data pipeline, SmallCNN & ResNet-18 training, 36-run ablation + matched pretraining control, tuning, calibration, Grad-CAM, and failure analysis.
- **Planned (M6):** public web app (upload a tile → class, 10 probabilities, Grad-CAM heatmap, `"unsure"` flag).
- **Planned (M7):** on-demand cloud retraining and evaluation pipeline.
- **Planned (M8):** reproducible final report with ablation results, metric visualizations, and failure analysis.

## Setup
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).
The committed `uv.lock` targets **Linux x86_64** and **Windows AMD64** (for macOS/ARM, use the `pip` fallback below).

```powershell
# Install uv (Windows)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/mikechau1/LandLens.git
cd LandLens
```

Choose **one** PyTorch environment (`cu126` and `cpu` are mutually exclusive extras):

```powershell
# Option A: NVIDIA GPU (CUDA 12.6)
uv sync --extra cu126 --extra dev
```

```powershell
# Option B: CPU only (also what CI uses)
uv sync --extra cpu --extra dev
```

Then enable hooks and verify the installation:

```powershell
uv run pre-commit install
uv run python -c "import landlens, torch; print(landlens.__version__, torch.__version__, torch.cuda.is_available())"
```

<details><summary>pip fallback (no uv / macOS / ARM)</summary>

```bash
python -m venv .venv && . .venv/Scripts/activate   # or .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu   # or /whl/cu126
pip install -e ".[dev]"
```
pip does not read `uv.lock`; versions of transitive dependencies may differ.
</details>

### Dataset download
Download and verify the EuroSAT RGB dataset (27,000 64×64 RGB tiles, ~90 MB) into `data/eurosat/2750`:

```bash
uv run python scripts/download_data.py                  # download & verify (auto mirror fallback)
uv run python scripts/download_data.py --verify-only    # verify existing dataset & manifest
uv run python scripts/download_data.py --archive PATH   # install from a manually downloaded zip
```

- Uses pinned `torchvision==0.22.1` first, automatically falling back to the Zenodo (`EuroSAT_RGB.zip`) and DFKI (`EuroSAT.zip`) mirrors if unavailable.
- Behind a corporate proxy or custom TLS CA, set `SSL_CERT_FILE=/path/to/ca-bundle.pem` rather than disabling SSL verification.

## Development
```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pytest                # tests
uv run pre-commit run --all-files
uv run python scripts/print_config.py --config configs/resnet18.yaml -o seed=1
uv run python scripts/print_model.py --config configs/smallcnn.yaml --summary-only   # parameter count
uv run python scripts/train.py --config configs/resnet18.yaml -o seed=1 -o data.train_fraction=0.1
uv run python scripts/train.py --config configs/resnet18.yaml -o seed=1 -o data.train_fraction=0.1 --resume
uv run python scripts/evaluate.py --config configs/resnet18.yaml -o seed=1 -o data.train_fraction=0.1   # val split
uv run python scripts/run_ablation.py --dry-run                     # 36-run grid + 6 control runs, status and time estimate
uv run python scripts/run_ablation.py -o train.device=cuda          # train + validate every unfinished run (resumable)
uv run python scripts/aggregate_ablation.py                         # results/val/: ablation.csv, summary.csv, gains.csv, figures/
```

Config notes:
- Pick the model architecture via its base file (`configs/smallcnn.yaml` or `configs/resnet18.yaml`) rather than overriding `model.name`, so `model.pretrained` and the model's default `optimizer.lr` stay consistent.
- Override values use YAML 1.1 parsing; quote numeric or boolean-like values when targeting string fields (for example `-o logging.tag="'10'"`).

## Project layout
| Path | Purpose |
|---|---|
| `src/landlens/` | Python package (config, seeding, run naming, tracking, data, models…) |
| `configs/` | YAML experiment configs (`_base_` inheritance + CLI overrides) |
| `scripts/` | Entry-point scripts |
| `notebooks/` | Exploratory notebooks (outputs stripped by pre-commit) |
| `docs/crisp-dm/` | One document per CRISP-DM phase |
| `tests/` | pytest suite (CPU-only in CI) |

## Experiment conventions
- Run name: `{model}_aug-{on|off}_frac-{pct}_seed-{n}[_tag-{tag}]` (standard ablation uses `pct` in `{10, 50, 100}`; non-grid variants such as tuning or control runs should set a distinct `logging.tag` or `logging.experiment`).
- TensorBoard: `runs/<experiment>/<run_name>/` (with `config.yaml`, `meta.json`); view with `uv run tensorboard --logdir runs`
- Checkpoints: `checkpoints/<experiment>/<run_name>/` with `best.pt` (highest validation macro F1; weights, config, class names, normalization, git SHA) and `last.pt` (full state for `--resume`)
- Per-run outputs in `runs/<experiment>/<run_name>/`: TensorBoard events (x-axis = optimizer step), `history.jsonl` (one row per epoch), and `summary.json`
- Evaluation outputs in `runs/<experiment>/<run_name>/eval/<split>/`: `metrics.json` (stable schema for aggregation), `confusion_matrix.{csv,png}`, `predictions.csv` and `predictions.npz` (exact logits per tile). The test split is evaluated only with `--split test`, after all choices are frozen.

## Data & attribution
EuroSAT (Helber et al., 2019), MIT license. Contains modified Copernicus Sentinel data.

## Documentation
See [docs/crisp-dm/](docs/crisp-dm/README.md), starting with
[01 – Business Understanding](docs/crisp-dm/01-business-understanding.md).
