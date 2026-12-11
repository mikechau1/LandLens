# LandLens

[![CI](https://github.com/mikechau1/LandLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mikechau1/LandLens/actions/workflows/ci.yml)

LandLens classifies Sentinel-2 satellite tiles (EuroSAT RGB, 64×64 px, 10 m/px) into
10 land use classes, reports calibrated confidence with an "unsure" flag, and explains
predictions with Grad-CAM. It is backed by a 36-run ablation study answering:

> How much do transfer learning and data augmentation improve land use classification,
> and does their value grow when labeled data is scarce?

## Components
1. **Web app** – upload a tile → class, 10 probabilities, Grad-CAM heatmap, unsure flag.
2. **Cloud pipeline** – retrain and evaluate on demand.
3. **Report** – ablation results, metric visualizations, failure analysis.

## Setup
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
# Install uv (Windows)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/mikechau1/LandLens.git
cd LandLens

# NVIDIA GPU (CUDA 12.6, driver >= 560):
uv sync --extra cu126 --extra dev
# CPU only (also what CI uses):
uv sync --extra cpu --extra dev

uv run pre-commit install
uv run python -c "import landlens, torch; print(landlens.__version__, torch.__version__, torch.cuda.is_available())"
```

<details><summary>pip fallback (no uv)</summary>

```bash
python -m venv .venv && . .venv/Scripts/activate   # or .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu   # or /whl/cu126
pip install -e ".[dev]"
```
pip does not read `uv.lock`; versions of transitive dependencies may differ.
</details>

## Development
```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pytest                # tests
uv run pre-commit run --all-files
uv run python scripts/print_config.py --config configs/resnet18.yaml -o seed=1
```

## Project layout
| Path | Purpose |
|---|---|
| `src/landlens/` | Python package (config, seeding, run naming, tracking, data, models…) |
| `configs/` | YAML experiment configs (`_base_` inheritance + CLI overrides) |
| `scripts/` | Entry-point scripts |
| `notebooks/` | Exploratory notebooks (outputs stripped by pre-commit) |
| `docs/crisp-dm/` | One document per CRISP-DM phase |
| `tests/` | pytest suite (CPU-only) |

## Experiment conventions
- Run name: `{model}_aug-{on|off}_frac-{10|50|100}_seed-{n}[_tag-{tag}]`
- TensorBoard: `runs/<experiment>/<run_name>/` (with `config.yaml`, `meta.json`); view with `uv run tensorboard --logdir runs`
- Checkpoints: `checkpoints/<experiment>/<run_name>/`

## Data & attribution
EuroSAT (Helber et al., 2019), MIT license. Contains modified Copernicus Sentinel data.

## Documentation
See [docs/crisp-dm/](docs/crisp-dm/README.md), starting with
[01 – Business Understanding](docs/crisp-dm/01-business-understanding.md).
