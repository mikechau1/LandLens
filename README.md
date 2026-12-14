# LandLens

[![CI](https://github.com/mikechau1/LandLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mikechau1/LandLens/actions/workflows/ci.yml)

LandLens classifies satellite tiles into 10 land-use classes. It reports a calibrated confidence, marks doubtful results as "Unsure" and shows which areas influenced the prediction.

**[Try the web app](https://huggingface.co/spaces/arsalanmsyed/landlens)** · **[Download the model](https://huggingface.co/arsalanmsyed/landlens-model)** · **[Read the documentation](docs/crisp-dm/README.md)**

The project covers the full path: data preparation, experiments, evaluation, a public web app and a retraining pipeline in the cloud. It asks:

> How much do transfer learning and data augmentation improve land-use classification,
> and does their value grow when labeled data is scarce?

## Project Deliverables
| Deliverable | Link |
|---|---|
| Project report | [Read the report](https://docs.google.com/document/d/1Juk08flxRCe3OX9VjaNNGilwFffV6Le3nm6KL21UWO8/edit?usp=sharing) (Google Docs) |
| Presentation video | [Watch the presentation](https://www.youtube.com/watch?v=g8jFVjXzu1o) (YouTube) |
| Presentation slides | [LandLens.pptx](docs/presentation/LandLens.pptx) |
| Application demo video | [Watch the demo](https://youtu.be/3kcKx9H5r40) (YouTube) |
| Live application | [Open LandLens](https://huggingface.co/spaces/arsalanmsyed/landlens) (Hugging Face, no account needed) |

> **Note:** Please open the [PowerPoint slides](docs/presentation/LandLens.pptx) alongside the presentation video. Some images did not load in the recording, and the slides show all of them.

## Results at a glance
**Final model on the held-out test split** (4,050 tiles, scored once after every choice was frozen):

| Accuracy | Macro F1 | Lowest class recall | Calibration error (ECE) | Marked "Unsure" | Errors caught by "Unsure" |
|---:|---:|---:|---:|---:|---:|
| **99.01%** | **0.9897** | 0.9733 (Pasture) | 0.0049 | 8.1% | 39 of 40 |

Three sets of results appear in this repository. They must not be mixed:

| Result | Model | Split | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| **Final result** | Final ResNet-18, used in the web app | **Test** | **0.9901** | **0.9897** |
| Model selection | The same model | Validation | 0.9899 | 0.9897 |
| Cloud pipeline check | A separate ResNet-18, trained later on Vertex AI | Validation only | 0.9904 | 0.9901 |

## Where to find everything
| Topic | Location |
|---|---|
| Documentation of all six CRISP-DM phases | [docs/crisp-dm/](docs/crisp-dm/README.md) |
| Model choices: loss, activations, normalization, optimizer | [04-modeling.md](docs/crisp-dm/04-modeling.md) |
| Metrics, calibration, limitations | [05-evaluation.md](docs/crisp-dm/05-evaluation.md) |
| Figures and tables | [results/evaluation/](results/evaluation/) |
| Evaluation dashboard | `results/dashboard.html` (clone the repository, then open it in a browser) |
| TensorBoard logs and screenshots | [results/tensorboard/](results/tensorboard/README.md) |
| Failure analysis and Grad-CAM | [results/interpretability/REPORT.md](results/interpretability/REPORT.md) |
| Cloud pipeline and its results | [cloud/vertex_ai/](cloud/vertex_ai/README.md), [results/cloud/](results/cloud/README.md) |

## Data
[EuroSAT RGB](https://github.com/phelber/EuroSAT) has 27,000 Sentinel-2 tiles from 34 European countries. Each is 64×64 pixels at 10 m per pixel, so about 640 m across.

| Class | Tiles | Class | Tiles |
|---|---:|---|---:|
| Annual crop | 3,000 | Pasture | 2,000 |
| Forest | 3,000 | Permanent crop | 2,500 |
| Herbaceous vegetation | 3,000 | Residential | 3,000 |
| Highway | 2,500 | River | 2,500 |
| Industrial | 2,500 | Sea/lake | 3,000 |

![Sample tiles of each class](docs/crisp-dm/figures/02-sample-grid.png)

The tiles are split once into 70% training, 15% validation and 15% test, with equal class shares ([saved split](splits/README.md)). Normalization statistics come from the training split only.

## Model and training
| | |
|---|---|
| **Architecture** | ResNet-18 (11.2 million parameters), pretrained on ImageNet, all layers fine-tuned, new 10-class output layer |
| **Input** | RGB tile, 64×64, upsampled to 128×128 ([why](docs/adr/0001-resnet18-input-size.md)) |
| **Output** | 10 class probabilities |
| **Loss and activations** | Cross-entropy; ReLU in the network, softmax on the output for predictions |
| **Optimizer** | AdamW, learning rate 3e-4 with cosine decay, weight decay 1e-4, batch size 64 |
| **Augmentation** | Random flips and 90° turns, training only |
| **Length** | Up to 30 epochs, stopping after 5 without improvement; the epoch with the best validation macro F1 is kept |

The comparison model, SmallCNN, has 1.2 million parameters and is trained from scratch. The reasons for each choice are in [04-modeling.md](docs/crisp-dm/04-modeling.md).

## Experiments
20 runs, all scored on the **validation** split:

- **18 ablation runs:** three setups (pretrained ResNet-18, ResNet-18 from scratch, SmallCNN) × augmentation on or off × 10%, 50% or 100% of the training data.
- **2 learning-rate checks**, one per architecture.

![Ablation results](results/evaluation/ablation.png)

- **Pretraining helps most with little data:** +8.9 points of macro F1 with 10% of the data, +1.0 with all of it.
- **Augmentation helped in all nine comparisons:** by 0.3 to 1.7 points for the pretrained ResNet-18 and SmallCNN, and by 4 to 15 points for ResNet-18 from scratch.
- **Each setup was trained once** (seed 0), so small differences may be chance.

All runs are in [experiments.csv](results/evaluation/experiments.csv).

## Test results
![Precision, recall and F1 per class](results/evaluation/test_per_class.png)

![Test confusion matrix](results/evaluation/test_confusion_matrix.png)

### Calibration and the "Unsure" label
- **Temperature scaling (T = 1.382516)** softens the probabilities so that confidence better matches accuracy. It never changes the predicted class.
- **Threshold (τ = 0.988838):** results with a lower confidence are marked "Unsure". On the test split this flagged 328 tiles, including 39 of the 40 errors.
- Both values were chosen on the validation split and frozen before the test evaluation.

![Error rate against coverage](results/evaluation/risk_coverage.png)

### Errors and Grad-CAM
Errors concentrate in classes that look alike, such as herbaceous vegetation and pasture. Some tiles show both a highway and a river but carry only one label.

![Grad-CAM for errors](results/interpretability/gradcam_errors.jpg)

Grad-CAM shows roughly which areas a prediction was sensitive to. It does not prove how the model reasons. See the [full analysis](results/interpretability/REPORT.md).

## Cloud pipeline
One command starts a pipeline on Google Cloud Vertex AI: prepare the data, train on a GPU, evaluate on the validation split, export the results. It ran successfully twice:

| Run | Setup | GPU | Training job | Validation accuracy | Validation macro F1 |
|---|---|---|---:|---:|---:|
| Smoke test | SmallCNN, 10% of the data, 2 epochs | Tesla T4 | 3 min | 0.7222 | 0.7080 |
| Full run | ResNet-18, 100% of the data, stopped after 25 epochs | Tesla T4 | 14 min | 0.9904 | 0.9901 |

![The Vertex AI runs in TensorBoard](results/tensorboard/tensorboard_vertex_ai.png)

These are validation scores of separate models. They were never scored on the test split and are not used in the web app. Job records, settings and metrics are in [results/cloud/](results/cloud/README.md).

## Install
You need Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/), on Windows or Linux (x86-64).

```powershell
git clone https://github.com/mikechau1/LandLens.git
cd LandLens
uv sync --extra cpu --extra app --extra dev
```

For an NVIDIA GPU, use `--extra cu126` instead of `--extra cpu`.

<details><summary>Without uv, or on macOS or ARM</summary>

```bash
python3.12 -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app,dev]"
```
On macOS, leave out `--index-url ...`. pip does not read `uv.lock`, so other package versions may differ. In the commands below, leave out `uv run`.
</details>

## Classify a tile
**1. Download the model** (45 MB, public, no account needed):

```powershell
uv run hf download arsalanmsyed/landlens-model best.pt --local-dir checkpoints/final/resnet18_aug-on_frac-100_seed-0
```

**2. Start the web app** and open http://127.0.0.1:7860. Stop it with `Ctrl+C`.

```powershell
uv run python scripts/app.py --open
```

**Or use it from Python.** Save this as `predict.py` in the repository folder and run `uv run python predict.py`:

```python
from landlens.inference import load_predictor, read_image, to_tile

predictor = load_predictor()
result = predictor.predict(to_tile(read_image("examples/River_1637.jpg")))
print(result.label, f"{result.confidence:.1%}", "(unsure)" if result.unsure else "")
```

The folder `examples/` has one validation tile per class. The app accepts PNG and JPG files. It crops the center square, resizes it to 64×64 and processes it exactly like the evaluation tiles. The checkpoint's SHA-256 is checked at startup, and any other file is refused.

Uploads are deleted after about 10 minutes, and when the app is stopped with `Ctrl+C`.

## Train and evaluate
```powershell
# Download the dataset (about 90 MB) to data/
uv run python scripts/download_data.py

# Train with the final model's settings (needs an NVIDIA GPU and --extra cu126)
uv run python scripts/train.py --config configs/resnet18.yaml -o train.device=cuda -o train.amp=true -o train.early_stopping_patience=5

# Score the result on the validation split
uv run python scripts/evaluate.py --config configs/resnet18.yaml -o train.device=cuda -o train.amp=true -o train.early_stopping_patience=5

# Follow the training in TensorBoard
uv run --with "setuptools<81" tensorboard --logdir runs
```

- Your results will be close but not identical: the final model was trained on Kaggle with a newer PyTorch version.
- To train SmallCNN, use `configs/smallcnn.yaml`. To use 10% of the data, add `-o data.train_fraction=0.1`.
- `uv run python scripts/run_ablation.py --dry-run` lists the planned grid of 36 + 6 runs (three seeds). Only seed 0 was run.
- `--with "setuptools<81"` is needed because of a [version conflict in TensorBoard](results/tensorboard/README.md).

**In the cloud:** follow the [Vertex AI guide](cloud/vertex_ai/README.md). Without `--submit`, it only checks the settings and costs nothing.

<details><summary>Output files and run names</summary>

- Run name: `{model}_aug-{on|off}_frac-{pct}_seed-{n}[_tag-{tag}]`. Give variants their own `logging.tag` or `logging.experiment`.
- `runs/<experiment>/<run_name>/`: settings, TensorBoard events, `history.jsonl` (one row per epoch) and `summary.json`.
- `runs/<experiment>/<run_name>/eval/<split>/`: `metrics.json`, confusion matrix and predictions. The test split is scored only with `--split test`, after all choices are frozen.
- `checkpoints/<experiment>/<run_name>/`: `best.pt` (highest validation macro F1) and `last.pt` (for `--resume`).
- Choose the model through its config file, not by overriding `model.name`, so that its learning rate and input size match.
</details>

## Limitations
- **Only EuroSAT was tested.** The tiles are European, RGB and mostly cloud-free. Accuracy on other images is unknown.
- **The model always picks one of its 10 classes.** It can be confidently wrong about unsuitable images.
- **One training seed.** How much results vary between seeds is unknown.
- **Scores may be optimistic.** The split is random, so neighboring areas can appear in both training and test data.
- **Not for real decisions** on planning, law or safety without human review.

More in [05-evaluation.md](docs/crisp-dm/05-evaluation.md#10-limitations).

## Development
```powershell
uv run pre-commit install
uv run ruff check .
uv run ruff format .
uv run pytest
```

| Path | Content |
|---|---|
| `src/landlens/` | Python package: data, models, training, metrics, inference |
| `scripts/` | Commands for data, training, evaluation, figures and the app |
| `configs/`, `splits/`, `calibration/` | Settings, the fixed data split, frozen temperature and threshold |
| `docs/`, `notebooks/` | CRISP-DM documents, presentation, design decision, data exploration and [Kaggle notebooks](notebooks/kaggle/README.md) |
| `results/` | Figures, tables, dashboard, TensorBoard logs, cloud run records |
| `cloud/vertex_ai/` | Cloud pipeline |
| `deploy/huggingface-space/` | The published web app. Most files are copies: edit the originals, then run `uv run python scripts/build_space.py` |
| `tests/` | Test suite |

The figures are made by `scripts/make_report_figures.py` and `scripts/analyze_failures.py`. Both need the original experiment archives, which are too large for this repository.

## Credits
EuroSAT: Helber et al. (2019), MIT license. Contains modified Copernicus Sentinel data. ImageNet weights: torchvision.
