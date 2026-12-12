# LandLens

**Land-use classification of Sentinel-2 satellite imagery with deep learning.**

LandLens classifies 64×64 Sentinel-2 RGB image patches from the
[EuroSAT](https://github.com/phelber/EuroSAT) dataset into 10 land-use categories:

| | | | | |
|---|---|---|---|---|
| Annual Crop | Permanent Crop | Pasture | Herbaceous Vegetation | Forest |
| Highway | Industrial | Residential | River | Sea/Lake |

> **Status: Phase 0 — project setup.** No models have been trained yet. All results,
> figures, and deployments listed below are **pending**.

## Research question

> How much do transfer learning and data augmentation improve land-use classification,
> and does their value increase when labeled training data is limited?

## Approach

| Aspect | Plan |
|---|---|
| Dataset | EuroSAT RGB — 27,000 images, 10 classes |
| Split | Stratified 70 / 15 / 15 (train 18,900 / val 4,050 / test 4,050), fixed seed |
| Training fractions | 10% (1,890), 50% (9,450), 100% (18,900) — stratified, nested subsets |
| Models | Small custom CNN from scratch (64×64 input) vs. ImageNet-pretrained ResNet-18 (224×224 input) |
| Normalization | CNN: training-set mean/std · ResNet-18: ImageNet mean/std |
| Augmentation | Random horizontal/vertical flips + 90° rotations (training only), on vs. off |
| Training | Cross-entropy loss, AdamW, cosine LR schedule |
| Model selection | Best epoch by **validation macro-F1** (test set never used for selection) |
| Experiments | 2 models × 2 augmentation settings × 3 fractions = 12 configs × 3 seeds = 36 runs |
| Methodology | CRISP-DM |

## Planned functionality

- **Training & experiments** — resumable experiment runner with TensorBoard logging and CSV export.
- **Evaluation** — accuracy, macro-F1, per-class precision/recall/F1, confusion matrix,
  ROC and precision-recall curves, learning curves, ablation charts, accuracy vs. training-set size.
- **Explainability & failure analysis** — Grad-CAM on ResNet-18 and a misclassified-image gallery.
- **Web app** — Gradio app with two tabs:
  - *Classify*: upload an image → predicted class, confidence, class probabilities, sample images.
  - *Model Performance*: metrics, confusion matrix, model comparison, and design explanations.
- **Cloud** — simplified Google Vertex AI pipeline (train → evaluate) with artifacts in Google Cloud Storage.
- **Comparison** with published EuroSAT results (Helber et al., 2019).

## Technology stack

Python 3.12 · PyTorch & torchvision · scikit-learn · NumPy · Pandas · Matplotlib · Seaborn ·
TensorBoard · pytorch-grad-cam · Gradio · Hugging Face Spaces · Google Vertex AI · Google Cloud Storage

## Repository organization (planned)

```
LandLens/
├── train.py            # train one configuration            (pending)
├── evaluate.py         # evaluate a checkpoint on the test set (pending)
├── predict.py          # single-image inference              (pending)
├── src/                # data, models, training loop, metrics, plotting
├── scripts/            # dataset download, split creation, experiment grid, figures
├── configs/            # experiment and hyperparameter configs
├── app/                # Gradio app for Hugging Face Spaces
├── pipeline/           # Vertex AI train → evaluate pipeline
├── docs/crisp-dm/      # CRISP-DM documentation
├── data/               # EuroSAT dataset (downloaded locally, not committed)
├── splits/             # fixed train/val/test split files + normalization stats
├── results/            # experiment CSVs, metrics JSON, figures
├── checkpoints/final/  # final model weights used by the app
├── logs/selected/      # selected TensorBoard logs
└── tests/              # pytest unit tests
```

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a local NVIDIA GPU, install the PyTorch build matching your CUDA driver from
<https://pytorch.org/get-started/locally/> **before** `pip install -r requirements.txt`.

Usage instructions will be added as each component is implemented.

## Development status

| Component | Status |
|---|---|
| Repository setup | ✅ Done |
| Data download, splits, preprocessing | ⏳ Pending |
| Models and training script | ⏳ Pending |
| Experiment runner (36 runs) | ⏳ Pending |
| Evaluation and visualizations | ⏳ Pending |
| Grad-CAM and failure analysis | ⏳ Pending |
| Gradio app | ⏳ Pending |
| Hugging Face Spaces deployment | ⏳ Pending |
| Vertex AI pipeline | ⏳ Pending |
| CRISP-DM documentation | ⏳ Pending |
| Report, slides, demo video | ⏳ Pending |

## Results

**Pending.** No experiments have been run yet. Results will be reported here only from
artifacts committed in `results/`.

## References

- P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning
  Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in
  Applied Earth Observations and Remote Sensing, 12(7), 2019.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization.* ICCV 2017.
