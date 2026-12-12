# CLAUDE.md — LandLens

University Data Science / ML project. **Hard deadline: ~18 hours from project start.**
Prioritize working functionality and the grading rubric. No overengineering, no speculative
abstractions, no optional features until the core pipeline, experiments, evaluation, and app work.

## Project

LandLens classifies EuroSAT RGB Sentinel-2 image patches into 10 land-use classes:
AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation, Forest, Highway, Industrial,
Residential, River, SeaLake.

**Research question:** How much do transfer learning and data augmentation improve land-use
classification, and does their value increase when labeled training data is limited?

## Stack

Python 3.12 · PyTorch + torchvision · scikit-learn · NumPy · Pandas · Matplotlib · Seaborn ·
TensorBoard · pytorch-grad-cam (`grad-cam`) · Gradio · Hugging Face Spaces · Google Vertex AI + GCS.

## Data

- EuroSAT RGB: 27,000 images, 64×64, 10 classes. Downloaded to `data/` (git-ignored). Never commit the dataset.
- Stratified 70/15/15 split with a fixed split seed (42) → train 18,900 / val 4,050 / test 4,050.
- Split file lists saved to `splits/` (committed) so every run uses identical splits.
- Training fractions 10% / 50% / 100% → 1,890 / 9,450 / 18,900 images. Subsets are stratified,
  nested (10% ⊂ 50% ⊂ 100%), and fixed by the split seed (not the training seed).
- Val and test sets are always the full 4,050 images regardless of training fraction.
- **The test set is never used for model selection, early stopping, or hyperparameter tuning.**
  Test evaluation happens only after the checkpoint is chosen on validation macro-F1.

## Preprocessing (must be identical in train / evaluate / predict / app)

- **Custom CNN:** native 64×64 input; normalize with per-channel mean/std computed from the
  full training split only (saved to `splits/norm_stats.json`).
- **ResNet-18:** resize to 224×224; standard ImageNet mean/std.
- **Augmentation (train only, when enabled):** random horizontal flip, random vertical flip,
  random 90° rotation (0/90/180/270). Never augment val/test/inference inputs.
- All transforms are defined in ONE place (`src/data.py`) and imported everywhere else.
  The app must use the same function as `evaluate.py`.

## Models

- `cnn`: small custom CNN trained from scratch (conv–BN–ReLU blocks, pooling, dropout, linear head).
- `resnet18`: torchvision ResNet-18 with ImageNet weights; final FC replaced with 10 outputs; full fine-tuning.
- Loss: cross-entropy. Optimizer: AdamW. LR schedule: cosine annealing.
- Best checkpoint = highest **validation macro-F1**.

## Experiment design

- Grid: 2 architectures × 2 augmentation settings (on/off) × 3 fractions = **12 configurations**.
- Seeds 0, 1, 2 → 36 runs. Run seed 0 for all 12 configs first; verify; then seeds 1 and 2.
- Runner requirements:
  - Unique run id: `{model}_aug{0|1}_frac{10|50|100}_seed{n}`.
  - Append results to `results/experiments.csv` after **every** completed run.
  - Skip runs already present in the CSV (resume after interruption).
  - Log train/val loss, accuracy, macro-F1, and LR to TensorBoard (`logs/tensorboard/<run_id>`).
  - Record: model, augmentation, fraction, n_train, seed, hyperparameters, epochs, best epoch,
    val metrics, test metrics (accuracy, macro-F1, macro precision/recall), train time, device.
- Hyperparameter tuning: small, validation-only sweep (e.g., LR / weight decay) on seed 0. Keep it small.

## Evaluation & visualizations

Primary metric: **macro-F1**. Also accuracy, per-class precision/recall/F1.
Required outputs (saved under `results/`):
train/val loss curves · train/val accuracy curves · confusion matrix · per-class P/R/F1 table ·
one-vs-rest ROC curves · precision-recall curves · ablation bar charts (mean ± std over seeds) ·
accuracy/macro-F1 vs training-set size · misclassified image gallery · Grad-CAM on ResNet-18 ·
TensorBoard dashboard screenshots (real ones only).
Report comparison with Helber et al. (2019) EuroSAT results, explaining differences in
architecture, split ratios, and methodology.

## Hardware & paths

- Auto-detect device: CUDA → MPS → CPU. Never hardcode a device.
- Never hardcode absolute paths. Use `pathlib`, paths relative to the repo root, and CLI flags
  (e.g., `--data-dir`, `--output-dir`) with sensible defaults; env vars allowed for cloud.
- Scripts must run unchanged on local CPU, Kaggle/Colab GPU, and Vertex AI custom jobs.
- Set `num_workers` conservatively (Windows: 0–2 is safest).

## Repository layout

```
train.py  evaluate.py  predict.py   # thin CLI entry points
src/        # data.py, models.py, engine (train/eval loops), metrics, plotting
scripts/    # download data, make splits, run experiment grid, make figures
configs/    # experiment / hyperparameter configs
app/        # Gradio app (deployed to Hugging Face Spaces)
pipeline/   # Vertex AI train → evaluate pipeline
docs/crisp-dm/  # CRISP-DM phase documents
data/       # dataset (git-ignored)
splits/     # split CSVs + norm stats (committed)
results/    # CSVs, JSON metrics, figures (committed)
checkpoints/final/  # final weights for the app (committed); everything else ignored
logs/selected/      # selected TensorBoard logs (committed); everything else ignored
tests/      # pytest
```

## Coding conventions

- Simple functions and plain dicts/dataclasses; avoid class hierarchies and frameworks.
- Type hints on public functions; short docstrings. Follow PEP 8.
- Set seeds (Python, NumPy, torch) per run; record them.
- Use `logging` or concise `print`; use `tqdm` for loops.
- Keep entry-point scripts thin; logic lives in `src/`.
- Do not add dependencies without a clear need; update `requirements.txt` when you do.

## Testing

- `pytest tests/` must pass before any commit.
- Fast tests only (no full training): split sizes/stratification/no overlap, subset sizes
  (1,890/9,450/18,900), nesting, transform output shapes (CNN 3×64×64, ResNet 3×224×224),
  model forward pass shapes, augmentation applied to train only, resume logic skips completed runs.
- Run a 1-epoch smoke test on a tiny subset before launching the full grid.

## Integrity rules

- **Never fabricate** results, metrics, plots, screenshots, or training logs. Every number in
  the README, report, slides, and app must come from a committed artifact in `results/`.
- Mark anything not yet produced as **pending**.

## Security

- Never commit secrets: `.env`, GCP service-account keys, HF tokens, API keys.
- Read credentials from environment variables / default application credentials only.
- Do not provision cloud resources (Vertex AI jobs, GCS buckets) or deploy (HF Spaces)
  without explicit user approval. Do not commit or push without the user asking.

## Deliverables (professor)

1. Working ML application  2. Preprocessing + proper splits  3. Approach comparison (CNN vs ResNet-18)
4. Hyperparameter tuning + ablations  5. Classification metrics  6. Extensive eval visualizations
7. Explainability (Grad-CAM) + failure analysis  8. Gradio web app with inference (HF Spaces)
9. Cloud training/eval (Vertex AI, GCS)  10. TensorBoard tracking  11. CRISP-DM docs
12. README + technical docs  13. Research report (title/authors, abstract <300 words, intro,
related work, data, methods, experiments & results, conclusion; supplementary material separate)
14. PowerPoint + 5–15 min demo video  15. Real results/artifacts committed to GitHub.

## Out of scope

Large-image tiling, map generation, model registry, complex cloud infra, extra architectures,
multispectral bands, AutoML. Ask before adding anything not listed here.
