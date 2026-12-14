# LandLens — CRISP-DM Phase 4: Modeling

| Field | Value |
|---|---|
| **Project** | LandLens: Land-Use Classification from Satellite Imagery |
| **CRISP-DM Phase** | 4 of 6 — Modeling |
| **Version** | 1.0 |
| **Date** | 2026-12-13 |
| **Author** | LandLens team |
| **Status** | Draft for review |
| **Related** | [CRISP-DM Index](README.md) · [Data Preparation](03-data-preparation.md) · [Evaluation](05-evaluation.md) · [ADR 0001: input size](../adr/0001-resnet18-input-size.md) · [Base config](../../configs/base.yaml) |

---

## 1. Summary

- Two networks were compared: an ImageNet-pretrained **ResNet-18** and a small CNN trained from scratch (**SmallCNN**). A ResNet-18 trained from scratch serves as a control.
- 20 runs were trained: 18 for the ablation study and 2 learning-rate checks. All used seed 0 and were scored on the **validation** split only.
- The selected model is **ResNet-18, pretrained, augmentation on, 100% of the training data**: validation macro F1 0.9897.
- Pretraining helped most when data was scarce: +8.9 percentage points with 10% of the data, +1.0 with all of it.

## 2. Inputs and outputs

| | Description |
|---|---|
| **Input** | One RGB satellite tile, 64×64 pixels, 10 m per pixel |
| **Network input** | `float32` tensor of shape `(batch, 3, 128, 128)` for ResNet-18 and `(batch, 3, 64, 64)` for SmallCNN, normalized per channel |
| **Network output** | 10 raw scores (logits), one per land-use class |
| **Final output** | 10 probabilities that sum to 1, from `softmax(logits / T)`; the top class; and an "Unsure" label when the top probability is below τ |

## 3. Architectures

| | ResNet-18 | SmallCNN |
|---|---|---|
| Structure | Standard ResNet-18; the 1,000-class layer is replaced by `Linear(512, 10)` | Four Conv 3×3 → BatchNorm → ReLU blocks (32, 64, 128, 256 channels), max pooling after the first three, global average pooling, `Linear(256, 10)` |
| Parameters | 11,181,642 | 1,175,786 |
| Starting weights | ImageNet (`IMAGENET1K_V1`), all layers fine-tuned | Kaiming initialization |
| Input size | 128×128, upsampled from 64×64 | 64×64 |
| Dropout before the last layer | 0.0 | 0.3 |
| Code | [resnet.py](../../src/landlens/models/resnet.py) | [smallcnn.py](../../src/landlens/models/smallcnn.py) |

ResNet-18 was chosen because it is the smallest standard ResNet: it has good public pretrained weights and is fast enough for a CPU web app. SmallCNN shows what a simple network reaches without outside data.

## 4. Training choices

| Choice | Setting | Why |
|---|---|---|
| **Loss** | Cross-entropy, no label smoothing or class weights | Standard for one correct class out of several. The largest class has only 1.5 times the tiles of the smallest, so weights were not needed. Label smoothing would change the confidence values that are calibrated later. |
| **Hidden activation** | ReLU | Part of the pretrained ResNet-18, so it has to stay. Used in SmallCNN too, so the two match. |
| **Output activation** | None in training, softmax for predictions | PyTorch's cross-entropy expects raw scores and applies log-softmax itself. |
| **Normalization layers** | Batch normalization after each convolution | Stabilizes training and is built into ResNet-18. |
| **Input normalization** | Mean [0.3437, 0.3798, 0.4072], std [0.2028, 0.1369, 0.1155] | Computed from the **training split only**, so nothing leaks from validation or test. |
| **Augmentation** | Horizontal flip, vertical flip, 90° turns; training only | A satellite tile has no "up", so these changes keep the label valid. See [Data Preparation, section 7](03-data-preparation.md#7-geometric-data-augmentation). |
| **Optimizer** | AdamW, weight decay 1e-4, betas 0.9 and 0.999 | Works well for fine-tuning without much tuning. |
| **Learning rate** | 3e-4 for ResNet-18, 1e-3 for SmallCNN | Pretrained weights need smaller steps. Each was checked against one lower value (section 6). |
| **Schedule** | Cosine decay per epoch, no warm-up | Large steps early, small steps late, with no extra settings to tune. |
| **Batch size** | 64 | Fits a small GPU. No other size was compared. |
| **Epochs** | At most 30; stop after 5 without improvement | Limits cost and overfitting. |
| **Checkpoint kept** | The epoch with the highest validation macro F1 | The same metric is used to choose between models. |
| **Precision** | Mixed (16-bit and 32-bit) on GPU | Faster, with less memory. |
| **Reproducibility** | Fixed seed, deterministic PyTorch settings | Same setup gives the same data order and starting weights. |

## 5. Ablation study

The study varies three things: the model, augmentation on or off, and 10%, 50% or 100% of the training data. The validation split is the same 4,050 tiles every time.

![Ablation results](../../results/evaluation/ablation.png)

Validation macro F1, one run per cell (seed 0):

| Setup | 10% (1,890 tiles) | 50% (9,450) | 100% (18,900) |
|---|---:|---:|---:|
| **ResNet-18, ImageNet, augmentation on** | 0.9736 | 0.9880 | **0.9897** |
| ResNet-18, ImageNet, augmentation off | 0.9618 | 0.9711 | 0.9806 |
| SmallCNN, augmentation on | 0.8911 | 0.9723 | 0.9805 |
| SmallCNN, augmentation off | 0.8857 | 0.9675 | 0.9775 |
| ResNet-18 from scratch, augmentation on | 0.8846 | 0.9693 | 0.9794 |
| ResNet-18 from scratch, augmentation off | 0.7365 | 0.9273 | 0.9248 |

Gain in macro F1, in percentage points:

| Comparison (augmentation on unless noted) | 10% | 50% | 100% |
|---|---:|---:|---:|
| Pretrained ResNet-18 vs. SmallCNN | +8.3 | +1.6 | +0.9 |
| Pretrained vs. scratch, both ResNet-18 | +8.9 | +1.9 | +1.0 |
| Augmentation on vs. off, pretrained ResNet-18 | +1.2 | +1.7 | +0.9 |
| Augmentation on vs. off, SmallCNN | +0.5 | +0.5 | +0.3 |
| Augmentation on vs. off, ResNet-18 from scratch | +14.8 | +4.2 | +5.5 |

What this shows:

- **Pretraining is worth most when labels are scarce.** The pretrained model with 10% of the data scores 0.974, close to SmallCNN with 50% (0.972).
- **The gain comes from the pretrained weights, not the bigger network.** Without them, ResNet-18 is no better than SmallCNN when augmentation is on.
- **Augmentation helped in all nine comparisons**, most of all for the large network trained from scratch.

Each cell is a single run, so differences of a few tenths of a point may be chance.

### Learning curves

![Learning curves of all ablation runs](../../results/evaluation/learning_curves.png)

Pretrained runs start above 0.89 after one epoch. Several runs without augmentation stopped early because validation macro F1 no longer improved.

## 6. Learning-rate check

With 100% of the data and augmentation on, one lower learning rate was tried per model:

| Model | Default | Lower value |
|---|---:|---:|
| ResNet-18, pretrained | **0.9897** (3e-4) | 0.9875 (1e-4) |
| SmallCNN | **0.9805** (1e-3) | 0.9760 (3e-4) |

The defaults were kept.

## 7. Selected model

The rule was to take the highest validation macro F1. Training took 9.1 minutes on a Kaggle Tesla T4.

![Training of the final model](../../results/evaluation/final_model_training.png)

Training macro F1 reaches 0.999 and validation 0.990, so there is slight overfitting. Validation loss still falls until the end, and the last epoch was the best one.

| Item | Value |
|---|---|
| Checkpoint SHA-256 | `12d4540ae5f87afcdf37d554f4a782a0f91ba496fdd3358fa969bbd459eb5e5a` |
| Validation accuracy / macro F1 | 0.9899 / 0.9897 |

Its test results are in [Evaluation](05-evaluation.md).

## 8. Differences from the Phase 1 plan

| Planned | Done | Effect |
|---|---|---|
| 36 ablation runs with 3 seeds | 12 runs with seed 0 | No mean ± standard deviation; the variation between seeds is unknown |
| 6 control runs (10% and 100%, 3 seeds) | 6 control runs (all three data sizes, augmentation on and off, seed 0) | More settings covered, but only one seed |
| Tuning of learning rate and batch size | One learning-rate check per model | Better settings may exist |

## 9. Files and reproduction

- All 20 runs: [experiments.csv](../../results/evaluation/experiments.csv). Every epoch: [learning_curves.csv](../../results/evaluation/learning_curves.csv).
- TensorBoard logs: [results/tensorboard/](../../results/tensorboard/README.md).

```powershell
# Train with the final model's settings and score it on the validation split (NVIDIA GPU)
uv run python scripts/train.py --config configs/resnet18.yaml -o train.device=cuda -o train.amp=true -o train.early_stopping_patience=5
uv run python scripts/evaluate.py --config configs/resnet18.yaml -o train.device=cuda -o train.amp=true -o train.early_stopping_patience=5

# Redraw the figures from the saved outputs (needs the Kaggle output archives; trains nothing)
uv run python scripts/make_report_figures.py
```
