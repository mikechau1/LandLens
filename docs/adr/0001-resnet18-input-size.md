# ADR 0001: ResNet-18 input resolution

| Field | Value |
|---|---|
| **Status** | Accepted (M3-02); to be re-checked in the M3-06 baselines |
| **Date** | 2026-12-11 |
| **Card** | M3-02: Implement the ResNet-18 transfer-learning model |
| **Evidence** | [`docs/crisp-dm/artifacts/resnet18_input_size_probe.json`](../crisp-dm/artifacts/resnet18_input_size_probe.json), produced by [`scripts/probe_input_size.py`](../../scripts/probe_input_size.py) |

## Context

EuroSAT tiles are 64×64 px. torchvision's ImageNet ResNet-18 was pretrained at 224×224 px and its feature maps are `input / 16` at `layer3`'s output and `input / 32` at `layer4`'s output. Phase 1 (Constraints, "Input resolution") left open whether to classify at native size or upsample. Three things depend on the choice:

1. **Accuracy.** Pretrained filters expect objects at ImageNet scale.
2. **Cost.** Compute grows with the number of pixels, which matters for the 36 ablation runs plus 6 control runs, the tuning grid, and CPU serving.
3. **Grad-CAM resolution.** The `layer4` map is `input / 32` and the `layer3` map is `input / 16`.

## Options measured

Fine-tuning setup:
- Model: `configs/resnet18.yaml` (ImageNet weights, AdamW, lr `3e-4`, cosine schedule, D4 augmentation, `train_stats` normalization).
- Data: the **10%** training subset (1,890 tiles), **5 epochs**, seeds `0` and `1`.
- Scored on the **validation split only** (4,050 tiles); the test split was not touched.
- Tiles are upsampled with bilinear, antialiased resizing from `landlens.data.transforms`.

Latency is the model's forward pass for a single tile on CPU, limited to **2 threads** as a stand-in for the Phase 1 "2 vCPU" serving host. It excludes image decoding and preprocessing, and a cloud vCPU is usually slower than this laptop core, so treat these as lower bounds. The margin to the targets is still large. All runs used torch 2.7.1+cpu on an Intel Core i7-11800H (Windows AMD64).

| Input | Best val macro F1 (seed 0 / 1, mean) | Train s/epoch (CPU, 1,890 tiles, mean of epochs 2–5) | Forward p50 / p95 | Forward+backward p50 / p95 (Grad-CAM proxy) | Grad-CAM map `layer3` / `layer4` |
|---:|---|---:|---:|---:|---:|
| 64 | 0.9430 / 0.9466, **0.9448** | 6.6 | 5.9 / 6.6 ms | 22.6 / 31.9 ms | 4×4 / 2×2 |
| **128** | 0.9681 / 0.9671, **0.9676** | 22.6 | 11.7 / 13.7 ms | 36.0 / 43.4 ms | 8×8 / 4×4 |
| 224 | 0.9688 / 0.9683, **0.9685** | 68.6 | 30.5 / 35.4 ms | 76.8 / 85.4 ms | 14×14 / 7×7 |

Every option is well inside the Phase 1 serving targets: forward p95 ≤ 100 ms, and ≤ 300 ms including Grad-CAM. So latency does not decide the question.

## Decision

**Fine-tune and serve ResNet-18 on tiles bilinearly upsampled to 128×128** (`data.image_size: 128` in `configs/resnet18.yaml`).

- **Accuracy:** 128 px recovers almost all of the gain from upsampling. It scores +2.5 / +2.1 points of macro F1 over native 64 px (seed 0 / 1; +2.3 on average). It trails 224 px by only 0.07 / 0.12 points, too small a gap to separate with two seeds.
- **Cost:** 128 px trains about **3× faster than 224 px**. That keeps the 24 ResNet-18 runs (18 grid cells plus the 6 matched-control runs) and the 9-run tuning grid cheap, including on smaller GPUs such as a 4 GB RTX 3050 Ti laptop.
- **Grad-CAM:** 128 px gives an 8×8 `layer3` map (4×4 at `layer4`). Native 64 px would give only 4×4 (2×2 at `layer4`). M5-03 should start from `layer3`.

`smallcnn` stays at native 64×64. It is designed for that size and already gives an 8×8 Grad-CAM map there. Because the H1a contrast compares `resnet18` against `smallcnn`, **input resolution is one more factor that contrast bundles together** with pretraining, architecture, learning rate and head dropout. The H1b and H3a-ctrl control runs use `resnet18` at 128 px in both arms, so their pretraining comparison stays matched.

## Consequences

- `configs/resnet18.yaml` sets `data.image_size: 128`, so every ResNet-18 run built from it inherits the setting: the grid cells, the `ablation_control` scratch runs (`-o model.pretrained=false`) and tuning runs. `base.yaml` and `smallcnn.yaml` stay at 64.
- **ResNet-18 runs must start from `configs/resnet18.yaml`.** The README already says to pick the architecture through its base file. `base.yaml` (= `Config()`) still defaults to `model.name: resnet18` at `image_size: 64`. A config built from `base.yaml`, or `-o model.name=resnet18` on a SmallCNN config, would therefore silently train ResNet-18 at 64 px. The sweep runner (M4-01) should generate ResNet-18 runs from `resnet18.yaml` only.
- The web app (M6-02) must resize uploads to 64×64 first, matching EuroSAT's ~640 m footprint, and then apply the model's eval transform, which upsamples to 128. The checkpoint metadata (M3-04) has to carry `image_size` so serving can't drift from training.
- Mike's DataLoader benchmark (`docs/crisp-dm/03-data-preparation.md` §10) measured 64 and 224 px only. Throughput at 128 px lies between those two, so loading is not expected to be a bottleneck.

## Limitations

- This is a **short, directional probe**: 10% of the training data, 5 epochs, 2 seeds, on CPU. The full-data baselines in M3-06 should confirm the ordering. Revisit this ADR if 224 px beats 128 px there by more than seed noise.
- Normalization was `train_stats`, which was computed on native 64×64 tiles. Bilinear upsampling slightly smooths pixel values, so the normalized std at 128 px is a little below 1; this is negligible for fine-tuning. The ImageNet-normalization question (Risk R9) is a separate check for M3-06.

## Reproduce

```bash
uv run python scripts/download_data.py
uv run python scripts/probe_input_size.py --sizes 64 128 224 --seeds 0 1 --epochs 5 \
    --train-fraction 0.1 --json-out docs/crisp-dm/artifacts/resnet18_input_size_probe.json
```
