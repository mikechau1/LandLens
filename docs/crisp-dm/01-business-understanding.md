# LandLens — CRISP-DM Phase 1: Business Understanding

| Field | Value |
|---|---|
| **Project** | LandLens: Land-Use Classification from Satellite Imagery |
| **CRISP-DM Phase** | 1 of 6 — Business Understanding |
| **Version** | 1.0 |
| **Date** | 2026-12-11 |
| **Author** | Mike Chau |
| **Status** | Draft for review |
| **Related** | [README](../../README.md) · [CRISP-DM Index](README.md) · [Base Config](../../configs/base.yaml) |

---

## 1. Executive Summary

**LandLens** is an end-to-end machine learning system and public web application that classifies 64×64-pixel Sentinel-2 RGB satellite tiles into 10 land-use and land-cover (LULC) classes, reports calibrated class probabilities with an explicit `"unsure"` abstention flag, and highlights the image regions driving each prediction via Grad-CAM. Alongside the deployed application, the project executes a controlled 36-run ablation study to answer a focused empirical research question: *how much do transfer learning and data augmentation improve land-use classification, and does their value grow when labeled data is scarce?* Success is anchored to published EuroSAT RGB benchmarks (targeting test macro F1 ≥ 0.970 for the fine-tuned ResNet-18 model), strong calibration (post-scaling ECE ≤ 0.02), and responsive CPU inference (p95 ≤ 300 ms with Grad-CAM). The project delivers three working artifacts: (1) a public inference web app, (2) an on-demand cloud retraining and evaluation pipeline, and (3) a reproducible final report with ablation results, metric visualizations, and failure analysis.

---

## 2. Background and Context

Up-to-date land-use and land-cover maps underpin urban planning, agricultural monitoring, environmental reporting, and disaster response. The European Space Agency's Copernicus Sentinel-2 mission makes multispectral satellite imagery freely available globally at 10 m spatial resolution in the visible RGB bands with an approximately 5-day revisit cycle, removing raw imagery acquisition as the primary bottleneck.

In practice, however, **high-quality ground-truth labels remain expensive** to curate because expert photo-interpretation or field verification does not scale easily across new regions or seasons. Understanding how much ImageNet transfer learning and domain-appropriate data augmentation (flips and 90° rotations, reflecting the rotational invariance of nadir overhead imagery) compensate for label scarcity is therefore directly useful to remote-sensing and ML practitioners.

LandLens builds on the **EuroSAT (RGB)** public benchmark (Helber et al., 2019):

- **Source & license:** ESA Sentinel-2 (Copernicus program), curated by Helber et al. (2019); MIT license with free and open Sentinel data.
- **Scale & geometry:** 27,000 labeled 64×64 RGB JPEG tiles at 10 m/pixel (~640 m × 640 m ground footprint) sampled across 34 European countries.
- **Class balance:** 10 classes with 2,000–3,000 tiles per class. Because the dataset has mild class imbalance (e.g., `Pasture` at 2,000 vs. `Forest` at 3,000), **macro F1** is chosen as the primary evaluation metric so smaller classes carry equal weight.

| Class (`torchvision` name) | Display Name | Tile Count | Share |
|---|---|---:|---:|
| `AnnualCrop` | Annual Crop | 3,000 | 11.1% |
| `Forest` | Forest | 3,000 | 11.1% |
| `HerbaceousVegetation` | Herbaceous Vegetation | 3,000 | 11.1% |
| `Highway` | Highway | 2,500 | 9.3% |
| `Industrial` | Industrial | 2,500 | 9.3% |
| `Pasture` | Pasture | 2,000 | 7.4% |
| `PermanentCrop` | Permanent Crop | 2,500 | 9.3% |
| `Residential` | Residential | 3,000 | 11.1% |
| `River` | River | 2,500 | 9.3% |
| `SeaLake` | Sea/Lake | 3,000 | 11.1% |
| **Total** | | **27,000** | **100.0%** |

---

## 3. Problem Statement

Given a single 64×64 RGB Sentinel-2 satellite tile, predict its land-use class among 10 categories while outputting calibrated class probabilities, a spatial visual explanation (Grad-CAM), and a principled abstention (`"unsure"`) flag when confidence is low. Simultaneously, rigorously quantify the individual and combined contributions of ImageNet transfer learning and geometric data augmentation across varying labeled dataset sizes (10%, 50%, and 100% of training data).

---

## 4. Intended Users

| User Persona | Core Need | How LandLens Helps |
|---|---|---|
| **Students & educators** (remote sensing / ML) | Hands-on examples of CNN classification, calibration, and explainability on real satellite data | Interactive tile classifier with sample tiles, full 10-class probability bars, and Grad-CAM overlays |
| **Urban, regional & environmental planners** | Rapid exploratory screening of land-use categories over small areas of interest | Fast web upload returning class, confidence, visual attribution, and an `"unsure"` triage signal |
| **Agricultural & NGO analysts** | Distinguishing cropland, pasture, forest, and water while spotting ambiguous mixed-use tiles | Clear probability distributions and `"unsure"` flags that surface borderline tiles for human review |
| **ML practitioners** | Empirical guidance on whether to fine-tune pretrained backbones or train compact CNNs from scratch when labels are scarce | Controlled 36-run ablation study across 10%/50%/100% label budgets with reproducible configs and TensorBoard logs |

---

## 5. Use Cases

| ID | Use Case | Actor | Input | Output | Success Condition |
|---|---|---|---|---|---|
| **UC-1** | Classify an uploaded satellite tile | Web user | One RGB image tile (uploaded or selected from sample gallery) | Predicted class, all 10 calibrated probabilities, `"unsure"` flag | Returns valid prediction within end-to-end latency budget (≤ 1.5 s) |
| **UC-2** | Inspect visual evidence for trust | Analyst / student | Classified tile in web UI | Grad-CAM heatmap overlay with opacity toggle | Heatmap highlights semantically relevant land features and changes under weight randomization sanity check |
| **UC-3** | Triage uncertain tiles to human review | Planner / analyst | Batch or individual unfamiliar / mixed-use tiles | `"unsure"` badge when calibrated max probability < τ | Flagged tiles catch errors at ≥ 5× the error rate of confident tiles while keeping in-distribution flag rate ≤ 10% |
| **UC-4** | Trigger on-demand cloud retraining | Maintainer / researcher | Workflow inputs (config, model, data fraction, epochs) | Versioned checkpoint, evaluation report, gated promotion to production | Pipeline completes end-to-end and only promotes models passing the evaluation gate |
| **UC-5** | Select a modeling strategy under label scarcity | ML practitioner / reader | Final report & ablation curves | Effect sizes (mean ± std, bootstrap CIs) for transfer learning and augmentation at 10%/50%/100% | Report provides an unambiguous, evidence-backed answer to H1–H3 |

---

## 6. Research Question and Hypotheses

### Research Question

> **RQ:** How much do transfer learning and data augmentation improve land-use classification, and does their value grow when labeled data is scarce?

### Evaluation & Selection Protocol (Zero Test-Set Leakage)

- A **cell** is one combination of `(model, augmentation, train_fraction)`.
- **Strict split separation:**
  - All model/configuration selection, hyperparameter tuning (learning rate × batch size), post-hoc temperature scaling, and `"unsure"` threshold ($\tau$) selection are performed **strictly on the validation split** (`4,050` tiles).
  - All modeling, tuning, and calibration choices are **frozen before touching the held-out test split** (`4,050` tiles).
  - The held-out test split is evaluated **once** at the end for final unbiased reporting of (a) the pre-specified ablation contrasts below across the frozen ablation checkpoints and (b) the final tuned and calibrated model. Test-set scores never feed back into configuration selection or tuning.
- Every hypothesis contrast uses **held-out test-set macro F1** and is **paired** by random seed (`0, 1, 2`) and all other experimental factors.

### Testable Hypotheses

Because the primary 36-run grid compares an ImageNet-pretrained `resnet18` (default LR `3e-4`) against a compact `smallcnn` trained from scratch (default LR `1e-3`), that grid bundles pretraining with backbone capacity and learning rate. To preserve both the proposal's practical comparison and clean causal attribution, H1 and H3a are evaluated with an explicit **matched pretraining-isolation control**:

- **H1a (Primary practical contrast — 36-run grid):** Fine-tuning an ImageNet-pretrained `resnet18` outperforms a compact `smallcnn` trained from scratch.
  - Effect size: $\Delta_{1a} = \text{F1}(\text{resnet18, pretrained}) - \text{F1}(\text{smallcnn, scratch})$ across 18 paired runs (`augmentation × train_fraction × seed`).
  - *Internal-validity note:* $\Delta_{1a}$ measures the combined gain of adopting an ImageNet-pretrained ResNet-18 over a compact from-scratch CNN (pretraining + architecture + learning rate + head dropout, `0.3` for `smallcnn` vs. `0.0` for `resnet18` + input resolution, native `64×64` for `smallcnn` vs. upsampled `128×128` for `resnet18`; see [ADR 0001](../adr/0001-resnet18-input-size.md)).
- **H1b (Isolated transfer-learning control — 6 control runs):** Under a **matched `resnet18` architecture and identical training protocol/hyperparameters**, ImageNet pretraining outperforms random initialization (`pretrained: false`, logged under `experiment: ablation_control` with `_tag-scratch` so run paths never collide).
  - Effect size: $\Delta_{1b} = \text{F1}(\text{resnet18, pretrained}) - \text{F1}(\text{resnet18, scratch})$ paired across 3 seeds at `10%` and `100%` training data (`aug-on`).
  - Null hypotheses: $H_{0,1a}: \Delta_{1a} \le 0$ and $H_{0,1b}: \Delta_{1b} \le 0$.
- **H2 (Data augmentation gain — 36-run grid):** Enabling random horizontal flips, vertical flips, and 90° rotations improves classification over unaugmented training.
  - Effect size: $\Delta_2 = \text{F1}(\text{aug-on}) - \text{F1}(\text{aug-off})$ across 18 paired runs (`model × train_fraction × seed`).
  - Null hypothesis: $H_{0,2}: \Delta_2 \le 0$.
- **H3 (Scarcity interaction):** Both transfer-learning and data-augmentation gains grow when labeled data is scarce (`10%` vs. `100%` of training data).
  - **H3a-grid (Practical grid transfer-learning scarcity):** $\Delta_{1a}(10\%) - \Delta_{1a}(100\%) > 0$, with null $H_{0,3a\text{-grid}}: \Delta_{1a}(10\%) - \Delta_{1a}(100\%) \le 0$.
  - **H3a-ctrl (Matched pretraining-control scarcity):** $\Delta_{1b}(10\%) - \Delta_{1b}(100\%) > 0$, with null $H_{0,3a\text{-ctrl}}: \Delta_{1b}(10\%) - \Delta_{1b}(100\%) \le 0$.
  - **H3b (Augmentation scarcity):** $\Delta_2(10\%) - \Delta_2(100\%) > 0$, with null $H_{0,3b}: \Delta_2(10\%) - \Delta_2(100\%) \le 0$.

### Decision Rule, Paired Bootstrap & Uncertainty Caveats

- **Paired bootstrap over shared test tile IDs:** For each of the 6 pre-specified contrasts (`H1a`, `H1b`, `H2`, `H3a-grid`, `H3a-ctrl`, `H3b`), generate $B = 10{,}000$ bootstrap replicates by sampling the **same** $N = 4{,}050$ test tile IDs with replacement across every run contributing to that contrast. In each replicate, compute the paired macro F1 difference for each seed ($0, 1, 2$) and average across the 3 seeds to obtain a 95% percentile CI.
- **Decision rule:**
  - Each individual contrast (`H1a`, `H1b`, `H2`, `H3a-grid`, `H3a-ctrl`, `H3b`) is **supported** if its mean paired gain $\Delta \ge 1.0$ percentage point ($0.010$ macro F1) **and** its 95% paired bootstrap CI excludes $0$.
  - **H3a** (isolated transfer-learning scarcity) is supported only when **both** `H3a-grid` and `H3a-ctrl` pass; if only `H3a-grid` passes, the scarcity gain is attributed to combined backbone/LR + pretraining rather than isolated pretraining.
  - Overall **H3** is reported as *fully supported* if both H3a and H3b pass, and *partially supported* if only one passes.
- **Seed-variance & multiplicity caveats:**
  - The paired bootstrap CI above is **conditional on the 3 fixed training seeds** and captures test-set sampling uncertainty only — not training-seed stochasticity. We therefore report **seed-level mean ± std and min–max range** across the 3 seeds alongside every bootstrap CI so seed-to-seed variance is transparent.
  - Because $n = 3$ seeds is small and 6 contrasts (`H1a`, `H1b`, `H2`, `H3a-grid`, `H3a-ctrl`, `H3b`) are evaluated, results are framed as **exploratory effect-size estimates with uncertainty intervals**, supplemented by Holm–Bonferroni adjusted one-sided paired bootstrap p-values computed across all 6 contrasts.

---

## 7. Experimental Design Summary

| Factor | Levels | Count |
|---|---|---:|
| Model architecture | `smallcnn` (from scratch), `resnet18` (ImageNet-pretrained, fine-tuned) | 2 |
| Data augmentation | `on` (random hflip, vflip, 90° rot), `off` | 2 |
| Training data fraction | `10%` (1,890), `50%` (9,450), `100%` (18,900) | 3 |
| Random seed | `0`, `1`, `2` | 3 |
| **Total ablation runs** | $2 \times 2 \times 3 \times 3$ | **36** |

- **Fixed stratified split:** 70% train / 15% validation / 15% test (`18,900 / 4,050 / 4,050` tiles), stratified by class using `split_seed = 42`. The test split is held out untouched until all model selection, tuning, and calibration choices are frozen.
- **Matched pretraining control:** 6 additional runs (`resnet18`, `pretrained: false`, `aug-on`, `10%` and `100%`, seeds `0, 1, 2`, matched hyperparameters) logged under `experiment: ablation_control` with `_tag-scratch` to isolate pretraining from architecture and learning rate for H1b and H3a.
- **Nested training subsets:** The 10%, 50%, and 100% subsets are stratified subsets of the training split only and nested (`10% ⊂ 50% ⊂ 100%`) so fractions are directly comparable.
- **Logging & naming:** Every run is defined by a YAML config, seeded deterministically, and logged to TensorBoard under `runs/<experiment>/{model}_aug-{on|off}_frac-{pct}_seed-{n}[_tag-{tag}]/`.
- **Hyperparameter tuning (validation-only):** Select the winning setup from **validation** macro F1 across the ablation runs, then run a focused grid over learning rate (`{1e-4, 3e-4, 1e-3}`) × batch size (`{32, 64, 128}`), selecting strictly by **validation** macro F1 before freezing the final model and running the one-time test evaluation.

---

## 8. Success Criteria

### 8.1 Published EuroSAT RGB Baselines (Helber et al., 2019)

In **Table III** of Helber et al. (2019; arXiv:1709.00029, IEEE JSTARS, DOI `10.1109/JSTARS.2019.2918242`, evaluated on EuroSAT RGB with an 80/20 train/test split and ILSVRC-2012 pretrained CNNs):

- **ResNet-50 (RGB, 80/20 split, Table III):** **98.57%** overall classification accuracy.
- **GoogLeNet (RGB, 80/20 split, Table III):** **98.18%** overall classification accuracy.

The paper also evaluates shallower/traditional baselines and lower train/test split ratios (relevant context for H3), showing that pretrained deep CNNs substantially outperform shallow models on EuroSAT.

**Methodological differences vs. LandLens:** Helber et al. report overall accuracy on an 80% training split using larger backbones (ResNet-50, GoogLeNet). LandLens sets **0.970 macro F1** as a *project target* informed by those published accuracy benchmarks — not directly equivalent to accuracy — while accounting for our 70/15/15 split, lighter backbones (`resnet18`, `smallcnn`) suited to fast CPU inference, and equal per-class weighting under macro F1.

### 8.2 Model Performance Targets (Held-Out Test Set, Mean over 3 Seeds)

| Configuration | Primary Target (Macro F1) | Stretch Target |
|---|---:|---:|
| `resnet18` pretrained, `aug-on`, `100%` | ≥ 0.970 | ≥ 0.980 |
| `smallcnn` from scratch, `aug-on`, `100%` | ≥ 0.900 | ≥ 0.930 |
| `resnet18` pretrained, `aug-on`, `10%` | ≥ 0.930 | ≥ 0.950 |
| Worst-performing class recall (best model) | ≥ 0.900 | ≥ 0.950 |

### 8.3 Calibration and `"Unsure"` Abstention Flag

- **Expected Calibration Error (ECE):** Computed over 15 equal-width confidence bins using top-label predicted probability.
  - Raw (uncalibrated) best model: **ECE ≤ 0.05**.
  - After temperature scaling (fitted strictly on validation logits): **ECE ≤ 0.02** on the test set.
- **`"Unsure"` flag:** Triggered when the maximum calibrated softmax probability falls below a threshold $\tau$ chosen from the validation risk–coverage curve. Targets on the EuroSAT test set:
  - In-distribution flag rate: **≤ 10%**.
  - Accuracy on non-flagged (confident) predictions: **≥ 99%**.
  - Error enrichment: error rate among flagged tiles **≥ 5×** the error rate among non-flagged tiles.

### 8.4 Web Application & Serving Targets

Measured on CPU-only serving hardware (2 vCPU host, 64×64 RGB tile input):

- Preprocessing + forward pass + softmax latency: **p50 ≤ 50 ms**, **p95 ≤ 100 ms**.
- Full inference including Grad-CAM heatmap generation: **p95 ≤ 300 ms**.
- End-to-end HTTP / page response latency: **≤ 1.5 s**.
- Container cold start (model load to `/health` ready): **≤ 30 s**.
- Model artifact size: **≤ 50 MB** (ResNet-18 fp32 weights are ~45 MB).
- Steady-state serving memory footprint: **≤ 1 GB**.

### 8.5 Engineering, Process & Reproducibility Targets

- All 36 ablation runs logged to TensorBoard with saved `config.yaml` and `meta.json` provenance.
- Re-running any configuration on the same hardware reproduces test macro F1 within **±0.3 percentage points**.
- Continuous integration (lint, formatting, pre-commit hygiene, CPU unit tests with ≥ 80% package coverage) green on `main`.
- One completed CRISP-DM document for each of the 6 phases.
- Failure analysis covers the top-5 most confused class pairs (with Grad-CAM galleries) and ~30 external Google Maps screenshots of known locations.

---

## 9. Scope

### In Scope

- Single-label 10-class classification of 64×64 RGB Sentinel-2 tiles (EuroSAT RGB).
- Controlled 36-run ablation across two model families (`smallcnn`, `resnet18`), augmentation on/off, and 10%/50%/100% training data fractions, followed by LR × batch-size tuning.
- Post-hoc calibration (temperature scaling), `"unsure"` abstention threshold, and Grad-CAM visual explanations.
- Out-of-distribution failure analysis on ~30 Google Maps screenshots.
- Public containerized web app with CI/CD, on-demand cloud retraining pipeline with evaluation gate, and final written report.

### Out of Scope

- Multispectral (13-band) Sentinel-2 input beyond RGB.
- Pixel-level semantic segmentation, object detection, or multi-label tile classification.
- Multi-temporal change detection or real-time ingestion of live Copernicus scenes.
- Global geographic generalization outside Europe (acknowledged as a dataset limitation).
- Operational, safety-critical, or regulatory land-survey decision making.

---

## 10. Constraints

- **Compute:** Local development uses a single NVIDIA GeForce RTX 2070 (8 GB VRAM); GitHub Actions CI runs CPU-only Linux (`ubuntu-latest`). The 36-run ablation is budgeted at ≤ 3 GPU-hours total (to be benchmarked during M3 sanity checks).
- **Time & budget:** Individual student project targeting free or low-cost web hosting and on-demand cloud GPU tiers with strict runtime/budget guardrails.
- **Input resolution:** Native EuroSAT tiles are 64×64 px, whereas torchvision's ImageNet ResNet-18 was pretrained at 224×224 px. M3-02 decided to fine-tune and serve `resnet18` on tiles bilinearly upsampled to `128×128` (`smallcnn` stays at native `64×64`), based on measured accuracy, CPU latency, training cost, and Grad-CAM resolution; see [ADR 0001](../adr/0001-resnet18-input-size.md).
- **Data & licensing:** EuroSAT is MIT-licensed; outputs using Sentinel-2 imagery must include Copernicus attribution (*"Contains modified Copernicus Sentinel data"*). For the external OOD check (M5-05), Google Maps / Google Earth Additional Terms restrict copying, downloading, and derivative use unless covered by Google's permissions or applicable law; before collecting or publishing any screenshots in M5-05, verify compliance with Google's permission guidelines (or substitute openly licensed non-EuroSAT imagery such as non-European Sentinel-2 tiles, USGS NAIP, or OpenAerialMap under public-domain / CC-BY terms if figures will be published).

---

## 11. Assumptions

- EuroSAT ground-truth labels are sufficiently accurate to serve as a reliable benchmark (small label noise is accepted).
- The stratified 15% test split represents the EuroSAT European Sentinel-2 distribution, not arbitrary global aerial or commercial satellite imagery.
- Using publicly distributed ImageNet-1K pretrained weights from `torchvision` is permitted for both research experiments and the deployed demo.

---

## 12. Risks and Mitigations

| ID | Risk | Likelihood | Impact | Mitigation | Phase |
|---|---|---:|---:|---|---|
| **R1** | Upstream EuroSAT download mirror is slow or unavailable | Medium | High | Pin `torchvision`, verify checksum/counts in `download_data.py`, cache dataset in cloud storage, document Hugging Face fallback mirror | M2, M7 |
| **R2** | Domain shift on Google Maps screenshots (sub-meter resolution, different sensor/color processing) degrades accuracy | High | Medium | Crop screenshots to ~640 m × 640 m before resampling to 64×64 (~10 m/px), report OOD metrics separately, verify `"unsure"` flag catches shift | M5 |
| **R3** | Visually similar class pairs (`AnnualCrop` ↔ `PermanentCrop`, `Pasture` ↔ `HerbaceousVegetation`, `Highway` ↔ `River`) drive most errors | High | Medium | Track per-class precision/recall, rank top-5 confused pairs, inspect Grad-CAM overlays, document RGB-only limits | M2, M5 |
| **R4** | Spatial autocorrelation or near-duplicate tiles across splits inflate test metrics (EuroSAT RGB omits coordinates for spatial splitting) | Medium | Medium | Check for near-duplicates in EDA, explicitly state geographic leakage caveat in the report, include external Google Maps evaluation | M2, M5, M8 |
| **R5** | Severe overfitting in the 10% training-data cells (~1,890 tiles) | High | Medium | Early stopping on validation macro F1, weight decay, dropout for `smallcnn`, and controlled augmentation ablation | M3, M4 |
| **R6** | Residual CUDA non-determinism (e.g. `adaptive_avg_pool2d_backward`) causes run-to-run drift | Medium | Low | Global `set_seed()` with deterministic flags (`warn_only=True`), 3 seeds per cell, report mean ± std | M1, M4 |
| **R7** | Deep neural networks produce overconfident softmax probabilities on wrong or OOD tiles | High | High | Fit temperature scaling on validation logits, monitor ECE, calibrate `"unsure"` threshold $\tau$ on validation risk–coverage curve | M5, M6 |
| **R8** | Compute or schedule overrun during 36-run ablation | Low | Medium | Validate pipeline with `configs/smoke.yaml` and M3-06 sanity checks first; support resumable sweeps; prioritize 100% and 10% cells first | M3, M4 |
| **R9** | Normalization mismatch between EuroSAT train stats and ImageNet stats for pretrained ResNet-18 | Medium | Low | Expose `data.normalization` (`train_stats` vs. `imagenet`) in config and verify impact during M3 baseline checks | M2, M3 |
| **R10** | Free-tier hosting memory, image size, or cold-start limits | Medium | High | Use ResNet-18 (~45 MB), CPU-only PyTorch wheels in Docker, optional ONNX export, measure latency and memory before launch | M6 |

---

## 13. Deliverables and Phase Map

### CRISP-DM to Milestone Mapping

| CRISP-DM Phase | Project Milestones | Phase Document |
|---|---|---|
| 1. Business Understanding | M1 (Setup & Business Understanding) | `docs/crisp-dm/01-business-understanding.md` |
| 2. Data Understanding | M2-01 to M2-03 (Download & EDA) | `docs/crisp-dm/02-data-understanding.md` |
| 3. Data Preparation | M2-04 to M2-08 (Splits, Subsets, Transforms, Loaders) | `docs/crisp-dm/03-data-preparation.md` |
| 4. Modeling | M3 (Foundations) & M4 (36-Run Ablation, Tuning, Final Model) | `docs/crisp-dm/04-modeling.md` |
| 5. Evaluation | M5 (Test Evaluation, Calibration, Grad-CAM, Failure Analysis) | `docs/crisp-dm/05-evaluation.md` |
| 6. Deployment | M6 (Web App), M7 (Cloud Retraining Pipeline), M8 (Report & v1.0) | `docs/crisp-dm/06-deployment.md` |

### Core Deliverables

| Deliverable | Description | Primary Acceptance Criterion |
|---|---|---|
| **Public Web App** (M6) | Containerized inference API + UI deployed via CD | Public HTTPS URL returning class, 10 calibrated probabilities, Grad-CAM overlay, and `"unsure"` flag within latency targets |
| **Cloud Retraining Pipeline** (M7) | On-demand GitHub Actions trigger → GPU training → test evaluation gate → model promotion | End-to-end verified run producing versioned artifacts and promoting only models that pass the gate |
| **Final Report** (M8) | Written PDF report backed by reproducible figure scripts | Complete 36-run ablation table/curves answering RQ (H1–H3), calibration analysis, Grad-CAM gallery, and EuroSAT + Google Maps failure analysis |

---

## 14. Glossary

- **Ablation study:** Systematic experiment removing or toggling individual factors (model family, augmentation, data fraction) to isolate each factor's causal effect on performance.
- **Expected Calibration Error (ECE):** Weighted average absolute difference between predicted confidence and empirical accuracy across confidence bins (15 equal-width bins in LandLens).
- **Grad-CAM:** Gradient-weighted Class Activation Mapping; uses target-class gradients flowing into a convolutional feature map to produce a coarse spatial heatmap of influential image regions.
- **Macro F1:** Unweighted arithmetic mean of per-class F1 scores across all 10 classes, weighting minority classes (e.g., `Pasture`) equally with majority classes.
- **Stratified split:** Partitioning a dataset into train/validation/test subsets while preserving the exact class proportions of the full dataset in every split.
- **Temperature scaling:** Single-parameter post-hoc calibration method dividing logits by a learned scalar $T > 0$ fitted on validation NLL without changing top-1 class predictions.
- **Transfer learning:** Initializing a model with weights pretrained on a large source dataset (ImageNet-1K) and fine-tuning them on the target domain (EuroSAT Sentinel-2 tiles).

---

## 15. References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), 12(7), 2217–2226. DOI: `10.1109/JSTARS.2019.2918242`. arXiv:1709.00029.
2. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2018). *Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE International Geoscience and Remote Sensing Symposium (IGARSS 2018), pp. 204–207.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR 2016), pp. 770–778.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* Proceedings of the 34th International Conference on Machine Learning (ICML 2017), PMLR 70, pp. 1321–1330.
5. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* Proceedings of the IEEE International Conference on Computer Vision (ICCV 2017), pp. 618–626.
6. Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide.* SPSS Inc.
7. European Space Agency / European Union Copernicus Programme. *Legal Notice on the Use of Copernicus Sentinel Data and Service Information* (free, full, and open data policy).
