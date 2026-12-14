# LandLens — CRISP-DM Phase 3: Data Preparation

| Field | Value |
|---|---|
| **Project** | LandLens: Land-Use Classification from Satellite Imagery |
| **CRISP-DM Phase** | 3 of 6 — Data Preparation |
| **Version** | 1.0 |
| **Date** | 2026-12-11 |
| **Author** | Mike Chau |
| **Status** | Draft for review |
| **Related** | [README](../../README.md) · [CRISP-DM Index](README.md) · [Business Understanding](01-business-understanding.md) · [Splits Spec](../../splits/README.md) · [Base Config](../../configs/base.yaml) |

---

## 1. Executive Summary

This document specifies the **CRISP-DM Phase 3 (Data Preparation)** pipeline for **LandLens** (milestones M2-04 through M2-08), transforming 27,000 raw 64×64-pixel Sentinel-2 RGB JPEG tiles from **EuroSAT RGB** (Helber et al., 2019) into deterministic, normalized PyTorch mini-batches with disjoint sample IDs and strict train-only normalization. Every downstream artifact—the 36-run ablation study, the 6 matched pretraining control runs, validation-only hyperparameter tuning, post-hoc temperature scaling, and the M6 production web application—depends on this contract.

Key locked preparation artifacts and guarantees:

- **Canonical Manifest & Ordered-Path Fingerprint:** OS-independent Unicode NFC + POSIX `(class_name, filename)` codepoint ordering over `data/eurosat/2750/<Class>/<Class>_<id>.jpg`, summarized by `manifest_sha256 = 11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2` (with per-tile content integrity checked via `manifest.csv` by `scripts/download_data.py --verify-only`).
- **Stratified 70/15/15 Split & Nested Subsets:** Generated via torch-free `sha256-rank-v1` with `split_seed = 42` and committed in [splits/eurosat_70_15_15.json](../../splits/eurosat_70_15_15.json) (`210.0 KB`), partitioning the dataset into **18,900** train, **4,050** validation, and **4,050** held-out test tiles alongside nested training subsets (**10%** = `1,890`, **50%** = `9,450`, **100%** = `18,900`; verified strict nesting `10% ⊂ 50% ⊂ 100%` on EuroSAT).
- **Train-Only Channel Normalization Bound to Split Membership:** Exact integer `uint8` pixel accumulation over the 100% training split only (`18,900` images, `77,414,400` pixels/channel), committed in [splits/eurosat_train_stats.json](../../splits/eurosat_train_stats.json) (`mean = [0.3437, 0.3798, 0.4072]`, `std = [0.2028, 0.1369, 0.1155]`, `train_indices_sha256 = 7d2109f864650cef7bc134e41cf2ba90694cb1ac3f585fc5f03e754d96b532dd`), with `data.normalization: imagenet` exposed for controlled R9 comparison.
- **Domain-Faithful Geometric Augmentation & Deterministic Loading:** Exact $D_4$ dihedral symmetries (`hflip`, `vflip`, `RandomRot90`) on `uint8` training tensors only, deterministic `torchvision.transforms.v2` evaluation transforms, and Windows `spawn`-safe `DataLoader` construction with opt-in `include_test=False` and per-loader RNG isolation.

---

## 2. End-to-End Data Preparation Pipeline

```mermaid
flowchart LR
    raw["Raw EuroSAT RGB JPEGs (27,000 tiles, 64x64)"]
    manifest["Canonical Manifest (scan_manifest + manifest_sha256)"]
    splits["Stratified 70/15/15 and Nested Subsets (seed=42)"]
    stats["Train-Only RGB Stats (18,900 train tiles)"]
    ds["EuroSATDataset (PIL RGB decode, spawn-safe)"]
    train_tf["Train Transform v2 (ToImage, D4 uint8 Aug, Opt. Resize, Float32, Normalize)"]
    eval_tf["Eval Transform v2 (ToImage, Opt. Resize, Float32, Normalize)"]
    loaders["build_dataloaders (train shuffled, val, opt-in test)"]

    raw --> manifest
    manifest --> splits
    splits -->|"train indices only (18,900)"| stats
    raw --> ds
    splits -->|"train_subset(frac), val, opt-in test"| ds
    stats -->|"train_stats (or imagenet)"| train_tf
    stats -->|"train_stats (or imagenet)"| eval_tf
    ds --> train_tf
    ds --> eval_tf
    train_tf --> loaders
    eval_tf --> loaders
```

### Stage-by-Stage Pipeline Summary

| Stage | Module / Script | Input | Output / Artifact | Dtype & Shape | Determinism & Leakage Policy |
|---|---|---|---|---|---|
| **1. Acquisition & Integrity Verification** | [download_data.py](../../scripts/download_data.py), [eurosat.py](../../src/landlens/data/eurosat.py) | Upstream archive (`torchvision`, Zenodo, DFKI, or `--archive`) | `data/eurosat/2750/<Class>/*.jpg` + `data/eurosat/manifest.csv` | JPEG RGB, `64×64` | Verifies 27,000 non-corrupt RGB 64×64 tiles, exact class counts, and `torchvision` sample order parity |
| **2. Canonical Manifest Scan** | [splits.py](../../src/landlens/data/splits.py) (`scan_manifest`) | `data/eurosat/2750` | `Manifest(classes, paths, labels)` + `manifest_sha256` | UTF-8 NFC POSIX paths | Torch-free; OS-independent Unicode codepoint sort; rejects casefold collisions and extra subdirectories |
| **3. Stratified Split & Nested Subsets** | [create_splits.py](../../scripts/create_splits.py), [splits.py](../../src/landlens/data/splits.py) | `Manifest`, `split_seed = 42`, `ratios = (0.70, 0.15, 0.15)` | [splits/eurosat_70_15_15.json](../../splits/eurosat_70_15_15.json) (`210.0 KB`) | Canonical JSON (LF) | `sha256-rank-v1` (independent `"split"` and `"subset"` hash streams); immutable held-out test policy |
| **4. Train-Only Channel Statistics** | [compute_stats.py](../../scripts/compute_stats.py), [stats.py](../../src/landlens/data/stats.py) | `Manifest`, `SplitSpec`, train JPEGs only (`18,900`) | [splits/eurosat_train_stats.json](../../splits/eurosat_train_stats.json) (`< 1 KB`) | `uint8` → exact Python `int` sums → `float64` `mean`/`std` | Calls `spec.verify_manifest(manifest)` first; opens **only** `splits["train"]` files; bound to `manifest_sha256`, `train_indices_sha256`, and `split_seed` |
| **5. Dataset Indexing & Decoding** | [dataset.py](../../src/landlens/data/dataset.py) (`EuroSATDataset`) | `image_dir`, `Sample(relpath, label, disk_relpath)` tuples | `(float32 torch.Tensor, int)` samples (transformed or `[0, 1]` default) | `float32`, `(3, S, S)` | Context-managed `PIL.Image.open`; preserves raw on-disk filenames (`disk_relpath`); top-level picklable class for Windows `spawn` workers |
| **6. Train / Eval Transforms** | [transforms.py](../../src/landlens/data/transforms.py) (`build_transforms`) | `PIL.Image RGB`, `DataConfig`, `AugmentationConfig`, `NormalizationStats` | Normalized `torch.Tensor` | `float32`, `(3, S, S)` (`S = 64` or `224`) | $D_4$ augmentation strictly on `uint8` train tensors (`RandomRot90` preserves `tv_tensors.Image`); `build_eval_transform` takes no `AugmentationConfig` |
| **7. Batching & Worker Scheduling** | [loaders.py](../../src/landlens/data/loaders.py) (`build_dataloaders`), [seed.py](../../src/landlens/seed.py) | `Config`, `SplitSpec`, `NormalizationStats` | `DataLoaders(train, val, test, ...)` | `float32`, `(B, 3, S, S)` + `int64` `(B,)` | Per-loader `seeded_loader_kwargs(cfg.seed)`; `test=None` unless `include_test=True`; `spawn` workers; portable `provenance()` |

---

## 3. Raw Input Contract & Canonical Manifest

### Directory Layout & Verification

Raw EuroSAT RGB tiles are stored under `data/eurosat/2750/<Class>/<Class>_<id>.jpg` (resolved by `landlens.data.eurosat.image_dir(root)` and `landlens.data.splits.default_image_dir(data_root)`). The `data/` directory is gitignored; every environment materializes it via [scripts/download_data.py](../../scripts/download_data.py), which enforces:

1. Exact presence of all 10 class subdirectories and zero unexpected files or nested subdirectories.
2. Full PIL decode (`img.verify()` followed by `img.load()`) confirming every tile is a non-corrupt `RGB` JPEG of exact size `64×64`.
3. Exact per-class counts matching [src/landlens/data/class_names.json](../../src/landlens/data/class_names.json) (`total = 27,000`).
4. Exact ordering parity with `torchvision.datasets.EuroSAT` (`order_matches_torchvision == True`) and emission of `data/eurosat/manifest.csv` (`index, relpath, label, class_name, sha256, width, height, mode`).

### Canonical Class Metadata (`class_names.json`)

Class names, human-readable display names, and expected tile counts are version-controlled in [src/landlens/data/class_names.json](../../src/landlens/data/class_names.json) (`schema_version: 1`) and loaded into a frozen `ClassInfo` singleton (`CLASS_INFO`, `CLASS_NAMES`, `CLASS_TO_IDX`) by `landlens.data.eurosat.load_class_info()`. The loader enforces that `class_names` is unique and strictly sorted in ascending lexicographical order so label indices `0..9` match both `torchvision.datasets.EuroSAT` and `scan_manifest()`.

### OS-Independent Canonical Manifest (`scan_manifest`)

To ensure that split indices mean the exact same image across Linux (case-sensitive ext4), macOS (APFS / NFD filenames), and Windows (case-insensitive NTFS, `\` separators), `landlens.data.splits.scan_manifest()` builds a torch-free `Manifest(classes, paths, labels)`:

- **Hidden & OS artifact filtering:** Ignores hidden dotfiles (`.` prefix), `Thumbs.db`, and files whose suffix is not in the allowed extension tuple (`(".jpg",)`). Rejects unexpected subdirectories inside class folders and empty class folders.
- **Unicode NFC & POSIX normalization:** Normalizes both class names and filenames via `unicodedata.normalize("NFC", ...)` for canonical sorting, hashing, and portable sample IDs (`Manifest.paths`), while retaining raw on-disk relative filenames (`Manifest.disk_paths`) so decomposed Unicode filenames remain readable on form-sensitive filesystems.
- **Casefold collision guard:** Rejects any two class folders or relative paths whose `.casefold()` keys collide, preventing silent overwrites or ordering drift across case-sensitive vs. case-insensitive filesystems.
- **Plain codepoint sort:** Sorts class directories by NFC class name and files within each class by NFC filename (plain Unicode codepoint order `(class_name, filename)`), independent of system locale (`LC_COLLATE`).
- **Cryptographic manifest binding:** Computes `manifest_sha256 = SHA-256("\n".join(paths) + "\n")` over UTF-8 bytes. For the committed EuroSAT RGB dataset:

```text
manifest_sha256 = 11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2
```

### Canonical Class-to-Index Mapping

| Label Index | Class Name (`class_names.json`) | Display Name | Tile Count | Dataset Share | Canonical Index Range |
|---:|---|---|---:|---:|---|
| `0` | `AnnualCrop` | Annual Crop | 3,000 | 11.1% | `0..2999` |
| `1` | `Forest` | Forest | 3,000 | 11.1% | `3000..5999` |
| `2` | `HerbaceousVegetation` | Herbaceous Vegetation | 3,000 | 11.1% | `6000..8999` |
| `3` | `Highway` | Highway | 2,500 | 9.3% | `9000..11499` |
| `4` | `Industrial` | Industrial Buildings | 2,500 | 9.3% | `11500..13999` |
| `5` | `Pasture` | Pasture | 2,000 | 7.4% | `14000..15999` |
| `6` | `PermanentCrop` | Permanent Crop | 2,500 | 9.3% | `16000..18499` |
| `7` | `Residential` | Residential Buildings | 3,000 | 11.1% | `18500..21499` |
| `8` | `River` | River | 2,500 | 9.3% | `21500..23999` |
| `9` | `SeaLake` | Sea & Lake | 3,000 | 11.1% | `24000..26999` |
| | **Total** | | **27,000** | **100.0%** | **`0..26999`** |

---

## 4. Stratified 70/15/15 Train / Validation / Test Split

### Deterministic `sha256-rank-v1` Algorithm

Rather than relying on `sklearn.model_selection.train_test_split`, `numpy.random`, or `torch.Generator`—whose internal shuffling streams can vary across library versions—LandLens implements `sha256-rank-v1` in [src/landlens/data/splits.py](../../src/landlens/data/splits.py) using only Python's standard library (`hashlib`, `fractions`, `unicodedata`):

1. **Exact Per-Class Allocation (`allocate_counts`):** Converts `data.split_ratios = (0.70, 0.15, 0.15)` via exact `Fraction(r).limit_denominator(10**6)`, verifies `sum == 1`, and allocates per-class counts using **largest-remainder rounding** with deterministic tie-breaking in split order (`train -> val -> test`). Any zero-count bucket raises `SplitError`.
2. **Per-Class SHA-256 Ranking (`stratified_split`):** With `split_seed = 42` (`data.split_seed` in [configs/base.yaml](../../configs/base.yaml)), ranks each class's manifest indices independently by the 32-byte digest `SHA-256(f"split\0{split_seed}\0{path}")` (UTF-8 encoded), where `path` is the tile's canonical NFC POSIX relative path.
3. **Deterministic Slicing & Canonical Ordering:** Slices the ranked class indices into `[:n_train]`, `[n_train : n_train + n_val]`, and `[n_train + n_val :]`, merges across classes, and sorts each split's integer index tuple in strictly ascending order.

### Per-Class Stratified Split Counts

Every EuroSAT RGB class count (`2,000`, `2,500`, `3,000`) is an exact multiple of `20`, so `(0.70, 0.15, 0.15)` allocates integers with **zero remainder** across all 10 classes:

| Class | Total | Train (70%) | Validation (15%) | Test (15%) |
|---|---:|---:|---:|---:|
| `AnnualCrop` | 3,000 | 2,100 | 450 | 450 |
| `Forest` | 3,000 | 2,100 | 450 | 450 |
| `HerbaceousVegetation` | 3,000 | 2,100 | 450 | 450 |
| `Highway` | 2,500 | 1,750 | 375 | 375 |
| `Industrial` | 2,500 | 1,750 | 375 | 375 |
| `Pasture` | 2,000 | 1,400 | 300 | 300 |
| `PermanentCrop` | 2,500 | 1,750 | 375 | 375 |
| `Residential` | 3,000 | 2,100 | 450 | 450 |
| `River` | 2,500 | 1,750 | 375 | 375 |
| `SeaLake` | 3,000 | 2,100 | 450 | 450 |
| **Total** | **27,000** | **18,900** | **4,050** | **4,050** |

### Committed Split Specification (`splits/eurosat_70_15_15.json`)

The split and nested subsets are persisted in [splits/eurosat_70_15_15.json](../../splits/eurosat_70_15_15.json) as canonical UTF-8 JSON with LF line endings, 2-space top-level indentation, and compact single-line integer arrays (**210.0 KB**, `215,052` bytes). Schema fields (`schema_version: 1`):

| Field | Committed Value / Type | Role |
|---|---|---|
| `schema_version` | `1` | Forward-compatibility guard checked on load |
| `method` | `"sha256-rank-v1"` | Identifies exact deterministic ranking algorithm |
| `dataset` | `"eurosat_rgb"` | Verified against `cfg.data.dataset` via `SplitSpec.check_config()` |
| `split_seed` | `42` | Global split seed shared by all runs (distinct from run `seed ∈ {0, 1, 2}`) |
| `ratios` | `[0.7, 0.15, 0.15]` | Verified against `cfg.data.split_ratios` within `1e-9` |
| `classes` | 10-element sorted list | Canonical `CLASS_NAMES` verified against `Manifest.classes` |
| `class_counts` | `[3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000]` | Enables $O(\log C)$ `label_of(index)` lookup and stratification checks |
| `manifest_sha256` | `"11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2"` | Binds the split file to the exact on-disk file inventory |
| `num_samples` | `27000` | Must equal `sum(class_counts)` and exhaustive union of `splits` |
| `policy` | `"test split is reserved for one-time final evaluation; never used for training, tuning, calibration or threshold selection"` | Self-documenting governance invariant |
| `splits` | `{"train": [...], "val": [...], "test": [...]}` | Strictly ascending, pairwise-disjoint manifest index arrays (`18,900 / 4,050 / 4,050`) |
| `subsets` | `{"10": [...], "50": [...]}` | Strictly nested training subset index arrays (`1,890 / 9,450`); `100%` is implicit as `splits["train"]` |

### Immutability & Held-Out Test Policy

Once committed, [splits/eurosat_70_15_15.json](../../splits/eurosat_70_15_15.json) is **immutable** for the lifetime of the project. Every call to `load_split_spec()` automatically runs `SplitSpec.validate()` (checking index bounds, strict monotonicity, pairwise disjointness, exhaustive coverage of `0..26999`, exact per-class stratification, and subset nesting). Reproducibility against raw tiles is verified byte-for-byte via `scripts/create_splits.py --check`.

> [!IMPORTANT]
> **Held-Out Test Policy:** The `4,050`-tile `test` split is reserved strictly for **one-time final evaluation** after all model architectures, hyperparameters, temperature scaling ($T$), and `"unsure"` abstention threshold ($\tau$) decisions are frozen on the `4,050`-tile `val` split.

---

## 5. Nested 10% / 50% / 100% Training Subsets

### Independent `"subset"` Hash Stream & Exact Sizing

To evaluate label scarcity (Research Question & Hypothesis H3 in [01-business-understanding.md](01-business-understanding.md)) cleanly across `train_fraction ∈ {0.1, 0.5, 1.0}`, `landlens.data.splits.nested_subsets()` constructs stratified training subsets directly from `splits["train"]` (never touching `val` or `test`):

1. **Decoupled Hash Stream:** Within each class's `train` indices, samples are ranked by an **independent** SHA-256 stream using purpose `"subset"`: `SHA-256(f"subset\0{split_seed}\0{path}")` (UTF-8 encoded). Decoupling `"subset"` from `"split"` ensures subset membership is statistically independent of each sample's rank relative to the `train`/`val` cut boundary.
2. **Exact Round-Half-Up Sizing (`subset_count`):** For class training size $n$ and integer percentage $p \in [1, 100]$, exact rational arithmetic computes:
   $$\text{subset\_count}(n, p) = \max\!\left(1,\ \left\lfloor \frac{n \cdot p}{100} + \frac{1}{2} \right\rfloor\right) = \max\!\left(1,\ \text{int}\!\left(\text{Fraction}(n \cdot p, 100) + \text{Fraction}(1, 2)\right)\right)$$
   This formula is monotonically non-decreasing in $p$.
3. **Strict Prefix Nesting (`10% ⊂ 50% ⊂ 100%`):** For each requested percentage, taking the prefix `ranked[:k]` guarantees by construction that every tile in the `10%` subset is contained in the `50%` subset, and every tile in `50%` is contained in full `train` (`100%`). To keep the committed JSON compact, `"100"` is not duplicated under `"subsets"`; `SplitSpec.train_subset(1.0)` returns `splits["train"]` directly.

### Per-Class Nested Training Subset Counts

For EuroSAT RGB (`n_train ∈ {1,400, 1,750, 2,100}`), both `10%` and `50%` divide with zero remainder:

| Class | Train 10% | Train 50% | Train 100% (70% Split) | Share of Train |
|---|---:|---:|---:|---:|
| `AnnualCrop` | 210 | 1,050 | 2,100 | 11.1% |
| `Forest` | 210 | 1,050 | 2,100 | 11.1% |
| `HerbaceousVegetation` | 210 | 1,050 | 2,100 | 11.1% |
| `Highway` | 175 | 875 | 1,750 | 9.3% |
| `Industrial` | 175 | 875 | 1,750 | 9.3% |
| `Pasture` | 140 | 700 | 1,400 | 7.4% |
| `PermanentCrop` | 175 | 875 | 1,750 | 9.3% |
| `Residential` | 210 | 1,050 | 2,100 | 11.1% |
| `River` | 175 | 875 | 1,750 | 9.3% |
| `SeaLake` | 210 | 1,050 | 2,100 | 11.1% |
| **Total** | **1,890** | **9,450** | **18,900** | **100.0%** |

### Design Decision: Fixed by `split_seed = 42` vs. Resampled per Run Seed

An important experimental design choice is whether the `10%` (`1,890`) and `50%` (`9,450`) subsets should be **fixed once by `data.split_seed = 42`** across all runs, or **resampled independently for each run seed** (`seed ∈ {0, 1, 2}`). LandLens fixes the subsets by `split_seed = 42` (as also documented in [splits/README.md](../../splits/README.md)):

| Criterion | Fixed Nested Subsets (`split_seed = 42`) — **Chosen** | Resampled per Run Seed (`seed ∈ {0, 1, 2}`) |
|---|---|---|
| **Causal attribution in paired contrasts (H1–H3)** | Models (`resnet18` vs. `smallcnn`, `aug-on` vs. `aug-off`) train on the **exact same tiles** and evaluate on the exact same test tiles; zero subset-draw confounding | Different models/aug cells can still be paired by seed, but any single seed's gain partly reflects whether that draw happened to be easy or hard |
| **Variance decomposition** | Seed-level `mean ± std` cleanly isolates **training stochasticity** (weight init, batch order, random $D_4$ augmentation) | Conflates optimization variance with labeled-pool sampling variance across only $n = 3$ seeds |
| **Monotonicity & paired bootstrap compatibility** | Strict nesting `10% ⊂ 50% ⊂ 100%` ensures moving from 10% to 50% or 100% strictly adds labeled tiles; directly compatible with $B = 10{,}000$ paired bootstrap over shared test IDs | Requires storing 3× subset manifests and complicates direct tile-level error comparison across fractions |
| **Documented limitation** | Empirical 10%/50% performance is **conditional on one stratified draw** (`1,890` / `9,450` tiles) and does not average over repeated independent draws from the training pool | Averages over 3 draws, though $n = 3$ is still too small for a reliable draw-variance estimate |

Because stratification enforces exact class balance and even the `10%` pool contains 140–210 tiles per class, draw-to-draw variance is modest; nevertheless, this single-draw conditioning assumption is disclosed alongside seed-variance caveats in Phase 5 and the final report.

---

## 6. Channel Normalization (`train_stats` vs. `imagenet`)

### Exact Integer `uint8` Accumulation on the Training Split Only

Channel normalization statistics are computed by [src/landlens/data/stats.py](../../src/landlens/data/stats.py) (completely torch-free and splits-free) via [scripts/compute_stats.py](../../scripts/compute_stats.py):

- **Strict train-only scope & split-membership binding:** `compute_train_stats()` calls `spec.verify_manifest(manifest)` before opening any image, opens **only** the `18,900` paths indexed by `spec.indices("train")`, and records `train_indices_sha256` (the SHA-256 digest of the sorted full training indices). Validation (`4,050`) and test (`4,050`) files are never touched.
- **Zero floating-point accumulation drift:** Each tile is decoded to a `(64, 64, 3)` `uint8` array via `load_rgb_uint8()`. Per-channel pixel sums $S_{1,c} = \sum_i x_{i,c}$ and sums of squares $S_{2,c} = \sum_i x_{i,c}^2$ are accumulated in exact arbitrary-precision Python `int`s on the native `0..255` integer scale across $N = 18{,}900 \times 64 \times 64 = 77{,}414{,}400$ pixels per channel.
- **Exact rational derivation (`ddof = 0`):** Final `[0, 1]` statistics are computed via `fractions.Fraction`:
  $$\mu_c = \frac{S_{1,c}}{255\,N}, \qquad \sigma_c = \sqrt{\frac{N\,S_{2,c} - S_{1,c}^2}{(255\,N)^2}}$$
- **Load-time integrity checks:** `load_stats()` asserts `schema_version == 1`, `computed_on == "train"`, `channel_order == ["R", "G", "B"]`, `pixel_scale == "uint8 / 255"`, `ddof == 0`, `pixels_per_channel == num_images * image_size^2`, `uint8` moment bounds ($0 \le S_{1,c} \le 255 N$, $0 \le S_{2,c} \le 255 S_{1,c}$, $N S_{2,c} \ge S_{1,c}^2$), agreement between stored `mean`/`std` and exact sums within `1e-12`, strictly positive `std`, and exact match against `expected_manifest_sha256`, `expected_train_indices_sha256`, `expected_split_seed`, and `expected_num_images` (enforced by `build_datasets()` so an alternate split over the same manifest can never silently reuse seed-42 statistics).

### Committed EuroSAT Train Statistics vs. ImageNet Statistics

All values below are taken verbatim from [splits/eurosat_train_stats.json](../../splits/eurosat_train_stats.json) (`num_images = 18,900`, `image_size = 64`, `pixels_per_channel = 77,414,400`, `manifest_sha256 = 11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2`, `train_indices_sha256 = 7d2109f864650cef7bc134e41cf2ba90694cb1ac3f585fc5f03e754d96b532dd`) and `IMAGENET_MEAN` / `IMAGENET_STD` in [src/landlens/data/transforms.py](../../src/landlens/data/transforms.py):

| Channel | Exact `sum` (`uint8`) | Exact `sum_sq` (`uint8`) | `train_stats` Mean (full / 4 d.p.) | `train_stats` Std (full / 4 d.p.) | `imagenet` Mean | `imagenet` Std |
|---|---:|---:|---:|---:|---:|---:|
| **R** | `6,784,889,505` | `801,615,246,913` | `0.3437010404205085` (**`0.3437`**) | `0.20276557916355015` (**`0.2028`**) | `0.4850` | `0.2290` |
| **G** | `7,496,896,607` | `820,363,176,669` | `0.3797690679932274` (**`0.3798`**) | `0.1369090808706383` (**`0.1369`**) | `0.4560` | `0.2240` |
| **B** | `8,039,172,747` | `902,042,110,477` | `0.4072390619225121` (**`0.4072`**) | `0.11554590511978291` (**`0.1155`**) | `0.4060` | `0.2250` |

**Domain observation:** Compared to natural photographs in ImageNet, European Sentinel-2 RGB tiles exhibit substantially lower mean red (`0.3437` vs. `0.4850`) and green (`0.3798` vs. `0.4560`) intensity—reflecting widespread vegetation and water absorption—and roughly half the standard deviation in the blue channel (`0.1155` vs. `0.2250`) due to uniform atmospheric Rayleigh scattering.

### Key Normalization Design Decisions

1. **Using 100% train pool stats across `10%`, `50%`, and `100%` fractions:** Every training fraction normalizes inputs with the same [splits/eurosat_train_stats.json](../../splits/eurosat_train_stats.json) constants computed on the 18,900-tile `train` split. Recomputing separate means/stds per fraction would confound `train_fraction` with input-scale shift across ablation cells. Because `val` and `test` are strictly excluded, evaluation leakage remains zero (the minor transductive assumption on unlabeled training-pool moments is documented in Section 12).
2. **Configurable `train_stats` vs. `imagenet` (Risk R9):** [configs/base.yaml](../../configs/base.yaml) defaults to `data.normalization: train_stats`, while `resolve_normalization()` also supports `data.normalization: imagenet`. Per Risk **R9** in [01-business-understanding.md](01-business-understanding.md), M3 baseline checks will verify whether ImageNet-pretrained `resnet18` converges better with `imagenet` vs. `train_stats` before locking the ablation sweep config.
3. **Native 64×64 computation vs. resized inputs:** Statistics are computed once on native `64×64` tiles (`image_size: 64`). If M3-02 selects upsampled `data.image_size: 224`, bilinear interpolation preserves channel means closely while modestly smoothing high-frequency pixel variance; keeping a single native statistics artifact ensures normalization does not silently drift with resolution experiments.
4. **Checkpoint & M6 serving handoff:** `NormalizationStats.to_dict()` serializes `{"source": ..., "mean": [...], "std": [...]}` for inclusion in saved model checkpoints and `meta.json`. The M6 inference service loads these exact parameters directly from the promoted checkpoint artifact, eliminating train/serve preprocessing skew.

---

## 7. Geometric Data Augmentation

### Remote-Sensing Domain Rationale & Dihedral Group $D_4$

Sentinel-2 imagery is captured at near-nadir (~vertical overhead) geometry. Unlike ground-level natural photographs—where gravity fixes an "up" direction so vertical flips produce unrealistic scenes—overhead land-use classes (`Forest`, `AnnualCrop`, `Highway`, `River`, `Residential`, etc.) are **invariant to compass orientation and mirror reflection**.

LandLens encodes this exact physical symmetry using the **dihedral group $D_4$** (the 8 rigid symmetries of a square: 4 rotations by $0^\circ, 90^\circ, 180^\circ, 270^\circ$ × 2 reflection parities), composed in [src/landlens/data/transforms.py](../../src/landlens/data/transforms.py) from three independent primitives:

- `v2.RandomHorizontalFlip(p=0.5)`
- `v2.RandomVerticalFlip(p=0.5)`
- `RandomRot90()` — a picklable top-level `torch.nn.Module` sampling $k \sim \text{Uniform}\{0, 1, 2, 3\}$ via `torch.randint(0, 4, (1,))` and applying `torch.rot90(img, k, dims=(-2, -1))` (returning `img` directly when $k = 0$).

Although these three operations produce $2 \times 2 \times 4 = 16$ raw flag combinations, the group homomorphism maps exactly 2 combinations onto each of the 8 elements of $D_4$, yielding an **exact uniform distribution ($1/8$ each)** over all 8 symmetries (verified statistically in [tests/test_transforms.py](../../tests/test_transforms.py)).

![The eight augmented versions of three training tiles](figures/03-augmentation-examples.png)

### `uint8` Exactness & Excluded Augmentations

- **Lossless `uint8` execution:** All three $D_4$ transforms execute on `(3, 64, 64)` `uint8` `tv_tensors.Image` tensors immediately after `v2.ToImage()`, **before** optional bilinear `v2.Resize` and `v2.ToDtype(torch.float32, scale=True)`. Every $D_4$ operation is a pure pixel permutation—introducing zero interpolation blur, zero border padding, and zero floating-point rounding error.
- **Excluded transforms:** Photometric jitter (brightness/contrast/hue shifts) is intentionally omitted because subtle RGB reflectance differences separate confusable vegetation and water classes (`AnnualCrop` ↔ `PermanentCrop`, `Pasture` ↔ `HerbaceousVegetation`, `River` ↔ `SeaLake`). Arbitrary-angle rotations and random resized crops are omitted to avoid padding artifacts and ground-footprint scale distortion on small `64×64` tiles.
- **Configurability & strict train-only isolation:** Controlled via `AugmentationConfig` (`augmentation.enabled`, `hflip`, `vflip`, `rot90`, all `true` by default in [configs/base.yaml](../../configs/base.yaml)). Setting `augmentation.enabled: false` removes all stochastic ops so `build_train_transform` produces bit-identical outputs to `build_eval_transform` across seeds. Conversely, `build_eval_transform` does not accept an `AugmentationConfig` argument at all, making evaluation-time augmentation structurally impossible.

---

## 8. Train vs. Evaluation Transform Pipelines

Both pipelines are constructed via `torchvision.transforms.v2` in [src/landlens/data/transforms.py](../../src/landlens/data/transforms.py) (`build_train_transform`, `build_eval_transform`, and the convenience wrapper `build_transforms`). Let $S = \text{data.image\_size}$ (`64` by default; e.g., `224` when upsampling).

| Step | Operation | Train Pipeline (`build_train_transform`) | Eval Pipeline (`build_eval_transform`) | Output Dtype | Output Shape | Stochastic? |
|---:|---|---|---|---|---|---|
| **1** | `v2.ToImage()` | Always applied | Always applied | `uint8` (`tv_tensors.Image`) | `(3, 64, 64)` | No |
| **2** | `v2.RandomHorizontalFlip(p=0.5)` | Included iff `aug.enabled and aug.hflip` | **Never included** | `uint8` | `(3, 64, 64)` | Yes (torch RNG) |
| **3** | `v2.RandomVerticalFlip(p=0.5)` | Included iff `aug.enabled and aug.vflip` | **Never included** | `uint8` | `(3, 64, 64)` | Yes (torch RNG) |
| **4** | `RandomRot90()` | Included iff `aug.enabled and aug.rot90` | **Never included** | `uint8` | `(3, 64, 64)` | Yes (`torch.randint`) |
| **5** | `v2.Resize((S, S), BILINEAR, antialias=True)` | Included **only when `S != 64`** | Included **only when `S != 64`** | `uint8` | `(3, S, S)` | No |
| **6** | `v2.ToDtype(torch.float32, scale=True)` | Always applied (`uint8 / 255.0`) | Always applied (`uint8 / 255.0`) | `float32` in `[0.0, 1.0]` | `(3, S, S)` | No |
| **7** | `v2.Normalize(mean=list(norm.mean), std=list(norm.std))` | Always applied (`(x - mean) / std`) | Always applied (`(x - mean) / std`) | `float32` | `(3, S, S)` | No |

At native `data.image_size: 64` (`EUROSAT_NATIVE_SIZE`), Step 5 is omitted entirely rather than inserting a no-op resize, keeping both native throughput and numerical exactness optimal.

---

## 9. Dataset, DataLoader Factory & Reproducibility

### `EuroSATDataset` and `build_dataloaders` Architecture

The runtime data loading layer (implemented in `src/landlens/data/dataset.py` and `src/landlens/data/loaders.py`) binds the split specification, normalization stats, and transform pipelines into a single validated entry point:

- **`EuroSATDataset(image_dir, samples, transform=None, *, check_files=True)`:**
  - Stores only picklable primitives (`Path`, tuple of `(relpath, label)` pairs, and a picklable `v2.Compose` transform)—required for Windows `spawn` worker processes.
  - Validates upfront that referenced image files exist on disk when `check_files=True`.
  - Decodes each tile inside a context manager (`with Image.open(path) as img: img = img.convert("RGB")`), preventing open file-descriptor accumulation across multi-epoch training.
- **`build_dataloaders(cfg, *, include_test=False, device=None, eval_batch_size=None, split_path=None, stats_path=None, check_files=True) -> DataLoaders`:**
  - Loads `SplitSpec`, checks compatibility with `cfg.data` (`check_config`) and the on-disk `Manifest` (`verify_manifest`), resolves `NormalizationStats` (binding `expected_manifest_sha256`), and builds `(train_transform, eval_transform)`.
  - Selects `spec.train_subset(cfg.data.train_fraction)` for `train` and full `spec.indices("val")` (`4,050`) for `val`.
  - Returns a structured `DataLoaders(train, val, test, class_names, normalization, split_path, manifest_sha256)` bundle.
  - **Opt-in held-out test loader:** `DataLoaders.test` is `None` unless the caller explicitly passes `include_test=True`. Routine training, ablation, tuning, and calibration code paths cannot inadvertently consume the held-out test split.

### Loader Configuration & Platform Ergonomics

| Setting | `train` Loader | `val` Loader | `test` Loader (`include_test=True`) | Rationale |
|---|---|---|---|---|
| **Sample set** | `spec.train_subset(cfg.data.train_fraction)` | `spec.indices("val")` (`4,050`) | `spec.indices("test")` (`4,050`) | Subsetting applies strictly to training data |
| **Transform** | `build_train_transform(...)` | `build_eval_transform(...)` | `build_eval_transform(...)` | Zero augmentation during validation or testing |
| **Shuffle** | `True` (seeded CPU `Generator`) | `False` | `False` | Deterministic sample order for eval metrics & paired bootstrap |
| **Batch size** | `cfg.train.batch_size` | `eval_batch_size or cfg.train.batch_size` | `eval_batch_size or cfg.train.batch_size` | Allows larger eval batches when memory permits |
| **`drop_last`** | `len(ds) > 1 and len(ds) % batch_size == 1` | `False` | `False` | Guards `BatchNorm2d` against single-sample trailing train batches without discarding multi-sample remainders or any eval tiles |
| **`worker_init_fn` & `generator`** | Dedicated `seeded_loader_kwargs(cfg.seed)` | Dedicated `seeded_loader_kwargs(cfg.seed)` | Dedicated `seeded_loader_kwargs(cfg.seed)` | Isolates per-loader RNG state so val iteration never perturbs training RNG |
| **`multiprocessing_context`** | `"spawn"` (when `num_workers > 0`) | `"spawn"` (when `num_workers > 0`) | `"spawn"` (when `num_workers > 0`) | Identical worker start semantics across Windows and Linux |
| **`persistent_workers`** | `True` (when `num_workers > 0`) | `True` (when `num_workers > 0`) | `False` | Eliminates per-epoch Windows `spawn` overhead on repeated epochs while shutting down single-pass test workers cleanly |
| **`pin_memory`** | `True` only on CUDA device | `True` only on CUDA device | `True` only on CUDA device | Accelerates host-to-GPU transfers without CPU-only warnings or wasted pinned RAM |

### Seeding & Explicit Scope of Determinism Guarantees

Global seeding in [src/landlens/seed.py](../../src/landlens/seed.py) (`set_seed(seed, deterministic=True)`) configures:

- Python `random.seed(seed)`, `os.environ["PYTHONHASHSEED"] = str(seed)` (inherited by `spawn` workers), NumPy `np.random.seed(seed)`, and PyTorch `torch.manual_seed(seed)` / `torch.cuda.manual_seed_all(seed)`.
- Deterministic CUDA/cuDNN flags: `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `cudnn.deterministic = True`, `cudnn.benchmark = False`, and `torch.use_deterministic_algorithms(True, warn_only=True)`.
- Per-worker seeding via `seed_worker(worker_id)`, deriving each worker's NumPy and Python `random` seeds from `torch.initial_seed() % 2**32`.

**What is guaranteed vs. caveated:**

- **Bit-exact reproducibility:** Given an identical `(config, seed, num_workers, PyTorch/OS build)`, dataset indexing, shuffle order, $D_4$ augmentation draws, and CPU batch tensors are bit-for-bit identical across runs (verified for `build_dataloaders` in [tests/test_loaders.py](../../tests/test_loaders.py) `test_determinism_same_seed_and_spawn_workers` and for core seeding in [tests/test_determinism.py](../../tests/test_determinism.py)). Note: keeping `persistent_workers=True` on both `train` and `val` keeps `2 × num_workers` spawned Python processes resident (~2–4 GB host RAM on Windows at `num_workers = 4`).
- **Worker-count sensitivity:** Changing `data.num_workers` (e.g., `0` vs. `4`) changes the per-worker RNG stream partitioning and therefore alters the exact augmentation/batch sequence (even though each fixed `num_workers` setting is internally reproducible).
- **Residual CUDA non-determinism (Risk R6):** Because `warn_only=True` is enabled so ResNet ops lacking deterministic CUDA backward kernels (notably `adaptive_avg_pool2d_backward_cuda`) can still execute, GPU training runs may exhibit minor floating-point drift. LandLens bounds this empirically via the ±0.3 percentage point macro F1 reproducibility target and 3-seed replication (`seed ∈ {0, 1, 2}`).

---

## 10. DataLoader Throughput Verification

### Benchmark Protocol

DataLoader throughput is verified using [src/landlens/data/benchmark.py](../../src/landlens/data/benchmark.py) and [scripts/benchmark_dataloader.py](../../scripts/benchmark_dataloader.py) against the full local EuroSAT RGB training split (`18,900` tiles) on the local development workstation (NVIDIA GeForce RTX 2070 8 GB, Windows AMD64):

- **Sweep grid:** `num_workers ∈ {0, 2, 4, 6}` × `image_size ∈ {64, 224}` with training augmentation enabled (`hflip`, `vflip`, `rot90`), `batch_size = 64`, `pin_memory = True` (CUDA), and `persistent_workers = True` when `num_workers > 0`.
- **Prefetch-draining warm-up & multi-repeat measurement:** Uses `--warmup-batches auto` (`num_workers × prefetch_factor + 1`, i.e., `1 / 5 / 9 / 13` batches for `0 / 2 / 4 / 6` workers) to drain the entire prefetch queue before timing `250` steady-state batches (`16,000` images, 85% of an epoch) across `3` repeats, reporting the **median** throughput. Timing stops immediately after CUDA synchronization of the final measured batch (excluding iterator teardown) and includes host-to-device transfer (`non_blocking=True`).
- **Reference model baseline:** Compared in isolation against synthetic `torchvision.models.resnet18(weights=None)` forward + backward + SGD steps at `batch_size = 64` (20 steps after 5 warm-up steps, without `deterministic=True`; actual training uses AdamW + `deterministic=True`, and end-to-end GPU utilization will be verified in M3). Machine-readable results are committed in [docs/crisp-dm/artifacts/dataloader_benchmark.json](artifacts/dataloader_benchmark.json).

### Measured Throughput Results (Median of 3 Repeats)

Measured on `cuda` (**NVIDIA GeForce RTX 2070** 8 GB, Windows AMD64) via `uv run python scripts/benchmark_dataloader.py --data-root data --workers 0 2 4 6 --image-sizes 64 224 --max-batches 250 --warmup-batches auto --repeats 3 --json-out docs/crisp-dm/artifacts/dataloader_benchmark.json`:

| `image_size` | `num_workers` | Warm-up Batches | Median Loader Throughput (img/s) | Derived Batch Latency (ms/batch) | ResNet-18 Train Ref. (img/s) | Headroom Ratio (Loader / Train) | Assessment (1.5× Compute-Bound Bar) |
|---:|---:|---:|---:|---:|---:|---:|---|
| `64` | `0` | `1` | `751.4` | `85.2` | `3,519.8` | `0.21×` | Single-process I/O bound |
| `64` | `2` | `5` | `1,599.6` | `40.0` | `3,519.8` | `0.45×` | Below 1.5× (Windows NTFS JPEG I/O bound) |
| `64` | `4` | `9` | `2,253.0` | `28.4` | `3,519.8` | `0.64×` | I/O plateau (~8.4 s/epoch; budget safe) |
| `64` | `6` | `13` | `2,247.0` | `28.5` | `3,519.8` | `0.64×` | Plateaued at 4 workers |
| `224` | `0` | `1` | `334.1` | `191.5` | `390.6` | `0.86×` | Single-process CPU resize bound |
| `224` | `2` | `5` | `596.2` | `107.3` | `390.6` | `1.53×` | **Pass (≥ 1.5×)** |
| `224` | `4` | `9` | `807.6` | `79.2` | `390.6` | `2.07×` | **Pass (≥ 1.5×)** |
| `224` | `6` | `13` | `1,668.9` | `38.3` | `390.6` | `4.27×` | **Pass (≥ 1.5×)** |

**Conclusion & M3 Handoff:**
- At **`224×224`**, the default `data.num_workers = 4` achieves **2.07×** isolated headroom (`807.6 img/s` vs. `390.6 img/s`, clearing the ≥ 1.5× bar; `num_workers = 6` reaches **4.27×**), confirming `224×224` training is strictly GPU-compute-bound.
- At native **`64×64`**, throughput scales cleanly from `751.4` (`0` workers) to **`2,253.0 img/s`** (`4` workers, **3.00×** speedup) and plateaus at `6` workers (`2,247.0 img/s`) due to Windows NTFS overhead opening thousands of small JPEGs—reaching **0.64×** of ResNet-18's very fast `3,519.8 img/s` synthetic step rate. Practically, `2,253 img/s` still processes a full `18,900`-tile training epoch in **~8.4 s** (~4.2 min for 30 epochs, keeping the entire 36-run ablation sweep well within the 3 GPU-hour budget). If M3-02 selects native `64×64` and wants higher GPU utilization, an optional ~220 MB in-memory `uint8` tensor cache (with `num_workers = 0`) eliminates disk I/O completely.

---

## 11. Data Leakage Safeguards & Verification Checklist

| Safeguard | Risk Mitigated | Enforcement Mechanism (Code / Artifact) | Automated Verification |
|---|---|---|---|
| **Train-only channel statistics bound to split membership** | Normalization leakage from `val`/`test` or reusing seed-42 stats on another split | `compute_train_stats()` verifies manifest first and opens only `spec.indices("train")`; `load_stats()` + `build_datasets()` require matching `computed_on == "train"`, `manifest_sha256`, `train_indices_sha256`, `split_seed`, and `num_images` | [tests/test_stats.py](../../tests/test_stats.py), [tests/test_loaders.py](../../tests/test_loaders.py); `scripts/compute_stats.py --check` |
| **Opt-in held-out test split** | Accidental tuning, early stopping, or calibration on `test` | `build_dataloaders(..., include_test=False)` returns `test=None` by default; `policy` embedded in [splits/eurosat_70_15_15.json](../../splits/eurosat_70_15_15.json) | [tests/test_loaders.py](../../tests/test_loaders.py); [tests/test_splits.py](../../tests/test_splits.py) |
| **Disjoint, exhaustive, stratified splits** | Sample overlap across splits or class-ratio drift | `sha256-rank-v1` + automatic `SplitSpec.validate()` + `MappingProxyType` immutability on every load | [tests/test_splits.py](../../tests/test_splits.py) (`test_validate_rejects_every_corrupted_invariant`, `test_committed_eurosat_split_invariants`) |
| **Nested train-only subsets** | `val`/`test` bleed into subsets or non-nested fractions | Independent `"subset"` hash stream over `train` only; `SplitSpec.validate()` enforces `subset ⊆ train` and monotone nesting (`10% ⊂ 50% ⊂ 100%` on EuroSAT) | [tests/test_subsets.py](../../tests/test_subsets.py) (`test_nested_subsets_exact_counts_strict_nesting_and_disjoint_from_val_test`, `test_committed_eurosat_subset_invariants`) |
| **Ordered-path fingerprint & per-tile content verification** | Silent index misalignment or undetected file tampering | `scan_manifest()` NFC + codepoint sort + casefold check + `manifest_sha256`; per-tile SHA-256 content hashes verified via `scripts/download_data.py --verify-only` | [tests/test_eurosat.py](../../tests/test_eurosat.py), [tests/test_splits.py](../../tests/test_splits.py), [tests/test_create_splits_script.py](../../tests/test_create_splits_script.py), [tests/test_compute_stats_script.py](../../tests/test_compute_stats_script.py) |
| **Zero evaluation augmentation / subsetting** | Corrupted or stochastic validation/test metrics | `build_eval_transform()` accepts no `AugmentationConfig`; `val`/`test` always bind full `4,050`-tile splits | [tests/test_transforms.py](../../tests/test_transforms.py) (`test_eval_transform_deterministic_no_random_and_exact_formula`) |
| **Per-loader RNG isolation** | Validation passes perturbing training shuffle/aug RNG | Separate `seeded_loader_kwargs(cfg.seed)` per loader + `seed_worker` | [tests/test_seed.py](../../tests/test_seed.py), [tests/test_determinism.py](../../tests/test_determinism.py), [tests/test_loaders.py](../../tests/test_loaders.py) |
| **Fixture-only CPU CI** | CI flakiness or accidental reliance on untracked local files | Synthetic `tmp_path` fixtures & [synthetic.py](../../src/landlens/data/synthetic.py); raw-data tests gated by `@pytest.mark.data` | Full CPU `pytest` suite in GitHub Actions CI |
| **Documentation-to-artifact consistency** | Stale stats/counts/benchmarks in CRISP-DM Phase 3 documentation | Automated assertions cross-checking this doc against committed split, stats, and benchmark JSONs | [tests/test_data_prep_doc.py](../../tests/test_data_prep_doc.py) |
| **Spatial autocorrelation & near-duplicates (Risk R4)** | Inflated in-distribution test metrics from similar/neighboring tiles | EuroSAT RGB omits geolocation metadata (spatial blocking impossible); Phase 2 EDA (`docs/crisp-dm/02-data-understanding.md`) found `0` exact duplicates and `4` non-flat `SeaLake` near-duplicate groups (`12` tiles total), of which `2` groups (`5` tiles) span splits yielding **`1` validation tile** and **`1` test tile** with a direct confirmed match in `train` | Documented caveat in [01-business-understanding.md](01-business-understanding.md) (R4) and `docs/crisp-dm/02-data-understanding.md`; probed via external OOD tiles in M5-05 |

---

## 12. Limitations & Open Trade-offs

1. **No geographic / spatial split & localized `SeaLake` near-duplicates (Risk R4):** EuroSAT RGB distributes tiles without geographic coordinates or scene IDs, preventing true spatial blocking. Phase 2's near-duplicate audit (`docs/crisp-dm/02-data-understanding.md`) found `0` exact pixel duplicates and `4` non-flat `SeaLake` near-duplicate groups (`12` tiles total), with `2` groups (`5` tiles) spanning splits and producing **`1` validation tile** and **`1` test tile** with a direct confirmed near-duplicate match in `train`. Retaining all 27,000 tiles preserves comparability with Helber et al. (2019), while this caveat and the external OOD evaluation (M5-05) explicitly bound geographic generalization claims.
2. **Conditioning on one 10% / 50% nested subset draw:** Fixing subsets by `split_seed = 42` eliminates draw noise from paired ablation contrasts and cleanly separates training stochasticity, at the expense of conditioning `10%` and `50%` metrics on a single stratified draw rather than averaging across multiple subsamples.
3. **Shared 100% train normalization stats across fractions:** Reusing `splits/eurosat_train_stats.json` (computed on `18,900` train tiles) for `10%` and `50%` runs avoids confounding `train_fraction` with normalization shift and maintains zero leakage from `val`/`test`, while implicitly assuming sensor-level channel moments are known from the full unlabeled training pool.
4. **Native 64×64 vs. upsampled 224×224 resolution:** The preparation pipeline cleanly supports both native `64×64` (zero resize overhead) and upsampled `224×224` (`BILINEAR`, `antialias=True`); the final resolution trade-off (accuracy vs. CPU serving latency vs. Grad-CAM spatial fidelity) is deferred to M3-02.
5. **Pretrained ResNet-18 normalization sensitivity (Risk R9):** Both `train_stats` (default) and `imagenet` normalization are implemented and tested; empirical sensitivity for ImageNet-pretrained `resnet18` will be validated in M3 baseline checks before running the full 36-run grid.
6. **RGB-only spectral bands & JPEG artifacts:** Restricting to EuroSAT RGB discards Sentinel-2's 10 non-RGB bands (including NIR and SWIR that strongly separate crops, pasture, and natural vegetation) and accepts mild 8-bit JPEG compression artifacts inherent to the upstream dataset.
7. **Residual CUDA non-determinism (Risk R6):** Enabling `torch.use_deterministic_algorithms(True, warn_only=True)` maintains deterministic DataLoader/CPU behavior while allowing non-deterministic CUDA backward kernels to run; multi-seed reporting (`seed ∈ {0, 1, 2}`) transparently surfaces any residual variance.

---

## 13. Reproducibility Commands

All commands below assume an activated `uv` environment (`uv sync --extra cu126 --extra dev` or `--extra cpu --extra dev`) from the repository root:

```bash
# 1. Download and verify EuroSAT RGB (27,000 64x64 RGB JPEGs -> data/eurosat/2750)
uv run python scripts/download_data.py
uv run python scripts/download_data.py --verify-only

# 2. Generate or verify byte-for-byte deterministic 70/15/15 split & 10%/50%/100% subsets
uv run python scripts/create_splits.py --data-root data --percents 10 50 100
uv run python scripts/create_splits.py --data-root data --check

# 3. Compute or verify exact train-only RGB channel normalization statistics
uv run python scripts/compute_stats.py --data-root data
uv run python scripts/compute_stats.py --data-root data --check

# 4. Benchmark DataLoader throughput across num_workers in {0, 2, 4, 6} and image_size in {64, 224}
uv run python scripts/benchmark_dataloader.py --data-root data --workers 0 2 4 6 --image-sizes 64 224 --max-batches 250 --warmup-batches auto --repeats 3

# 5. Run automated data-preparation verification & documentation consistency tests (CPU-only)
uv run pytest tests/test_eurosat.py tests/test_splits.py tests/test_subsets.py \
    tests/test_stats.py tests/test_transforms.py tests/test_dataset.py \
    tests/test_loaders.py tests/test_benchmark.py tests/test_determinism.py \
    tests/test_data_prep_doc.py
```

---

## 14. References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), 12(7), 2217–2226. DOI: `10.1109/JSTARS.2019.2918242`. arXiv:1709.00029.
2. Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide.* SPSS Inc.
3. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). *ImageNet: A Large-Scale Hierarchical Image Database.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR 2009), pp. 248–255.
4. PyTorch Contributors. *TorchVision Transforms v2 (`torchvision==0.22.1`) and PyTorch Reproducibility Notes (`torch==2.7.1`).* https://pytorch.org/docs/stable/notes/randomness.html.
5. National Institute of Standards and Technology (NIST) (2015). *FIPS PUB 180-4: Secure Hash Standard (SHS — SHA-256).*
6. Unicode Consortium. *Unicode Standard Annex #15: Unicode Normalization Forms (NFC).* https://unicode.org/reports/tr15/.
7. European Space Agency / European Union Copernicus Programme. *Legal Notice on the Use of Copernicus Sentinel Data and Service Information* (free, full, and open data policy).
