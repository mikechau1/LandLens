# LandLens — CRISP-DM Phase 2: Data Understanding

| Field | Value |
|---|---|
| **Project** | LandLens: Land-Use Classification from Satellite Imagery |
| **CRISP-DM Phase** | 2 of 6 — Data Understanding |
| **Version** | 1.0 |
| **Date** | 2026-12-11 |
| **Author** | Mike Chau |
| **Status** | Draft for review |
| **Related** | [README](../../README.md) · [CRISP-DM Index](README.md) · [Business Understanding](01-business-understanding.md) · [EDA Notebook](../../notebooks/01-eda.ipynb) · [EDA Summary](artifacts/eda_summary.json) · [Base Config](../../configs/base.yaml) |

---

## 1. Executive Summary

This document reports the **CRISP-DM Phase 2 (Data Understanding)** findings for **LandLens** (milestones M2-01 through M2-03), grounded in a deterministic, single-pass exploratory audit of the **EuroSAT RGB** benchmark (Helber et al., 2018; 2019). All quantitative claims, tables, and figures are generated directly from the verified local dataset by [scripts/run_eda.py](../../scripts/run_eda.py) and committed under [docs/crisp-dm/artifacts/eda_summary.json](artifacts/eda_summary.json), [docs/crisp-dm/artifacts/duplicate_groups.json](artifacts/duplicate_groups.json), and `docs/crisp-dm/figures/02-*.png`.

Key findings that govern downstream data preparation (`docs/crisp-dm/03-data-preparation.md`) and modeling (M3–M5):

- **Verified Integrity & Provenance:** All **27,000** tiles across **10** classes decode cleanly as `64×64` 8-bit `RGB` JPEGs (`0` corrupt, `0` wrong-size, `0` wrong-mode, `0` constant images), indexed by an ordered-path fingerprint `manifest_sha256 = 11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2` with exact sample-order parity against `torchvision.datasets.EuroSAT` and per-tile SHA-256 verification in `manifest.csv`.
- **Mild Class Imbalance (`1.5×`):** Five classes hold `3,000` tiles (`11.1%` each), four hold `2,500` tiles (`9.3%` each), and `Pasture` is the smallest class at `2,000` tiles (`7.4%`). Every class count is divisible by `20`, enabling zero-remainder stratified `70/15/15` splits and motivating **macro F1** as our primary evaluation metric.
- **Elevated Blue Channel & EDA-Only Statistics:** Full-dataset RGB moments (`mean = [0.3444, 0.3803, 0.4078]`, `std = [0.2027, 0.1369, 0.1156]`, exact 6 d.p. `std = [0.202661, 0.136897, 0.115550]`, `scope = "full_dataset_eda_only"`) show a narrower, brighter blue channel (plausibly influenced by Sentinel-2 L1C top-of-atmosphere atmospheric scattering). These full-dataset moments are strictly exploratory and are **never** used for training normalization.
- **Zero Exact Duplicates & Minimal Localized Water Near-Duplicates (Risk R4):** Pixel-hash scanning finds **`0`** exact duplicate tiles. Excluding flat/near-uniform tiles (`gray_std < 2.0` on either tile so featureless water does not chain transitively), perceptual `dHash64` + pixel-MAE matching identifies **`4`** near-duplicate groups (`8` confirmed pairs) totaling **`12`** tiles (`0.04%` of the dataset; `0` cross-class groups), all within `SeaLake`. Against the canonical `70/15/15` split (`split_seed = 42`), **`2`** `SeaLake` groups (`5` tiles total) span multiple splits, yielding **`1` validation tile** and **`1` test tile** with a direct confirmed near-duplicate match in `train`—documented transparently rather than silently discarded.
- **Expected Confusions & Domain Limits (Risks R2–R3):** Pairwise RGB Bhattacharyya histogram distances flag `AnnualCrop`–`PermanentCrop` (rank `1/45`) and `Highway`–`River` (rank `5/45`) as top spectrally overlapping pairs, while illustrating how color histograms alone omit spatial structure hypothesized to help CNNs separate texture-distinct classes. Europe-only sampling, missing coordinates/dates, and RGB-only spectral bands define the boundary conditions for Phase 3–5 evaluation.

---

## 2. Data Source & Provenance

### Upstream Origin

**EuroSAT** was curated by Patrick Helber, Benjamin Bischke, Andreas Dengel, and Damian Borth (DFKI / TU Kaiserslautern) from **ESA Copernicus Sentinel-2 (Sentinel-2A) Level-1C (L1C)** multispectral satellite imagery sampled across **34 European countries** (Helber et al., 2018; 2019). As described in Helber et al. (2019), low-cloud Sentinel-2A acquisitions were collected throughout the year so that every `64×64` tile has minimal cloud cover and represents one of 10 canonical land-use / land-cover (LULC) classes.

EuroSAT is distributed in two formats: a 13-band GeoTIFF multispectral edition (`EuroSAT_MS`) and a 3-band visible-spectrum RGB JPEG edition (`EuroSAT_RGB`, built from Sentinel-2 visible bands B04 Red, B03 Green, and B02 Blue at 10 m ground sampling distance). Per Phase 1 scope ([01-business-understanding.md](01-business-understanding.md)), LandLens uses **EuroSAT RGB** exclusively so models operate on standard 3-channel inputs compatible with ImageNet-pretrained backbones and web-uploaded RGB imagery.

### Resilient Acquisition & Mirror Fallback (`scripts/download_data.py`)

To mitigate upstream host downtime or slow mirrors (**Risk R1**), [scripts/download_data.py](../../scripts/download_data.py) and [src/landlens/data/download.py](../../src/landlens/data/download.py) implement staged, verified acquisition with ordered mirror fallbacks and an offline local-archive install path:

| Priority | Source Name | Endpoint / Mechanism | Integrity Guard |
|---:|---|---|---|
| **1 (Default)** | `torchvision` | `torchvision==0.22.1` (`torchvision.datasets.EuroSAT`) via the TorchGeo Hugging Face mirror (`huggingface.co/datasets/torchgeo/eurosat/.../EuroSAT.zip`) | Built-in archive MD5 (`c8fa014336c82ac7804f0398fcb19387`) + full post-extract verification |
| **2 (Fallback)** | `zenodo` | `https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip` | Full post-extract structural, PIL decode, count & order verification |
| **3 (Fallback)** | `dfki` | `https://madm.dfki.de/files/sentinel/EuroSAT.zip` | Full post-extract structural, PIL decode, count & order verification |
| **Offline** | `--archive PATH` | Locally downloaded `.zip` / `.tar` archive installed via `install_from_archive()` | Archive SHA-256 recorded + identical staged verification before atomic install |

### Verification & Canonical Manifest Binding

Before touching the live dataset directory (`data/eurosat/2750/`), `download_data.py` verifies extracted tiles inside an isolated staging directory via [src/landlens/data/eurosat.py](../../src/landlens/data/eurosat.py):

1. Confirms all 10 expected class subdirectories exist with zero unexpected files or nested subdirectories.
2. Runs a full two-step PIL check (`img.verify()` then `img.load()`) confirming every tile is a non-corrupt `64×64` `RGB` JPEG.
3. Checks exact per-class tile counts against [src/landlens/data/class_names.json](../../src/landlens/data/class_names.json) (`total = 27,000`).
4. Verifies exact label and sample-order parity with `torchvision.datasets.EuroSAT` (`order_matches_torchvision == True`).
5. Atomically installs `data/eurosat/2750/`, writes `data/eurosat/download_info.json` (source, URL, archive SHA-256, `torchvision` version, UTC timestamp), and emits `data/eurosat/manifest.csv` (`index, relpath, label, class_name, sha256, width, height, mode`).

The ordered POSIX relative paths (`"<Class>/<Class>_<id>.jpg"`) are summarized by an OS-independent ordered-path SHA-256 fingerprint (`SHA-256("\n".join(relpaths) + "\n")`):

```text
manifest_sha256 = 11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2
```

Every Phase 2 artifact ([eda_summary.json](artifacts/eda_summary.json), [duplicate_groups.json](artifacts/duplicate_groups.json)) and downstream Phase 3 split/statistics artifact checks against this ordered-path fingerprint, while per-tile content integrity (pixel bytes) is audited via the per-file `sha256` column in `data/eurosat/manifest.csv` by `scripts/download_data.py --verify-only`.

---

## 3. Licensing & Citation

- **EuroSAT Dataset License:** EuroSAT is released under the **MIT License**, permitting academic, educational, and commercial use, modification, and redistribution provided the copyright and permission notice are retained.
- **Copernicus Sentinel-2 Data Policy:** Underlying Sentinel-2 Level-1C imagery is provided under the European Union / ESA Copernicus **free, full, and open** data policy (*Legal Notice on the Use of Copernicus Sentinel Data and Service Information*). All derived models, figures, web app previews, and reports displaying or derived from Sentinel-2 tiles must include the mandatory year-bearing attribution notice:
  > *"Contains modified Copernicus Sentinel data [2015–2018]"*
- **External OOD Evaluation Compliance (M5-05):** As established in Phase 1 ([01-business-understanding.md](01-business-understanding.md), Section 10), before publishing any external out-of-distribution test imagery in M5-05, compliance with Google Maps / Google Earth Additional Terms must be verified—or openly licensed non-European imagery (non-European Sentinel-2 tiles, USGS NAIP, or OpenAerialMap under public-domain / CC-BY terms) substituted for published figures.
- **Required Academic Citations:**
  - Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE JSTARS, 12(7), 2217–2226. DOI: `10.1109/JSTARS.2019.2918242`.
  - Helber, P., Bischke, B., Dengel, A., & Borth, D. (2018). *Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE IGARSS 2018, pp. 204–207.

---

## 4. Data Description

### Dataset Format & Technical Specifications

| Property | Specification |
|---|---|
| **Dataset identifier** | `eurosat_rgb` (EuroSAT RGB) |
| **Total tiles** | `27,000` (scanned & verified: `27,000`) |
| **Image format & color mode** | 8-bit lossy RGB JPEG (`.jpg`, `mode = "RGB"`, pixel range `0–255`) |
| **Tile dimensions** | `64 × 64` pixels × `3` channels (`R, G, B`) |
| **Spatial resolution (GSD)** | `10 m/pixel` (Sentinel-2 visible bands B04 Red, B03 Green, B02 Blue) |
| **Ground footprint per tile** | `~640 m × 640 m` (`~0.41 km²`) |
| **Classes** | `10` mutually exclusive single-label LULC categories (`0..9`, sorted lexicographically) |
| **Geographic coverage** | `34` European countries |
| **Storage layout** | `data/eurosat/2750/<ClassName>/<ClassName>_<id>.jpg` (gitignored; reproduced via `download_data.py`) |
| **Canonical metadata** | [src/landlens/data/class_names.json](../../src/landlens/data/class_names.json) (`schema_version = 1`) |
| **Manifest SHA-256** | `11952afe4100bd10be7ca5b25bb7dabff15106ec2d41b59100000d6c112befb2` |

### Class Inventory

The table below lists all 10 classes in canonical lexicographical order (`0..9`), matching both [src/landlens/data/class_names.json](../../src/landlens/data/class_names.json) and [docs/crisp-dm/artifacts/eda_summary.json](artifacts/eda_summary.json):

| Label | Class (`torchvision` name) | Display Name | Tile Count | Share |
|---:|---|---|---:|---:|
| `0` | `AnnualCrop` | Annual Crop | 3,000 | 11.1% |
| `1` | `Forest` | Forest | 3,000 | 11.1% |
| `2` | `HerbaceousVegetation` | Herbaceous Vegetation | 3,000 | 11.1% |
| `3` | `Highway` | Highway | 2,500 | 9.3% |
| `4` | `Industrial` | Industrial Buildings | 2,500 | 9.3% |
| `5` | `Pasture` | Pasture | 2,000 | 7.4% |
| `6` | `PermanentCrop` | Permanent Crop | 2,500 | 9.3% |
| `7` | `Residential` | Residential Buildings | 3,000 | 11.1% |
| `8` | `River` | River | 2,500 | 9.3% |
| `9` | `SeaLake` | Sea & Lake | 3,000 | 11.1% |
| | **Total** | | **27,000** | **100.0%** |

*(Individual percentage shares are rounded to one decimal place.)*

---

## 5. Exploratory Data Analysis

### 5.1 Class Balance

EuroSAT RGB exhibits **mild class imbalance** with a max/min count ratio of **`1.5×`** (`max_count = 3,000`, `min_count = 2,000`, mean = `2,700` tiles/class):

- **Majority tier (`3,000` tiles, `11.1%` each):** `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Residential`, and `SeaLake`.
- **Middle tier (`2,500` tiles, `9.3%` each):** `Highway`, `Industrial`, `PermanentCrop`, and `River`.
- **Minority class (`2,000` tiles, `7.4%`):** `Pasture`.

Because the `1.5×` imbalance is modest, class-weighted loss functions or synthetic oversampling are unnecessary and could distort calibrated probability outputs. Instead, two design decisions follow directly: (1) **class-stratified splitting** (every class count is an exact multiple of `20`, giving zero-remainder `70/15/15` train/val/test partitions), and (2) **macro F1** as our primary evaluation metric so `Pasture` receives equal 1/10 weight alongside `3,000`-tile classes.

![Class Distribution](figures/02-class-distribution.png)

### 5.2 Visual Inspection (10×8 Sample Tile Grid)

Visual inspection of 8 deterministically sampled tiles per class (`seed = 0`, 80 tiles total) reveals distinct spatial patterns alongside sources of visual ambiguity:

- **Cultivated & natural vegetation:** `AnnualCrop` displays crisp, large rectangular field parcels contrasting bright bare/harvested soil against green crops, whereas `PermanentCrop` shows finer orchard/vineyard rows and smaller irregular plots. `Pasture` forms smoother, cooler green grazing parcels with softer edges; `HerbaceousVegetation` exhibits mottled olive, brown, and gray scrubland; `Forest` appears as uniformly dark, low-contrast tree canopy.
- **Linear infrastructure & waterways:** Both `Highway` and `River` consist of narrow, elongated ribbons (curves, interchanges, meandering channels) occupying only a fraction of the `64×64` frame while the surrounding ~70–85% of pixels reflect adjacent farmland, woodland, or urban land.
- **Built-up classes:** `Industrial` tiles contain large, bright white/gray rectangular roofs, warehouses, and paved yards with high local contrast; `Residential` tiles exhibit dense, high-frequency grids of smaller roofs, streets, and interspersed greenery.
- **Open water:** `SeaLake` tiles present smooth, low-texture expanses ranging from deep navy ocean water to turbid green-gray coastal or inland lakes (with occasional tiny vessel wakes or atmospheric haze).
- **Geometric symmetry:** Because Sentinel-2 acquires imagery near nadir (straight overhead), every class lacks a canonical "up" direction—meaning horizontal flips, vertical flips, and 90° rotations preserve semantic labels approximately (up to minor directional sun-angle/shadow cues).

![Sample Tile Grid](figures/02-sample-grid.png)

*Figure 2: Deterministic 10×8 sample tile grid (`seed = 0`). Contains modified Copernicus Sentinel data [2015–2018].*

### 5.3 Per-Channel Pixel Statistics & Per-Class RGB Histograms

> [!WARNING]
> **Full-Dataset EDA Statistics Only (`scope = "full_dataset_eda_only"`):** The channel means and standard deviations below are computed across **all 27,000 tiles** (`uint8 / 255`, `ddof = 0`) purely for exploratory understanding. They are **never** used to normalize model inputs during training or evaluation. Phase 3 computes strict train-split-only normalization statistics on the `18,900` training tiles (`splits/eurosat_train_stats.json`) to prevent validation/test leakage through fitted normalization parameters (while acknowledging that exploratory visual/histogram inspection across the full dataset still informs high-level modeling hypotheses).

#### Full-Dataset Overall & Per-Class RGB Statistics (`uint8 / 255`, EDA Only)

| Scope / Class | Tiles | R Mean | G Mean | B Mean | R Std | G Std | B Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (Full Dataset, EDA Only — 4 d.p.)** | **27,000** | **0.3444** | **0.3803** | **0.4078** | **0.2027** | **0.1369** | **0.1156** |
| *Overall (exact `eda_summary.json` 6 d.p.)* | *27,000* | *0.344376* | *0.380291* | *0.407770* | *0.202661* | *0.136897* | *0.115550* |
| `AnnualCrop` | 3,000 | 0.5082 | 0.4707 | 0.4595 | 0.2353 | 0.1281 | 0.1030 |
| `Forest` | 3,000 | 0.1544 | 0.2528 | 0.2979 | 0.0306 | 0.0361 | 0.0325 |
| `HerbaceousVegetation` | 3,000 | 0.3849 | 0.3873 | 0.4076 | 0.1569 | 0.1102 | 0.0926 |
| `Highway` | 2,500 | 0.3452 | 0.3791 | 0.4054 | 0.1895 | 0.1225 | 0.1034 |
| `Industrial` | 2,500 | 0.4839 | 0.4918 | 0.5269 | 0.2195 | 0.1824 | 0.1682 |
| `Pasture` | 2,000 | 0.2428 | 0.3469 | 0.3693 | 0.0782 | 0.0533 | 0.0781 |
| `PermanentCrop` | 2,500 | 0.4789 | 0.4550 | 0.4472 | 0.1895 | 0.1265 | 0.1003 |
| `Residential` | 3,000 | 0.3924 | 0.4070 | 0.4432 | 0.1603 | 0.1160 | 0.1025 |
| `River` | 2,500 | 0.2629 | 0.3397 | 0.3800 | 0.1308 | 0.0937 | 0.0801 |
| `SeaLake` | 3,000 | 0.1886 | 0.2856 | 0.3493 | 0.0994 | 0.1063 | 0.0703 |

#### Radiometric & Histogram Observations

- **Elevated blue channel (atmospheric scattering hypothesis):** Across the dataset, channel means increase monotonically toward shorter wavelengths (`B = 0.4078 > G = 0.3803 > R = 0.3444`) while channel standard deviations shrink (`B std = 0.1156 < G std = 0.1369 < R std = 0.2027`). Because EuroSAT RGB derives from Sentinel-2 **Level-1C top-of-atmosphere (TOA)** reflectance stretched to 8-bit JPEG, stronger short-wavelength **Rayleigh atmospheric scattering** ($\propto \lambda^{-4}$) is a plausible contributor to the higher blue floor and lower blue contrast (though RGB histograms alone cannot isolate atmospheric path radiance from 8-bit stretch processing). Compared with ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`), EuroSAT's red and green means and all three standard deviations are notably lower, whereas the blue mean (`0.4078`) is close to ImageNet (`0.406`).
- **Sharp dynamic-range differences across classes:** `Forest` has by far the tightest, darkest distribution (`R/G/B std ≈ 0.031–0.036`), while `Industrial` and `AnnualCrop` span the widest intensity ranges and show pronounced upper-tail **8-bit saturation spikes at `255`** (e.g., bright roofs and sunlit surfaces).
- **Multi-modal class signatures:** `SeaLake` displays multiple narrow peaks consistent with heterogeneous water bodies (deep dark ocean vs. brighter/turbid coastal or inland lakes), and `Pasture` exhibits a secondary blue-channel peak near intensity `~129`.

![Per-Class RGB Histograms](figures/02-channel-histograms.png)

---

## 6. Data Quality Assessment

### 6.1 Structural & Image Integrity Summary

A streaming scan (`scan_dataset` in [src/landlens/data/eda.py](../../src/landlens/data/eda.py)) audited all `27,000` tiles (`num_scanned = 27,000`) for file corruption, geometry/mode anomalies, constant tiles, low-contrast tiles, and exact/near duplicates:

| Quality Check | Measured Result | Interpretation |
|---|---:|---|
| Corrupt / unreadable JPEGs | **0** | 100% of tiles decode cleanly via PIL |
| Wrong spatial dimensions (`!= 64×64`) | **0** | Uniform `64×64` geometry across all classes |
| Wrong color mode (`!= "RGB"`) | **0** | Every tile is 3-channel 8-bit RGB |
| Strictly constant images (all pixels identical) | **0** | Minimum tile grayscale std is `0.4244` (`> 0`) |
| Low-contrast ("flat") tiles (`gray_std < 2.0`, `0–255` scale) | **2,064** (`7.64%`) | `1,936` `SeaLake` + `128` `Forest` (`0` in all other 8 classes) |
| Pixel-exact duplicate groups (`pixel_sha256`) | **0** (`0` tiles) | Zero bit-identical decoded RGB tiles in the dataset |
| Perceptual near-duplicate groups (`dHash64` ≤ 2, `MAE` ≤ 4.0) | **4** (`12` tiles) | 100% within `SeaLake` (`0` cross-class groups; `8` confirmed non-flat pairs) |

Across all `27,000` tiles, per-tile grayscale standard deviation (`gray_std` on the `0–255` luma scale) spans:
`min = 0.4244`, `p01 = 0.6201`, `p05 = 1.2314`, `p50 = 15.9344`, `p95 = 42.7948`, `p99 = 54.6861`, `max = 74.9005`.

### 6.2 Low-Contrast ("Flat") Tiles (`gray_std < 2.0`)

Exactly **`2,064`** tiles (`7.64%` of the dataset) have grayscale standard deviation below `2.0` on the `0–255` scale:

- **`SeaLake`:** `1,936` flat tiles (`64.5%` of `SeaLake`; `93.8%` of all flat tiles).
- **`Forest`:** `128` flat tiles (`4.3%` of `Forest`; `6.2%` of all flat tiles).
- **All other 8 classes** (`AnnualCrop`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`): `0` flat tiles.

These tiles are **legitimate remote-sensing observations** of calm open water and uninterrupted dense forest canopy—not sensor dropouts or corrupted frames. They are therefore retained in full. However, any candidate pair where **either** tile is flat (`gray_std < 2.0`) is excluded during near-duplicate confirmation so featureless water patches cannot chain transitively through a slightly textured bridge tile into artificial perceptual-hash clusters.

### 6.3 Exact & Perceptual Near-Duplicate Audit (Risk R4)

Duplicate detection runs in two stages ([src/landlens/data/eda.py](../../src/landlens/data/eda.py)):

1. **Exact pixel duplicates:** SHA-256 hash of contiguous decoded `uint8` RGB pixel bytes (`pixel_sha256`). Result: **`0` exact groups (`0` tiles)**.
2. **Perceptual near-duplicates:** 64-bit grayscale difference hash (`dhash64` over `9×8` box-resampled tiles) retrieves **`57,831`** candidate pairs with Hamming distance `<= 2`. Excluding any pair where either tile has `gray_std < 2.0` and confirming remaining pairs in pixel space with `MAE <= 4.0` (on `0–255` scale) produces **`8`** confirmed near-duplicate pairs that union-find merges into **`4`** connected components totaling **`12`** tiles (`0.04%` of the dataset).

All `4` groups belong **exclusively to `SeaLake`** (`cross_class_group_count = 0`, confirming zero conflicting labels across classes):

| Group | Class | Tile Count | Members (from [duplicate_groups.json](artifacts/duplicate_groups.json)) |
|---:|---|---:|---|
| **1** | `SeaLake` | **2** | `SeaLake_1162.jpg`, `SeaLake_2874.jpg` |
| **2** | `SeaLake` | **5** | `SeaLake_1240.jpg`, `SeaLake_1395.jpg`, `SeaLake_2081.jpg`, `SeaLake_2666.jpg`, `SeaLake_2776.jpg` |
| **3** | `SeaLake` | **3** | `SeaLake_182.jpg`, `SeaLake_203.jpg`, `SeaLake_2281.jpg` |
| **4** | `SeaLake` | **2** | `SeaLake_2310.jpg`, `SeaLake_648.jpg` |
| **Total** | **`SeaLake` only** | **12** | **`0` exact groups · `4` near-duplicate groups · `0` cross-class groups** |

#### Transparent Risk R4 Note: Cross-Split Overlap

Checking the `8` confirmed near-duplicate pairs and `4` connected groups against the canonical stratified `70/15/15` split (`eurosat_70_15_15.json`, `split_seed = 42`) yields:

- **Exact duplicate groups spanning splits:** **`0`**.
- **Direct held-out matches to `train` (leakage-relevant metric):** **`1` validation tile** (`1` direct `train`–`val` pair) and **`1` test tile** (`1` direct `train`–`test` pair), both in `SeaLake` (`0.025%` of each `4,050`-tile held-out split).
- **Connected-component membership spanning splits:** **`2`** `SeaLake` groups totaling **`5`** tiles—specifically **`1`** group spanning `test+train+val` and **`1`** group spanning `train+val` (the other 2 groups lie wholly within a single split).

Because `0` exact duplicates span splits, `0` non-water classes exhibit detected near-duplicates under this rule, and only `1` validation tile and `1` test tile have a direct confirmed near-duplicate match in `train` (though shared scene origin and broader spatial autocorrelation cannot be ruled out without tile coordinates), we **retain the canonical 27,000-tile stratified split** to preserve comparability with published EuroSAT benchmarks. Per **Risk R4**, this overlap—and the inability to perform spatial blocking without geolocation—is documented explicitly here and carried into Phase 3, Phase 5, and the final report alongside out-of-distribution testing.

![Near-Duplicate Examples](figures/02-duplicate-examples.png)

*Figure 4: Confirmed non-flat near-duplicate `SeaLake` tile groups. Contains modified Copernicus Sentinel data [2015–2018].*

---

## 7. Visually Similar Classes & Expected Confusions

To anticipate class-pair failure modes (**Risk R3**) before training any model, we compute the symmetric `10×10` pairwise mean RGB **Bhattacharyya distance** (`class_hist_distance`) over per-class 256-bin R, G, and B pixel histograms (lower distance = greater color-distribution overlap) across all $\binom{10}{2} = 45$ class pairs, and compare the results against our 5 domain-hypothesized `CONFUSABLE_PAIRS` defined in [src/landlens/data/eurosat.py](../../src/landlens/data/eurosat.py).

### Domain-Hypothesized `CONFUSABLE_PAIRS` vs. Measured RGB Distance

| Hypothesized Pair (`CONFUSABLE_PAIRS`) | RGB Bhattacharyya Distance | Rank (of 45) | Domain & Spectral Interpretation |
|---|---:|---:|---|
| **`AnnualCrop` ↔ `PermanentCrop`** | **0.013489** | **1** | **Strongest spectral overlap in the dataset.** Both contain bare soil and green crop canopies; separation depends on finer orchard/vineyard texture vs. large geometric fields. |
| **`Highway` ↔ `River`** | **0.022703** | **5** | **Top-5 overlap.** Both are narrow linear features crossing similar rural backgrounds (farmland, grass, trees), yielding nearly identical tile-level color histograms. |
| **`Industrial` ↔ `Residential`** | **0.044182** | **9** | **Top-10 overlap.** Shared urban roof/asphalt palettes; `Industrial` has larger, brighter reflective roofs while `Residential` has finer-scale roof/street/garden grids. |
| **`Pasture` ↔ `HerbaceousVegetation`** | **0.127475** | **21** | Moderate RGB separation (`Pasture` is greener/cooler with a blue secondary peak vs. drier brown scrub), yet semantically adjacent without NIR vegetation indices. |
| **`Forest` ↔ `HerbaceousVegetation`** | **0.661663** | **41** | Strongly separated by RGB brightness (`Forest` is much darker and narrower in variance), though sparse woodland transition tiles remain a watch item. |

### Top-10 Closest Pairs by Color Histogram — and Why Spatial Texture Matters

| Rank | Class Pair | RGB Bhattacharyya Distance | In `CONFUSABLE_PAIRS`? |
|---:|---|---:|:---:|
| **1** | `AnnualCrop` ↔ `PermanentCrop` | `0.013489` | Yes |
| **2** | `HerbaceousVegetation` ↔ `Residential` | `0.015311` | No |
| **3** | `HerbaceousVegetation` ↔ `Highway` | `0.020412` | No |
| **4** | `PermanentCrop` ↔ `Residential` | `0.022293` | No |
| **5** | `Highway` ↔ `River` | `0.022703` | Yes |
| **6** | `Industrial` ↔ `PermanentCrop` | `0.030368` | No |
| **7** | `AnnualCrop` ↔ `Industrial` | `0.037003` | No |
| **8** | `HerbaceousVegetation` ↔ `PermanentCrop` | `0.041964` | No |
| **9** | `Industrial` ↔ `Residential` | `0.044182` | Yes |
| **10** | `Highway` ↔ `Residential` | `0.044186` | No |

**Why color histograms rank `HerbaceousVegetation`–`Residential` (#2) close — hypothesis for CNN evaluation in M5:** Global RGB histograms aggregate pixels into 1D intensity distributions and discard all **2D spatial geometry, edges, and texture frequency**. A `Residential` tile mixing dark roofs, gray streets, bright facades, and green lawns averages out to a marginal RGB color distribution very similar to mottled olive/brown/gray `HerbaceousVegetation` (and similarly for `HerbaceousVegetation`–`Highway` at #3 and `PermanentCrop`–`Residential` at #4). We hypothesize for M5 that convolutional neural networks (`smallcnn` and `resnet18`) will learn multi-scale spatial filters that separate high-frequency building grids and road edges from natural scrubland, whereas pairs sharing **both** color palettes **and** spatial geometry—above all `AnnualCrop`–`PermanentCrop` (#1), `Highway`–`River` (#5), and `Industrial`–`Residential` (#9)—are hypothesized to dominate empirical confusion matrices.

![Class RGB Histogram Similarity](figures/02-class-similarity.png)

---

## 8. Geographic Bias, Sensor Limits & Dataset Limitations

Five structural limitations of EuroSAT RGB bound how LandLens models should be trained, calibrated, and interpreted:

1. **Europe-only geographic sampling across 34 countries (Domain Shift — Risk R2):** Every tile depicts temperate European architecture, field parcel geometry, road markings, and ecosystems. Deploying the classifier on non-European regions (arid deserts, tropical canopies, North American suburban grids) or commercial sub-meter imagery (e.g., Google Maps screenshots in M5-05) introduces severe geographic, spatial-resolution, and color-processing domain shift.
2. **Missing geolocation and acquisition timestamps (No Spatial or Seasonal Stratification — Risk R4):** EuroSAT RGB strips latitude/longitude coordinates, Sentinel-2 granule/scene identifiers, and capture dates. Consequently, (a) true spatial blocking across train/val/test is impossible (spatially adjacent tiles from the same Sentinel-2 scene may land in different splits, modestly inflating in-distribution test metrics), and (b) seasonal phenology (bare winter cropland vs. lush summer fields) cannot be stratified or audited directly.
3. **RGB-only spectral bands — no NIR or SWIR cues (Risk R3):** Using only 3 of Sentinel-2's 13 spectral bands discards Red-Edge, Near-Infrared (NIR, B08), and Short-Wave Infrared (SWIR, B11/B12) channels. Without NIR/SWIR, standard remote-sensing indices such as **NDVI** (critical for separating vigorous crops, pasture, and natural scrub) and **NDWI** (critical for distinguishing water corridors in `River` from asphalt `Highway` strips or dark shadows) are unavailable.
4. **8-bit lossy JPEG compression & uncalibrated L1C TOA radiometry:** Quantizing native 12-bit Sentinel-2 L1C reflectances to 8-bit JPEG introduces mild block artifacts, clips bright targets at `255` (clearly visible in `Industrial` and `AnnualCrop` histograms), and leaves Rayleigh atmospheric haze uncorrected across scenes.
5. **Single-label assignment on mixed-use `~640 m × 640 m` tiles (Risk R7):** A `0.41 km²` footprint routinely straddles land-use boundaries—especially linear classes (`Highway`, `River`) embedded within farmland or forest, and peri-urban `Residential`/`Industrial` edges. Forcing a single ground-truth label creates irreducible boundary ambiguity that motivates calibrated probabilities and the `"unsure"` abstention flag.

---

## 9. Implications for Modeling & Data Preparation

The table below translates Phase 2 findings into concrete engineering and experimental handoffs for Phase 3 (`docs/crisp-dm/03-data-preparation.md`, M2-04 through M2-08) and Phases 4–5 (M3–M5):

| Phase 2 Finding | Actionable Handoff | Target Phase / Card |
|---|---|---|
| **Mild `1.5×` class imbalance** (`Pasture` = 2,000 vs. 3,000; all counts divisible by 20) | Build exact zero-remainder class-stratified `70/15/15` splits (`18,900 / 4,050 / 4,050`, `split_seed = 42`) and nested `10% / 50% / 100%` training subsets; use **macro F1** as primary metric and track worst-class recall (`≥ 0.900`) | M2-04, M2-05, M4, M5 |
| **Full-dataset EDA channel stats & Rayleigh blue shift** (`mean = [0.3444, 0.3803, 0.4078]`, `scope = full_dataset_eda_only`) | Strictly separate EDA stats from training normalization: compute exact integer-accumulated train-only stats (`18,900` train tiles → `splits/eurosat_train_stats.json`) in M2-06; expose `data.normalization: train_stats \| imagenet` to verify Risk **R9** on pretrained `resnet18` | M2-06, M3 |
| **Nadir overhead geometry & narrow spectral separation** | Apply exact, lossless **$D_4$ dihedral geometric augmentation** (`hflip`, `vflip`, `rot90` on `uint8` training tensors only); omit photometric/hue jitter that could blur subtle RGB cues between vegetation and water classes | M2-06, M4 (H2, H3b) |
| **Near-duplicates (`4` `SeaLake` groups / `12` tiles; `1` val and `1` test tile with direct train match) & missing coordinates (Risk R4)** | Retain all `27,000` tiles for EuroSAT benchmark comparability; document geographic/near-duplicate overlap caveat transparently in Phase 3, Phase 5, and final report; pair EuroSAT test evaluation with external OOD tiles (~30 non-EuroSAT tiles) | M2-08, M5-05, M8 |
| **Native `64×64` tile resolution vs. `224×224` ImageNet pretraining** | Support both native `data.image_size: 64` (zero resize overhead) and optional upsampled `224×224` in the transform pipeline; defer the accuracy vs. CPU serving latency (`p95 ≤ 300 ms` with Grad-CAM) vs. Grad-CAM spatial resolution trade-off to M3-02 | M2-06, M3-02 |
| **Expected confusable pairs (Risk R3) & mixed-use boundary tiles (Risk R7)** | Monitor per-class precision/recall and the top-5 most confused pairs (auditing `AnnualCrop`–`PermanentCrop`, `Highway`–`River`, `Industrial`–`Residential`, `Pasture`–`HerbaceousVegetation`, `Forest`–`HerbaceousVegetation`) with Grad-CAM galleries; calibrate temperature scaling (`ECE ≤ 0.02`) and `"unsure"` threshold $\tau$ strictly on validation logits | M5-01..M5-05, M6 |

---

## 10. Reproducibility & Open Questions

### Reproducibility Commands

All Phase 2 artifacts and figures are deterministically reproducible from the repository root using the pinned `uv` environment:

```bash
# 1. Download and verify EuroSAT RGB (27,000 64x64 RGB JPEGs + data/eurosat/manifest.csv)
uv run python scripts/download_data.py --root data
uv run python scripts/download_data.py --root data --verify-only

# 2. Run headless single-pass EDA and regenerate committed JSON artifacts & PNG figures
uv run python scripts/run_eda.py --root data

# 3. Interactive exploration (orchestrates landlens.data.eda with seed=0)
# Open notebooks/01-eda.ipynb in Jupyter / VS Code

# 4. Run automated EDA artifact & Phase 2 documentation consistency checks (CPU, offline)
uv run pytest tests/test_eda_artifacts.py tests/test_data_understanding_doc.py
```

### Committed Phase 2 Artifacts

| Artifact | Path | Purpose |
|---|---|---|
| EDA quantitative summary | [docs/crisp-dm/artifacts/eda_summary.json](artifacts/eda_summary.json) | Machine-readable counts, full-dataset EDA channel stats, quality quantiles, duplicate summary, and Bhattacharyya matrix |
| Near-duplicate groups | [docs/crisp-dm/artifacts/duplicate_groups.json](artifacts/duplicate_groups.json) | Exact (`0`) and confirmed non-flat near-duplicate (`4`) `SeaLake` tile groups (`12` tiles) |
| EDA notebook | [notebooks/01-eda.ipynb](../../notebooks/01-eda.ipynb) | Interactive exploratory walkthrough backed by [src/landlens/data/eda.py](../../src/landlens/data/eda.py) |
| EDA figures | `docs/crisp-dm/figures/02-*.png` | 5 publication-ready figures embedded in Sections 5–7 (`02-class-distribution.png`, `02-sample-grid.png`, `02-channel-histograms.png`, `02-duplicate-examples.png`, `02-class-similarity.png`) |

### Open Questions Carried Forward

1. **Input resolution (`64×64` vs. `224×224`):** Does upsampling native `64×64` Sentinel-2 tiles to `224×224` improve pretrained `resnet18` macro F1 and Grad-CAM spatial granularity enough to justify higher CPU serving latency? *(To be resolved in M3-02.)*
2. **Normalization sensitivity for transfer learning (Risk R9):** Does ImageNet-pretrained `resnet18` converge better with EuroSAT train-only normalization (`train_stats`) or ImageNet normalization (`imagenet`)? *(To be verified in M3 baseline checks.)*
3. **Empirical vs. spectral confusion ranking (Risk R3):** Do trained CNNs confirm `AnnualCrop`–`PermanentCrop` and `Highway`–`River` as the dominant error pairs while cleanly separating color-similar but texture-distinct pairs such as `HerbaceousVegetation`–`Residential`? *(To be evaluated in M5.)*
4. **OOD calibration and `"unsure"` triage (Risks R2 & R7):** How sharply does accuracy drop on non-European / higher-resolution external tiles, and does the validation-calibrated `"unsure"` threshold $\tau$ reliably flag domain-shifted inputs? *(To be evaluated in M5-05.)*

---

## 11. References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), 12(7), 2217–2226. DOI: `10.1109/JSTARS.2019.2918242`. arXiv:1709.00029.
2. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2018). *Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE International Geoscience and Remote Sensing Symposium (IGARSS 2018), pp. 204–207.
3. European Space Agency / European Union Copernicus Programme. *Legal Notice on the Use of Copernicus Sentinel Data and Service Information* (free, full, and open data policy).
4. European Space Agency (2015). *Sentinel-2 User Handbook.* ESA Standard Document, Issue 1, Rev. 2 (10 m visible bands B02/B03/B04 and Level-1C TOA reflectance).
5. Bhattacharyya, A. (1943). *On a measure of divergence between two statistical populations defined by their probability distributions.* Bulletin of the Calcutta Mathematical Society, 35, 99–109.
6. Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide.* SPSS Inc.
7. TorchVision Contributors (2025). `torchvision.datasets.EuroSAT` (`torchvision==0.22.1`, backed by TorchGeo Hugging Face mirror `torchgeo/eurosat`) and Zenodo EuroSAT RGB archive (`records/7711810`).
