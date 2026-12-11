# LandLens Dataset Splits & Nested Training Subsets

This directory holds the canonical, version-controlled dataset split and nested training subset specification for **EuroSAT RGB** (`splits/eurosat_70_15_15.json`). Every training, validation, tuning, calibration, and evaluation run loads indices from this file so all experiments share an identical, reproducible partition and identical low-data training subsets.

> **Strict Held-Out Test Policy**
>
> The **test split** (`4,050` tiles, 15% per class) is **reserved exclusively for one-time final evaluation**. It must **never** be used for training, early stopping, model or architecture selection, hyperparameter tuning, post-hoc temperature scaling, or `"unsure"` abstention threshold ($\tau$) selection. All development and calibration decisions are performed strictly on the **validation split** (`4,050` tiles).

---

## Deterministic Method (`sha256-rank-v1`)

Splits and nested subsets are generated without PyTorch, NumPy, or scikit-learn RNG dependencies so that the output is byte-for-byte identical across Python builds, library versions, and operating systems (Linux, macOS, Windows):

1. **Canonical Manifest (`scan_manifest`)**
   - Scans `<data_root>/eurosat/2750/<Class>/<File>.jpg` (skipping hidden dotfiles and `Thumbs.db`; rejecting unexpected subdirectories, empty class directories, and case-insensitive path collisions).
   - Normalizes each relative POSIX path (`"Class/File.jpg"`) with Unicode **NFC** and sorts in plain Unicode codepoint order by `(class_name, filename)`.
   - Computes `manifest_sha256 = SHA-256("\n".join(paths) + "\n")` to bind the split file to the exact ordered image path inventory (note: per-tile pixel content is audited by `scripts/download_data.py --verify-only` and `scripts/compute_stats.py --check`).
2. **Exact Per-Class Split Allocation (`allocate_counts`)**
   - Converts split ratios via exact `fractions.Fraction(r).limit_denominator(10**6)` and allocates per-class counts using **largest-remainder rounding** (ties broken by split order: `train -> val -> test`).
3. **SHA-256 Key Ranking (`stratified_split`)**
   - Within each class independently, ranks manifest indices by `SHA-256(f"split\0{seed}\0{path}")` and slices `(n_train, n_val, n_test)`.
   - Sorts each resulting split's integer index list in ascending order.
4. **Nested Training Subsets (`nested_subsets` & `subset_count`)**
   - Operates strictly on each class's `train` indices using an **independent hash stream**: `SHA-256(f"subset\0{seed}\0{path}")` (decoupled from the `"split"` rank order).
   - Computes exact per-class subset sizes via round-half-up exact `Fraction`: `max(1, int(Fraction(n * percent, 100) + Fraction(1, 2)))`, which is monotonically non-decreasing in `percent`.
   - Takes a prefix of each class's ranked `train` indices for each requested percentage (`10%`, `50%`; `100%` is implicit as full `train`), guaranteeing nested containment (**`10% ⊆ 50% ⊆ 100%`** in general, and verified strict nesting **`10% ⊂ 50% ⊂ 100%`** on EuroSAT's class sizes).

---

## JSON Schema (`schema_version: 1`)

`splits/eurosat_70_15_15.json` is serialized as canonical UTF-8 JSON with LF line endings, 2-space top-level indentation, and compact single-line numeric arrays (~210–250 KB total):

```json
{
  "schema_version": 1,
  "method": "sha256-rank-v1",
  "dataset": "eurosat_rgb",
  "split_seed": 42,
  "ratios": [0.7,0.15,0.15],
  "classes": [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
  ],
  "class_counts": [3000,3000,3000,2500,2500,2000,2500,3000,2500,3000],
  "manifest_sha256": "<64-hex-sha256>",
  "num_samples": 27000,
  "policy": "test split is reserved for one-time final evaluation; never used for training, tuning, calibration or threshold selection",
  "splits": {
    "train": [0,1,2],
    "val": [3,8],
    "test": [4,9]
  },
  "subsets": {
    "10": [0],
    "50": [0,2]
  }
}
```

Indices refer to positions in the canonical codepoint-sorted `Manifest.paths` list. The `"subsets"` object stores strict proper subsets (`1`–`99`); `100%` is accessed via `SplitSpec.train_subset(1.0)` which returns `splits["train"]` directly without duplicating 18,900 integers in JSON. On load (`landlens.data.splits.load_split_spec`), all invariants are checked automatically: bounds, strict monotonicity, pairwise disjointness, exhaustive coverage of `0..num_samples-1`, exact per-class split and subset counts, containment inside `train`, and monotonic nesting in ascending percent order.

---

## Exact EuroSAT RGB 70 / 15 / 15 & 10% / 50% / 100% Counts

With `split_seed = 42`, `split_ratios = (0.70, 0.15, 0.15)`, and `percents = (10, 50, 100)`, every EuroSAT RGB class divides cleanly with zero remainder across both the 3-way split and the nested training subsets:

| Class | Total | Train 10% | Train 50% | Train 100% (70%) | Val (15%) | Test (15%) |
|---|---:|---:|---:|---:|---:|---:|
| `AnnualCrop` | 3,000 | 210 | 1,050 | 2,100 | 450 | 450 |
| `Forest` | 3,000 | 210 | 1,050 | 2,100 | 450 | 450 |
| `HerbaceousVegetation` | 3,000 | 210 | 1,050 | 2,100 | 450 | 450 |
| `Highway` | 2,500 | 175 | 875 | 1,750 | 375 | 375 |
| `Industrial` | 2,500 | 175 | 875 | 1,750 | 375 | 375 |
| `Pasture` | 2,000 | 140 | 700 | 1,400 | 300 | 300 |
| `PermanentCrop` | 2,500 | 175 | 875 | 1,750 | 375 | 375 |
| `Residential` | 3,000 | 210 | 1,050 | 2,100 | 450 | 450 |
| `River` | 2,500 | 175 | 875 | 1,750 | 375 | 375 |
| `SeaLake` | 3,000 | 210 | 1,050 | 2,100 | 450 | 450 |
| **Total** | **27,000** | **1,890** | **9,450** | **18,900** | **4,050** | **4,050** |

---

## Design Decision: Fixed Nested Subsets Across Run Seeds

The `10%` (`1,890` tiles) and `50%` (`9,450` tiles) training subsets are **fixed once by `data.split_seed = 42`** and shared across all run seeds (`seed = 0, 1, 2`), models (`smallcnn`, `resnet18`), and augmentation settings (`aug-on`, `aug-off`), rather than re-sampling a different 10% or 50% subset for each run seed.

### Statistical Rationale

1. **Unconfounded paired contrasts within each data fraction:** Within a given fraction (`10%`, `50%`, or `100%`), paired model and augmentation contrasts (H1a/H1b transfer learning, H2 augmentation) compare models trained on the **exact same training tiles** and evaluated on the **exact same test tiles**. Across fractions (H3 scarcity interaction), the nested prefix design (`10% ⊂ 50% ⊂ 100%`) strictly adds training tiles while holding validation and test tile IDs identical. Fixing the subsets removes subset-draw noise as a confounder when attributing macro F1 differences to architecture, pretraining, or augmentation.
2. **Clean separation of variance sources:** Varying `seed ∈ {0, 1, 2}` while holding the training subset fixed ensures that seed-to-seed variance (reported as mean ± std and min–max range) cleanly measures **training stochasticity** (weight initialization, mini-batch shuffling, and random augmentation draws) rather than conflating training randomness with labeled-pool sampling variance.
3. **Compatibility with the paired bootstrap protocol:** The evaluation protocol in [01-business-understanding.md](../docs/crisp-dm/01-business-understanding.md) computes 95% CIs via $B = 10{,}000$ paired bootstrap replicates over shared test tile IDs across all runs contributing to a contrast. Fixed, nested subsets ensure every cell in a paired contrast (`10%` vs. `100%`, `resnet18` vs. `smallcnn`, `aug-on` vs. `aug-off`) is directly comparable and monotone (`10% ⊂ 50% ⊂ 100%` means moving to a larger fraction strictly adds data without removing previously seen tiles).
4. **Documented limitation (conditioning on one 10% / 50% draw):** Because all runs at `10%` (and `50%`) share a single stratified draw from `train`, empirical estimates at low data fractions are **conditional on that specific 1,890-tile (or 9,450-tile) draw** and do not average over repeated independent subsamples of the training pool. While per-class stratification and the sizable 10% pool (140–210 tiles per class) substantially limit draw-to-draw variability, this conditioning assumption is explicitly noted alongside our seed-level uncertainty caveats in reporting.

---

## Regenerating and Verifying

Generate (or regenerate) `splits/eurosat_70_15_15.json` from the local EuroSAT dataset:

```bash
uv run python scripts/create_splits.py --data-root data --percents 10 50 100
```

Verify byte-for-byte reproducibility against the committed split file (exit `0` on exact match, `1` on drift, `2` on missing data or `SplitError`):

```bash
uv run python scripts/create_splits.py --data-root data --check
```
