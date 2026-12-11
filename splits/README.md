# LandLens Dataset Splits

This directory holds the canonical, version-controlled dataset split specification for **EuroSAT RGB** (`splits/eurosat_70_15_15.json`). Every training, validation, tuning, calibration, and evaluation run loads indices from this file so all experiments share an identical, reproducible partition.

> **Strict Held-Out Test Policy**
>
> The **test split** (`4,050` tiles, 15% per class) is **reserved exclusively for one-time final evaluation**. It must **never** be used for training, early stopping, model or architecture selection, hyperparameter tuning, post-hoc temperature scaling, or `"unsure"` abstention threshold ($\tau$) selection. All development and calibration decisions are performed strictly on the **validation split** (`4,050` tiles).

---

## Deterministic Method (`sha256-rank-v1`)

Splits are generated without PyTorch, NumPy, or scikit-learn RNG dependencies so that the output is byte-for-byte identical across Python builds, library versions, and operating systems (Linux, macOS, Windows):

1. **Canonical Manifest (`scan_manifest`)**
   - Scans `<data_root>/eurosat/2750/<Class>/<File>.jpg` (skipping hidden dotfiles and `Thumbs.db`; rejecting unexpected subdirectories, empty class directories, and case-insensitive path collisions).
   - Normalizes each relative POSIX path (`"Class/File.jpg"`) with Unicode **NFC** and sorts in plain Unicode codepoint order by `(class_name, filename)`.
   - Computes `manifest_sha256 = SHA-256("\n".join(paths) + "\n")` to bind the split file to the exact underlying image inventory.
2. **Exact Per-Class Allocation (`allocate_counts`)**
   - Converts split ratios via exact `fractions.Fraction(r).limit_denominator(10**6)` and allocates per-class counts using **largest-remainder rounding** (ties broken by split order: `train -> val -> test`).
3. **SHA-256 Key Ranking (`stratified_split`)**
   - Within each class independently, ranks manifest indices by `SHA-256(f"split\0{seed}\0{path}")` and slices `(n_train, n_val, n_test)`.
   - Sorts each resulting split's integer index list in ascending order.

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
  }
}
```

Indices refer to positions in the canonical codepoint-sorted `Manifest.paths` list. On load (`landlens.data.splits.load_split_spec`), all invariants are checked automatically: bounds, strict monotonicity, pairwise disjointness, exhaustive coverage of `0..num_samples-1`, and exact per-class counts.

---

## Exact EuroSAT RGB 70 / 15 / 15 Counts

With `split_seed = 42` and `split_ratios = (0.70, 0.15, 0.15)`, every EuroSAT RGB class divides cleanly with zero remainder:

| Class | Total | Train (70%) | Val (15%) | Test (15%) |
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

---

## Regenerating and Verifying

Generate (or regenerate) `splits/eurosat_70_15_15.json` from the local EuroSAT dataset:

```bash
uv run python scripts/create_splits.py --data-root data
```

Verify byte-for-byte reproducibility against the committed split file (exit `0` on exact match, `1` on drift, `2` on missing data or `SplitError`):

```bash
uv run python scripts/create_splits.py --data-root data --check
```
