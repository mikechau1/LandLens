# LandLens — CRISP-DM Phase 5: Evaluation

| Field | Value |
|---|---|
| **Project** | LandLens: Land-Use Classification from Satellite Imagery |
| **CRISP-DM Phase** | 5 of 6 — Evaluation |
| **Version** | 1.0 |
| **Date** | 2026-12-13 |
| **Author** | LandLens team |
| **Status** | Draft for review |
| **Related** | [CRISP-DM Index](README.md) · [Business Understanding](01-business-understanding.md) · [Modeling](04-modeling.md) · [Deployment](06-deployment.md) · [Failure analysis](../../results/interpretability/REPORT.md) |

---

## 1. Summary

On 4,050 held-out **test** tiles, the final model reached:

| Accuracy | Macro F1 | Worst class recall | Calibration error (ECE) | Errors |
|---:|---:|---:|---:|---:|
| 0.9901 | 0.9897 | 0.9733 (Pasture) | 0.0049 | 40 |

The "Unsure" label flagged 8.1% of the tiles and caught 39 of the 40 errors.

> **Which results are which.** This document covers the final model, which is also the one in the web app. The later ResNet-18 run on Vertex AI is a different model. It was scored on **validation** data only and is reported in [results/cloud](../../results/cloud/README.md).

## 2. How the evaluation was done

| Split | Tiles | Used for |
|---|---:|---|
| Training | 18,900 | Fitting the weights and the normalization statistics |
| Validation | 4,050 | Early stopping, model choice, temperature T, threshold τ |
| Test | 4,050 | One final evaluation |

The split is stratified by class, fixed by seed 42 and [saved in the repository](../../splits/README.md). The model, T and τ were all frozen before the test evaluation, and nothing was changed afterwards.

## 3. What the metrics mean

| Metric | Meaning |
|---|---|
| **Accuracy** | Share of tiles classified correctly |
| **Precision** (per class) | Of the tiles given this label, the share that really are this class |
| **Recall** (per class) | Of the tiles of this class, the share the model found |
| **F1** | Balance of precision and recall (their harmonic mean) |
| **Macro F1** | Average F1 of the 10 classes. Every class counts equally, so a weak small class cannot hide. This is the main metric. |
| **ECE** (expected calibration error) | Average gap between stated confidence and actual accuracy, over 15 confidence ranges. 0 is perfect. |
| **NLL** (negative log-likelihood) | Punishes confident wrong answers. Lower is better. |
| **Flag rate** | Share of tiles marked "Unsure" |

## 4. Test results

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.9899 | **0.9901** |
| Macro F1 | 0.9897 | **0.9897** |
| Errors | 41 of 4,050 | 40 of 4,050 |

The two splits agree closely, so there is no sign that the model choice overfitted the validation split. The 95% interval for test accuracy is 0.987 to 0.993 (Wilson). It covers the choice of test tiles only, not a different training seed.

### Per class

![Precision, recall and F1 per class](../../results/evaluation/test_per_class.png)

| Class | Precision | Recall | F1 | Tiles |
|---|---:|---:|---:|---:|
| Annual crop | 0.991 | 0.987 | 0.989 | 450 |
| Forest | 0.998 | 1.000 | 0.999 | 450 |
| Herbaceous vegetation | 0.976 | 0.984 | 0.980 | 450 |
| Highway | 0.992 | 0.989 | 0.991 | 375 |
| Industrial | 0.995 | 0.995 | 0.995 | 375 |
| Pasture | 0.983 | 0.973 | 0.978 | 300 |
| Permanent crop | 0.989 | 0.981 | 0.985 | 375 |
| Residential | 0.996 | 0.998 | 0.997 | 450 |
| River | 0.987 | 0.987 | 0.987 | 375 |
| Sea/lake | 0.993 | 1.000 | 0.997 | 450 |

### Confusion matrix

![Test confusion matrix](../../results/evaluation/test_confusion_matrix.png)

The vegetation and farmland classes are the weakest. They look alike in RGB at 10 m per pixel.

## 5. Calibration

A model is calibrated when its confidence matches reality: of all tiles given 90% confidence, about 90% should be right. Temperature scaling divides the scores by one number, **T = 1.382516**, before softmax. It changes the confidence but never the predicted class.

![Reliability before and after temperature scaling](../../results/evaluation/test_reliability.png)

| Test metric | Before | After |
|---|---:|---:|
| ECE | 0.0055 | 0.0049 |
| NLL | 0.0304 | 0.0284 |

The model was already well calibrated, so the improvement is small. Most tiles fall in the highest confidence range. The hollow points rest on fewer than 20 tiles each and say little.

## 6. The "Unsure" label

A tile is marked "Unsure" when its highest calibrated probability is below **τ = 0.988838**. The threshold was chosen on validation data.

![Error rate against coverage](../../results/evaluation/risk_coverage.png)

| Test result | Value |
|---|---:|
| Tiles flagged | 328 (8.1%) |
| Errors caught | 39 of 40 |
| Accuracy on the remaining 3,722 tiles | 99.97% |
| Error rate among flagged tiles | 11.9% |

About 88% of the flagged tiles were in fact correct. The label means "worth checking", not "wrong".

## 7. Failure analysis and Grad-CAM

The full analysis is in the [failure analysis report](../../results/interpretability/REPORT.md). In short:

- 19 of the 40 errors fall in the five class pairs listed as confusable before training. About 5 would be expected by chance.
- The most confused pairs are herbaceous vegetation with pasture (7), herbaceous vegetation with permanent crop (6), and highway with river (6). Some highway and river tiles show both.
- Grad-CAM heatmaps show which areas influenced a prediction. They are coarse and do not prove how the model reasons.

![All misclassified test tiles](../../results/interpretability/misclassified_gallery.png)

## 8. Targets from Phase 1

| Target | Result | Status |
|---|---|---|
| Best model macro F1 ≥ 0.970 (stretch 0.980) | 0.9897, test | Met, one seed instead of three |
| Worst class recall ≥ 0.900 (stretch 0.950) | 0.9733, test | Met, one seed |
| SmallCNN, 100% of data, macro F1 ≥ 0.900 | 0.9805, **validation** | Not tested on the test split |
| ResNet-18, 10% of data, macro F1 ≥ 0.930 | 0.9736, **validation** | Not tested on the test split |
| ECE ≤ 0.05 raw and ≤ 0.02 calibrated | 0.0055 and 0.0049, test | Met |
| Flag rate ≤ 10% | 8.1%, test | Met |
| Accuracy on tiles not flagged ≥ 99% | 99.97%, test | Met |
| Flagged tiles ≥ 5 times more error-prone | About 440 times, test (only one error was not flagged) | Met |

## 9. Research question

> How much do transfer learning and data augmentation improve land-use classification, and does their value grow when labeled data is scarce?

Phase 1 asked for 3 seeds, test scores and bootstrap intervals before calling a hypothesis supported. Only one seed was run, and the comparison runs were scored on validation data. The values below are therefore **estimates, not confirmed findings**. The planned minimum gain was 1.0 percentage point.

| Hypothesis | Estimated gain (pp) | Reading |
|---|---:|---|
| H1a: pretrained ResNet-18 beats SmallCNN | +3.2 | Consistent with the hypothesis |
| H1b: pretrained beats scratch, same network | +5.0 | Consistent |
| H2: augmentation helps | +0.9 | Positive every time, but just below the 1.0 minimum |
| H3a: pretraining helps more with 10% than 100% of the data | +7.3 (vs. SmallCNN), +7.9 (vs. scratch) | Consistent |
| H3b: augmentation helps more with 10% than 100% of the data | +0.3 | No clear effect |

H1a averages all six data-size and augmentation settings. H1b averages 10% and 100% with augmentation on. H2 and H3b use the pretrained ResNet-18 and SmallCNN, as planned. For ResNet-18 from scratch, augmentation gained far more (4 to 15 points).

## 10. Limitations

- **One seed.** Differences below about one point between setups are uncertain.
- **Near-duplicates and location.** The split is random. EuroSAT has no coordinates, so neighboring tiles can land in different splits, which may make scores optimistic. See [Data Understanding, section 6.3](02-data-understanding.md#63-exact--perceptual-near-duplicate-audit-risk-r4).
- **EuroSAT only.** The tiles are European, RGB and mostly cloud-free. The planned check on about 30 outside images was not done, so performance on other imagery is unknown.
- **Always one of 10 classes.** An unrelated photo still gets a land-use label, sometimes with high confidence.
- **One label per tile.** Mixed tiles have no fully correct answer.

## 11. Decision

The model meets the accuracy and calibration targets on the test split and was approved for the demo app, with the "Unsure" label and these limits shown to users. It should not be used for decisions without human review.

## 12. Files

Everything is in [results/evaluation/](../../results/evaluation/): `test_metrics.json`, `test_calibrated_results.json`, `test_per_class.csv`, `test_confusion_matrix.csv` and the figures above. For a one-page view, download the repository and open `results/dashboard.html` in a browser.
