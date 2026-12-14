# Grad-CAM and failure analysis of the final model

**Model:** ResNet-18, ImageNet-pretrained, augmentation on, 100% of the training data, learning rate 0.0003, seed 0.
**Data:** the saved predictions for the 4,050 held-out test tiles. The test evaluation was not rerun, and the weights, temperature (1.382516) and confidence threshold (0.988838) are unchanged.

"Confidence" always means the calibrated confidence. "Unsure" means it is below the frozen threshold.

## Summary

- The model got 40 of 4,050 test tiles wrong (accuracy 0.9901). The unsure flag caught 39 of the 40.
- Errors cluster in similar land-use classes: 19 of 40 fall in the five class pairs the project listed as confusable before training. About 5 would be expected if wrong predictions were spread evenly over the other classes.
- The most confused pairs are herbaceous vegetation and pasture (7), herbaceous vegetation and permanent crop (6), and highway and river (6).
- The Grad-CAM heatmaps at the last convolutional stage are coarse and strongly biased towards the tile center. They are illustrations, and no conclusion about the errors below rests on them.

## 1. Failure analysis

### Observed results

![All misclassified test tiles](misclassified_gallery.png)

![Errors per class](per_class_errors.png)

| Class | Tiles | Missed | Recall | Most often mistaken for | False alarms |
|---|---:|---:|---:|---|---:|
| Pasture | 300 | 8 | 0.973 | Herbaceous vegetation (5) | 5 |
| Permanent crop | 375 | 7 | 0.981 | Herbaceous vegetation (4) | 4 |
| Herbaceous vegetation | 450 | 7 | 0.984 | Pasture, permanent crop, sea/lake (2 each) | 11 |
| Annual crop | 450 | 6 | 0.987 | Herbaceous vegetation, pasture (2 each) | 4 |
| River | 375 | 5 | 0.987 | Highway (3) | 5 |
| Highway | 375 | 4 | 0.989 | River (3) | 3 |
| Industrial | 375 | 2 | 0.995 | Residential (2) | 2 |
| Residential | 450 | 1 | 0.998 | Industrial (1) | 2 |
| Forest | 450 | 0 | 1.000 | – | 1 |
| Sea/lake | 450 | 0 | 1.000 | – | 3 |

"Missed" counts tiles of that class given another label. "False alarms" counts tiles of other classes given this label.

- **Herbaceous vegetation** attracts the most wrong predictions: 11 of 40.
- **Confidence:** the median is 75.5% for errors and above 99.9% for correct tiles. The true class was the model's second choice in 35 of 40 errors.
- **The one error not flagged:** `HerbaceousVegetation_2618.jpg`, predicted as pasture with 99.9% confidence.

### Confusion patterns

![Confusion patterns](confusion_patterns.png)

| Class pair | Test errors | Validation errors | Listed as confusable before training |
|---|---:|---:|---|
| Herbaceous vegetation & pasture | 7 | 3 | Yes |
| Herbaceous vegetation & permanent crop | 6 | 8 | No |
| Highway & river | 6 | 3 | Yes |
| Annual crop & permanent crop | 3 | 7 | Yes |
| Industrial & residential | 3 | 2 | Yes |
| Annual crop & pasture | 3 | 2 | No |
| Forest & herbaceous vegetation | 0 | 5 | Yes |

The other 12 test errors are spread over eight pairs with one or two each (`confusion_pairs.csv`).

### Are errors concentrated in visually similar classes?

Two definitions of "similar" were fixed before any model was trained: the project's list of confusable pairs, and the color-histogram distances from the data-understanding phase. The third row was defined after seeing the errors, so it only describes this test set.

| Set of class pairs | Errors inside | Share | Expected if spread evenly |
|---|---:|---:|---:|
| Listed confusable pairs (5 of 45) | 19 of 40 | 48% | 13% |
| 10 closest pairs by color histogram | 18 of 40 | 45% | 24% |
| Among annual crop, permanent crop, pasture and herbaceous vegetation (6 of 45, post hoc) | 23 of 40 | 58% | 23% |

"Expected" keeps each error's true class and spreads its wrong prediction evenly over the other nine classes. The validation errors give similar shares: 20, 23 and 20 of 41.

So errors are concentrated in similar classes, but similarity does not explain all of them. 21 of 40 fall outside the listed pairs. Color alone is also a weak guide: all 18 errors in the 10 closest color pairs come from four of those pairs. The other six, such as herbaceous vegetation and residential, have none.

### Interpretation

These are readings of the images, not measurements.

- **Vegetation and farmland:** these classes look alike in RGB at 10 m per pixel. Without near-infrared bands or the season, some of these tiles may not be separable from the image alone.
- **Highway and river:** in four of the six errors (`Highway_848`, `Highway_1349`, `River_280`, `River_2181`) the tile appears to show both a road and water. One label per tile cannot describe these, so they look more like ambiguous tiles than plain model failures.
- **Herbaceous vegetation predicted as sea/lake:** both tiles are very dark, blue and almost featureless.
- Some labels may themselves be debatable. No labels were checked or changed.

## 2. Grad-CAM

### Method

- **Layer:** `layer4`, the last convolutional stage of ResNet-18, taken after its final residual addition and ReLU. With the model's 128-pixel input it has only 4×4 cells, each covering 16×16 original pixels.
- **Comparison:** the error gallery also shows `layer3` (8×8 cells). The team's input-size decision record suggested starting there because it is finer, but its features are further from the final decision.
- **Scale:** each heatmap is divided by its own maximum, so colors cannot be compared between tiles.
- **Tiles:** all 40 errors, plus two correct tiles per class: the one with median confidence and the one with the lowest. The choice follows fixed rules.
- **Check:** only these 60 tiles were run through the model. Their outputs match the saved test outputs to within 0.00002.

### Correctly classified tiles

![Grad-CAM for correct tiles](gradcam_correct.jpg)

### Misclassified tiles

![Grad-CAM for errors](gradcam_errors.jpg)

The six pairs with at least three errors are shown, with the most confident error in each direction. Heatmaps for all 40 errors are in `gradcam/misclassified/`.

### Observed results

| Check on the 60 tiles | `layer4` | `layer3` |
|---|---:|---:|
| Heatmap peaks in the central quarter of the tile (25% if position did not matter) | 97% | 17% |
| Same, after wrapping each tile around by half its size | 80% | 12% |

Wrapping moves what was in the center to the edges. The `layer4` peak mostly stays in the middle anyway, so its position is largely a property of the network and not of the image.

| Weights replaced with random values | Median correlation with the real `layer4` heatmap |
|---|---:|
| Final classifier only | 0.40 |
| Classifier and `layer4` | -0.01 |
| All layers | 0.05 |

The heatmaps do depend on the trained weights, which is the project's sanity requirement for Grad-CAM. Replacing only the classifier leaves a moderate correlation, so part of each `layer4` map is not specific to the class. Each row uses five random seeds. Maps that came out flat have no correlation and were left out (36%, 13% and 20% of cases).

### Interpretation

- A bright center is not evidence that the model looked at the object there. Uniform sea and forest tiles show the same blob.
- Departures from the central pattern are more informative. In the least confident sea/lake tile, for example, the highlighted area is open water and the corner with land is dark. This is one example, not a tested finding.
- In several errors the true-class and predicted-class overlays cover much the same area. This fits a model weighing two classes on the same evidence, but a 4×4 map cannot establish it.

## 3. Limitations

- **Few errors:** with 40 errors, most pair counts are between 1 and 7. The order of the pairs could easily change on another sample, and it does differ between validation and test.
- **One model:** this is a single training run (seed 0). Other seeds may make different errors.
- **Grad-CAM does not prove how the model reasons.** It shows where one class score is sensitive, at a coarse scale and with the center bias measured above.
- **Image readings are subjective:** one pass over the tiles, with no expert review or ground check.
- **Scope:** EuroSAT covers Europe, in RGB only, without locations or dates. Nearby tiles may sit in both training and test sets, so errors on new regions are likely to be more frequent and may look different.
- **No tuning from this analysis:** these are test-set findings. Using them to change this model would make the reported test score invalid for the changed model.

## Files

| File | Content |
|---|---|
| `gradcam_correct.jpg`, `gradcam_errors.jpg` | Grad-CAM galleries. The script also writes full-resolution PNG versions, which are not in Git. |
| `gradcam/<group>/<tile>/` | `original.png`, `heatmap.png`, `overlay.png` and a labeled `panel.png` for each of the 60 tiles |
| `misclassified_gallery.png`, `misclassified.csv` | All 40 errors, ordered by true and predicted class |
| `per_class_errors.png`, `per_class_errors.csv` | Errors per class |
| `confusion_patterns.png`, `confusion_pairs.csv`, `confusion_directions.csv` | Confusion patterns |
| `gradcam_tiles.csv` | Which tiles have heatmaps, why, and how closely the outputs match |
| `summary.json` | Similarity shares, Grad-CAM checks and model identity |

To regenerate everything except this report, run from the repository root:

```
.venv\Scripts\python scripts\analyze_failures.py
```
