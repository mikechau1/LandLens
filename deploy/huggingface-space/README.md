---
title: LandLens
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
suggested_hardware: cpu-basic
short_description: Land-use classes for EuroSAT-style satellite tiles
pinned: false
---

# LandLens

Upload a satellite tile, or click a sample, to get its land-use category, a calibrated confidence
and an approximate Grad-CAM heatmap.

## What it is for
- **Input:** EuroSAT-style tiles: Sentinel-2, true color, 64×64 pixels, about 640 m across, Europe.
- **Output:** one of 10 categories: annual crop, forest, herbaceous vegetation, highway, industrial
  buildings, pasture, permanent crop, residential buildings, river, sea and lake.
- **Model:** ResNet-18, pretrained on ImageNet and fine-tuned on EuroSAT RGB. Test accuracy is 0.990
  and macro F1 is 0.990 on 4,050 held-out EuroSAT tiles.

## Limits
- It is not a general-purpose photo classifier. It always picks one of its 10 categories.
- It does not detect unsuitable images, and can be confident and wrong about them.
- An "Unsure" result is still a predicted category. The warning means the calibrated confidence was
  below the fixed threshold of 0.988838, so check the image yourself.
- The heatmap shows roughly what the model was sensitive to. It does not prove how it reached its answer.
- Do not use it for legal, safety or planning decisions.

## Privacy
Images are used only to produce the result. They are deleted after about 10 minutes. Analytics, run
history and sharing are switched off in the app.

## Setup for the Space owner
Set these under **Settings → Variables and secrets** as **variables** (not secrets):

| Variable | Value |
|---|---|
| `LANDLENS_MODEL_REPO_ID` | Public model repository that contains `best.pt`, as `owner/name` |
| `LANDLENS_MODEL_REVISION` | Full commit hash in that repository (recommended) |

The app checks the SHA-256 of `best.pt` at startup and stops if it is not the expected file.

## Credits
Sample tiles come from the EuroSAT validation split (Helber et al., 2019; MIT license).
Contains modified Copernicus Sentinel data [2015–2018].
