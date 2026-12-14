# LandLens — CRISP-DM Phase 6: Deployment

| Field | Value |
|---|---|
| **Project** | LandLens: Land-Use Classification from Satellite Imagery |
| **CRISP-DM Phase** | 6 of 6 — Deployment |
| **Version** | 1.0 |
| **Date** | 2026-12-13 |
| **Author** | LandLens team |
| **Status** | Draft for review |
| **Related** | [README](../../README.md) · [CRISP-DM Index](README.md) · [Evaluation](05-evaluation.md) · [Vertex AI guide](../../cloud/vertex_ai/README.md) · [Cloud results](../../results/cloud/README.md) |

---

## 1. Summary

LandLens has two deployed parts, and they are deliberately separate:

| Part | Where | Purpose |
|---|---|---|
| **Inference** | [Gradio app in a Hugging Face Space](https://huggingface.co/spaces/arsalanmsyed/landlens) | Classify an uploaded tile with the final, frozen model |
| **Retraining** | Pipeline on Google Cloud Vertex AI | Train and validate a new model on a GPU when asked |

```mermaid
flowchart LR
    U[Visitor uploads a tile] --> A[Gradio app]
    M[(Final checkpoint, checked by SHA-256)] --> A
    C[(Frozen T and τ)] --> A
    A --> R[Class, 10 probabilities, Unsure label, Grad-CAM]
    L[launch.py --submit] --> P[Prepare data] --> T[Train on T4 GPU] --> E[Evaluate on validation] --> X[Export]
    T --> B[TensorBoard]
    X --> G[(Cloud Storage, one folder per run)]
    G -. a person decides .-> M
```

A newly trained model is never published automatically.

## 2. Web app

| Input | Output |
|---|---|
| One PNG or JPG, 32 to 4,096 pixels per side, at most 10 MB | Predicted class, all 10 probabilities, "Unsure" label, Grad-CAM heatmap |

An image is cropped to a square, resized to 64×64 and then processed exactly like the evaluation tiles. The steps are described in the [README](../../README.md#classify-a-tile).

Safeguards:

- The app refuses to start if the checkpoint's SHA-256 or the calibration values differ from the frozen ones.
- Broken files and unsupported formats get a clear message instead of a prediction.
- Uploads are deleted after about 10 minutes and are never used for training.

## 3. Retraining pipeline

One command runs four steps: prepare the data, train on a GPU, evaluate on the validation split, and export the results. Each run gets its own Cloud Storage folder, so earlier runs are never overwritten. The pipeline cannot score the test split.

It has run twice on Vertex AI with a Tesla T4. **Both scores are validation scores**, and neither model is used in the app.

| Run | Setup | Accuracy | Macro F1 | Training job | Whole pipeline |
|---|---|---:|---:|---:|---:|
| Smoke test | SmallCNN, 10% of data, 2 epochs | 0.7222 | 0.7080 | 3 min | 45 min, mostly waiting |
| Full run | ResNet-18 pretrained, 100% of data, batch size 128 | 0.9904 | 0.9901 | 14 min | 26 min |

![Training curves of the full Vertex AI run](../../results/cloud/resnet18_training.png)

![The same run in TensorBoard](../../results/tensorboard/tensorboard_vertex_ai.png)

The full run stopped after epoch 25 and kept epoch 20. Its validation score differs from the final model's by two tiles. That shows the pipeline works. It does not show that the cloud model is better. The estimated cost of both runs together is about $0.30.

## 4. Serving targets from Phase 1

| Target | Status |
|---|---|
| Model file ≤ 50 MB | Met: about 45 MB |
| Prediction p95 ≤ 100 ms, with Grad-CAM ≤ 300 ms, on 2 CPUs | Not measured on the public host. On a laptop CPU with 2 threads, the network alone took 13.7 ms, and 43.4 ms with the backward pass that Grad-CAM needs (p95, [ADR 0001](../adr/0001-resnet18-input-size.md)). |
| Page response ≤ 1.5 s, cold start ≤ 30 s, memory ≤ 1 GB | Not formally measured |

## 5. Monitoring and maintenance

There is no automatic monitoring or scheduled retraining; for a course demo it would add cost without much benefit. To update the model:

1. Run the pipeline and compare its **validation** score with the current model's (macro F1 0.9897).
2. If it is better, choose a new T and τ on validation data.
3. Score the test split once, after everything is frozen.
4. Update the checkpoint, its SHA-256 and the calibration together, rebuild the Space package and run its tests.

The test split has now been used once. Choosing between several new models with it would make its score unreliable.

## 6. Known issues and risks

- **Other images.** The model only knows 10 European land-use classes and can be confidently wrong on anything else.
- **Missing cloud log lines.** Output printed by the training container did not appear in Cloud Logging in either run; the cause is unknown. Metrics, TensorBoard and all result files were saved correctly.
- **Cost.** Google budget alerts send a message but do not stop spending. Nothing in the pipeline keeps a GPU running after a job ends.

## 7. Files

| What | Where |
|---|---|
| App and inference code | [scripts/app.py](../../scripts/app.py), [src/landlens/inference.py](../../src/landlens/inference.py) |
| Published model | [arsalanmsyed/landlens-model](https://huggingface.co/arsalanmsyed/landlens-model) |
| Hugging Face Space package | [deploy/huggingface-space/](../../deploy/huggingface-space/) |
| Frozen calibration | [calibration/calibration_frozen.json](../../calibration/calibration_frozen.json) |
| Vertex AI pipeline | [cloud/vertex_ai/](../../cloud/vertex_ai/README.md) |
| Results of both cloud runs | [results/cloud/](../../results/cloud/README.md) |
