# Vertex AI runs (validation only)

Saved outputs of the two runs of the [retraining pipeline](../../cloud/vertex_ai/README.md) on Google Cloud, each on one Tesla T4.

> **These are not the final model's results.** Both runs were scored on the **validation** split. Neither touched the test split, and neither model is used in the web app. The final model's test results are in [results/evaluation](../evaluation/) and the [evaluation document](../../docs/crisp-dm/05-evaluation.md).

| | `smallcnn-smoke` | `resnet18-full` |
|---|---|---|
| Run ID | `landlens-20261214-002536-6e3661` | `landlens-20261214-012607-68ee15` |
| Purpose | Check that the pipeline works | One full retraining |
| Model | SmallCNN from scratch | ResNet-18, ImageNet weights |
| Training data | 10% | 100% |
| Batch size | 64 | 128 |
| Epochs run / best | 2 / 2 | 25 / 20 |
| Validation accuracy | 0.7222 | 0.9904 |
| Validation macro F1 | 0.7080 | 0.9901 |

![Training curves of the ResNet-18 run](resnet18_training.png)

## Execution record
All four steps finished successfully in both runs. Times are from the Vertex AI job records ([vertex_jobs.json](vertex_jobs.json)):

| Step | Machine | Smoke test | Full run |
|---|---|---:|---:|
| Prepare data | 4 CPUs (`e2-standard-4`) | 1 min 3 s | 1 min 19 s |
| **Train** | **1 NVIDIA Tesla T4** (`n1-standard-4`) | **2 min 37 s** | **14 min 11 s** |
| Evaluate on validation | 4 CPUs | 4 min 8 s | 3 min 26 s |
| Export results | 4 CPUs | 13 s | 5 s |

These times leave out the wait for machines.

## Notes
The final model was trained on Kaggle with batch size 64, so the full cloud run is not an exact repeat of it.

Each folder holds `run.json` (settings, data checksums, scores), the training history and the validation metrics. Checkpoints stay in Cloud Storage. The TensorBoard logs are in [results/tensorboard](../tensorboard/README.md).
