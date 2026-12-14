# Retraining on Vertex AI

One command trains LandLens once on Google Cloud, scores the result on the **validation** split and saves everything in its own Cloud Storage folder. Nothing starts without `--submit`.

```
launch.py ──► gs://BUCKET/landlens/runs/<run-id>/

1 prepare   4 CPUs       download_data.py, then checks tiles, file list and split
2 train     Custom Job   train.py on one T4 GPU (or CPU), metrics streamed to TensorBoard
3 evaluate  4 CPUs       evaluate.py --split val
4 export    small CPU    copies results, writes run.json, shows metrics in the console
```

| File | Purpose |
|---|---|
| `launch.py` | Checks settings, compiles, shows the plan. Submits only with `--submit`. |
| `pipeline.py` | The four steps, their connections and the machine. |
| `steps.py` | What runs in the container: wrappers around the scripts in `scripts/`. |
| `Dockerfile`, `cloudbuild.yaml`, `.gcloudignore` | The training image. |
| `requirements.txt` | Packages for your computer. They need their own environment. |

## 1. Install and dry run (free, no account needed)
From the repository root in PowerShell:

```powershell
py -3.12 -m venv cloud\vertex_ai\.venv
$py = "cloud\vertex_ai\.venv\Scripts\python"
& $py -m pip install -r cloud\vertex_ai\requirements.txt

& $py cloud\vertex_ai\launch.py              # compile and show the plan
& $py -m pytest cloud\vertex_ai              # pipeline tests
.venv\Scripts\python -m pytest tests\test_vertex_steps.py   # container step tests
```

The compiled pipeline is written to `cloud\vertex_ai\build\`, which Git ignores.

## 2. Set up Google Cloud (once)
You need the [gcloud CLI](https://cloud.google.com/sdk/docs/install) and a project with billing. Set a budget alert first: **Billing → Budgets & alerts**.

```powershell
$project = "YOUR_PROJECT_ID"
$region  = "us-central1"
$bucket  = "$project-landlens"
$sa      = "landlens-pipeline@$project.iam.gserviceaccount.com"
$user    = "YOUR_GOOGLE_ACCOUNT"

gcloud auth login
gcloud auth application-default login
gcloud config set project $project
gcloud auth application-default set-quota-project $project

# APIs
gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com storage.googleapis.com compute.googleapis.com iam.googleapis.com

# Storage for results, and a repository for the training image
gcloud storage buckets create "gs://$bucket" --location=$region --uniform-bucket-level-access --public-access-prevention
gcloud artifacts repositories create landlens --repository-format=docker --location=$region

# TensorBoard. The last command prints the full resource name.
gcloud ai tensorboards create --display-name=landlens --region=$region
$tensorboard = gcloud ai tensorboards list --region=$region --filter="displayName=landlens" --format="value(name)"
$tensorboard
```

The pipeline runs as its own service account. No key file is needed.

```powershell
gcloud iam service-accounts create landlens-pipeline --display-name="LandLens pipeline"
gcloud projects add-iam-policy-binding $project --member="serviceAccount:$sa" --role="roles/aiplatform.user" --condition=None
gcloud storage buckets add-iam-policy-binding "gs://$bucket" --member="serviceAccount:$sa" --role="roles/storage.admin"
gcloud artifacts repositories add-iam-policy-binding landlens --location=$region --member="serviceAccount:$sa" --role="roles/artifactregistry.reader"

# The pipeline starts the training job as the same account, and you start the pipeline as it
gcloud iam service-accounts add-iam-policy-binding $sa --member="serviceAccount:$sa" --role="roles/iam.serviceAccountUser"
gcloud iam service-accounts add-iam-policy-binding $sa --member="user:$user" --role="roles/iam.serviceAccountUser"
```

| Who | Role | Where |
|---|---|---|
| Service account | Vertex AI User | project |
| Service account | Storage Admin | this bucket only |
| Service account | Artifact Registry Reader | this repository only |
| Service account | Service Account User | itself |
| You | Service Account User | the service account |
| You, if not project Owner | Vertex AI User, Storage Admin, Artifact Registry Writer, Cloud Build Editor | project |

**Check the GPU quota.** In **IAM & Admin → Quotas**, search for the custom training quotas for T4 GPUs and for CPUs in your region. If the T4 limit is 0, request 1 or use `--device cpu`. New and trial accounts may have very low limits.

## 3. Build the training image
Commit your changes first, so that the commit stored with each run describes the code exactly. With uncommitted changes the tag ends in `-dirty`.

```powershell
$commit = git rev-parse HEAD
if (git status --porcelain) { $commit += "-dirty" }
$image = "$region-docker.pkg.dev/$project/landlens/trainer:$commit"

gcloud builds submit . --config=cloud/vertex_ai/cloudbuild.yaml --ignore-file=cloud/vertex_ai/.gcloudignore --substitutions="_IMAGE=$image,_COMMIT=$commit"
```

This uploads only the source files on the list in `.gcloudignore`. Rebuild only when the code changes.

## 4. Launch
```powershell
$cloud = "--project", $project, "--region", $region, "--bucket", $bucket, "--image", $image, "--service-account", $sa, "--tensorboard", $tensorboard

& $py cloud\vertex_ai\launch.py @cloud             # dry run with your real settings
& $py cloud\vertex_ai\launch.py @cloud --submit    # starts ONE billed run
```

The defaults repeat the selected experiment: `configs/resnet18.yaml` plus early stopping after 5 epochs and, on the GPU, mixed precision.

| Option | Default |
|---|---|
| `--model` | `resnet18` (or `smallcnn`) |
| `--learning-rate`, `--batch-size`, `--epochs` | From the model's YAML file: 0.0003, 64, 30 |
| `--patience` | 5 (0 turns early stopping off) |
| `--train-fraction`, `--seed` | 1.0, 0 |
| `--device` | `gpu` (or `cpu`) |
| `--machine-type` | `n1-standard-4` with one T4; `n1-standard-8` for CPU |
| `--max-hours` | 2 (GPU), 12 (CPU) |

For a cheap first test of the whole pipeline, add `--model smallcnn --train-fraction 0.1 --epochs 2`.

## 5. Watch the run
- **Pipeline:** open the link that `launch.py` prints.
- **Training job:** **Vertex AI → Training → Custom jobs**, or:

```powershell
gcloud ai custom-jobs list --region=$region --limit=3
gcloud ai custom-jobs stream-logs JOB_ID --region=$region
```

- **TensorBoard:** open the training job and press **Open TensorBoard**. Event files are copied every 30 seconds, so loss, accuracy, macro F1 and ECE appear as epochs finish.

To stop a run, press **Cancel** on the pipeline page, then check that no job is left:

```powershell
gcloud ai custom-jobs list --region=$region --filter="state=JOB_STATE_RUNNING"
gcloud ai custom-jobs cancel JOB_ID --region=$region
```

## 6. Get the results
```
gs://BUCKET/landlens/runs/<run-id>/
  run.json      commit, seed, full configuration, checkpoint SHA-256, dataset hashes, validation metrics
  training/     best.pt, history.jsonl, config.yaml, meta.json, summary.json, TensorBoard events
  evaluation/   metrics.json, confusion_matrix.csv and .png, predictions.csv and .npz
  logs/         copy of the events for Vertex AI TensorBoard
  pipeline/     intermediate files, including the dataset archive
```

`run.json` is written last, so a folder without it is an unfinished run. A finished folder is never overwritten.

```powershell
$runId = "landlens-..."    # printed by launch.py
$run = "gs://$bucket/landlens/runs/$runId"
gcloud storage cat "$run/run.json"
New-Item -ItemType Directory -Force "artifacts\vertex\$runId" | Out-Null
gcloud storage cp --recursive "$run/run.json" "$run/training" "$run/evaluation" "artifacts\vertex\$runId"
```

A new checkpoint is **not** a replacement for the published model. The frozen temperature and threshold belong to the existing checkpoint, and the app refuses any other file.

## 7. Costs and clean-up
- **Training:** the only sizeable item. The selected run took 9 minutes of training on a T4. Google's [price page](https://cloud.google.com/vertex-ai/pricing) lists about $0.62 per hour for `n1-standard-4` with one T4 in `us-central1`. Expect well under $1 per run. The 2-hour limit caps training at about $1.25.
- **Also billed:** the three CPU steps, the pipeline run fee, the image build, and storage for the bucket, image and TensorBoard data. Check current prices on the same page.
- **Built-in limits:** one worker, one GPU, no retries, no schedule, no sweep, no deployment, no endpoint. The training machine is released when the job ends.
- **Storage remains until you delete it:**

```powershell
gcloud storage rm --recursive "$run/pipeline"     # intermediate files of one finished run

# Everything. Download results you want to keep first.
gcloud ai tensorboards delete $tensorboard --region=$region
gcloud artifacts repositories delete landlens --location=$region
gcloud storage rm --recursive "gs://$bucket"
gcloud iam service-accounts delete $sa
```

## Notes
- **Same data:** the pipeline stops if any tile differs from the dataset used in the completed experiments. The test tiles are part of that dataset, but no step scores them, and no option can select them.
- **Same settings, not identical weights:** PyTorch 2.7.1 is retained because it is the project's locked and tested version. Kaggle used 2.11.0 for the selected run, so expect similar, not bit-identical, results.
- **Commit:** Git is not in the image, so `meta.json` and `metrics.json` have no commit. Use `source_commit` in `run.json`.
- **A failed run starts again from the beginning.** Training is short, so there is no resume.
