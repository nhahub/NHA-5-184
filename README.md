# RetinoGrade AI — Intelligent Diabetic Retinopathy Grading and Quality Assurance System

**Diabetic retinopathy (DR) grading from retinal fundus photos, with explainability and quality assurance.**
Graduation project of the Digital Egypt Pioneers Initiative (DEPI), track *AI & Data Science (Microsoft ML)*, Round 5.

> ⚠️ **Decision-support / screening-triage research prototype — not a diagnostic device.** Every output must be reviewed by a qualified eye-care professional.

## Project overview

Diabetic Retinopathy is a diabetes-related eye disease that can lead to vision loss if not detected and managed early. This project develops an automated, explainable pipeline (Deep Learning + Explainable AI) that:

1. checks the quality of the input retinal image;
2. rejects ungradable or low-quality images;
3. classifies gradable images into one of five DR grades (0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 Proliferative);
4. provides the model's prediction confidence, plus *referable* (grade ≥ 2) and *sight-threatening* (grade ≥ 3) flags;
5. uses Grad-CAM to highlight the image regions that contributed to the prediction.

Step 3–4 are done (model v2 below). Steps 1–2 (quality gate on EyeQ) and 5 (Grad-CAM on v2) are the next milestones.

## Current model (v2, frozen 2026-11-21)

One **EfficientNetB0** with a 5-class softmax, **384×384** input, trained on **APTOS 2019 + 8,000 EyePACS** images. v2 was scored **once** on each test set below, after its settings were frozen:

| Test set (no v2 model trained on it or was tuned on it) | QWK | Accuracy | Referable AUC | Sight-threatening AUC |
|---|---|---|---|---|
| **APTOS 2019 held-out, 733 images** | **0.898** | **83.8%** | 0.985 | 0.945 |
| EyePACS test patients, 3,428 images | 0.669 | 73.8% | 0.907 | 0.970 |
| IDRiD (India), 516 images | 0.714 | 51.2% | 0.946 | 0.916 |

The previous version (v1, a two-model cascade at 224px, now in [`archive/v1/`](archive/v1)) scored QWK 0.840 / 78.3% on the same 733 APTOS images. The improvement is **+0.058 QWK** [95% CI +0.034, +0.093].
Caveat: the 733 APTOS images were v1's validation set, and v2 started from some v1 settings, so the APTOS score may be slightly optimistic. EyePACS test patients and IDRiD have no such link.
Full report: [`docs/v2_model_report.md`](docs/v2_model_report.md) · all experiments: [`docs/experiments.md`](docs/experiments.md) · test tables: [`docs/test_results.md`](docs/test_results.md).

## Repository layout

One folder per part of the system; each has its own README.

```
DR_Classification/          the grading model (grade 0-4)                       → README.md
  retinograde_inference.py    load the model, prepare a photo (preprocess_rgb), predict, decision rules
  data/aptos_v2.py            reading the prepared training images, augmentation
  training/train.py           the final model's training recipe (384 px, APTOS + EyePACS)
  evaluation/                 metrics (QWK, sensitivity, AUC, CIs), the one-time test, thresholds, calibration
  model_io.py                 how to load a trained model safely
Quality_Gate/               the image-quality model (Good / Usable / Reject)    → README.md
Explainability/             Grad-CAM heatmaps and their check against IDRiD lesion masks → README.md
Backend_API/                FastAPI: runs both models for one photo (API.py, pipeline.py, review.py) → README.md
Streamlit_App/              the web page that shows the API's answer           → README.md
models/                     the two model files the app needs
Notebooks/                  DR_Training / DR_Testing: training and test results with charts;
                            the team's exploration notebooks; the Colab run of the final model
experiments/                one-off analyses behind docs/experiments.md (history, kept unchanged)
kaggle/                     private Kaggle GPU/CPU jobs (data build, training, final test)
tests/                      automatic tests (python -m pytest)
docs/                       v2 report, experiment log, frozen settings, test results, component pages
data/  notion/              where the datasets live (not in the repo); task-board export
archive/                    v1 (two-model cascade) and old plans; not used by v2
```

How one photo flows through the system:
`Streamlit_App` → `Backend_API` → `Quality_Gate` (is the photo good enough?) → `DR_Classification` (grade and flags)
→ `Explainability` (heatmap) → back to the page.

## Links

- Datasets: [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) · [EyePACS 2015 (224px mirror)](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-2015-data-colored-resized) · [EyePACS 2015 (hi-res mirror)](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized) · [IDRiD](https://www.kaggle.com/datasets/aaryapatel98/indian-diabetic-retinopathy-image-dataset). Details in [`data/README.md`](data/README.md).
- Team task board (Notion): [Diabetic Retinopathy Project — Task Board](https://app.notion.com/p/Diabetic-Retinopathy-Project-Task-Board-3e1a4e61702980ef972cd3df4d63dd66)

## Quick start (local, no GPU, no data)

Requires Python 3.11 or newer.

```bash
git clone https://github.com/OmarAshour1/Diabetic-Retinopathy-Project.git
cd Diabetic-Retinopathy-Project
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements-local.txt
python -m pytest              # 83 tests, all synthetic data (32 more run where TensorFlow and FastAPI are installed)
```

Training and evaluation run on **Kaggle** (private jobs), not on a laptop. See [`kaggle/README.md`](kaggle/README.md). `requirements.txt` pins the Kaggle environment (TensorFlow 2.21.0 / Keras 3.13.2), which the saved models need.

Re-create the analysis tables from downloaded results (CPU, seconds):

```bash
python DR_Classification/evaluation/report.py --runs kaggle/runs          # results block in docs/experiments.md
python DR_Classification/evaluation/final_test.py --preds kaggle/runs/rg-final-test-cpu/final_test_preds.npz
```

## Demo app (CPU)

```bash
pip install -r requirements-app.txt              # TensorFlow 2.21 + FastAPI + Streamlit (Python 3.11-3.13)
# both model files come with the clone (models/), then, from the project folder:
uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000     # terminal 1: the API (the only place the models run)
streamlit run Streamlit_App/streamlit_app.py               # terminal 2: the page, localhost only
```
The two model files the app needs are in [`models/`](models/README.md). Details: [`docs/components/app.md`](docs/components/app.md) and [`docs/components/api.md`](docs/components/api.md). Components: [inference](docs/components/inference.md) · [Grad-CAM](docs/components/gradcam.md) · [quality gate](docs/components/quality_gate.md) · [calibration & review](docs/components/calibration_review.md).

## Data and rules

- **Nothing in this repo contains images or datasets.** The only model files are the two the app needs (`models/`) and the archived v1 file. APTOS 2019 and EyePACS are Kaggle competition data (non-commercial, **no redistribution**). They are used only inside private Kaggle jobs. See [`data/README.md`](data/README.md).
- Models live as private Kaggle outputs / datasets ([`models/README.md`](models/README.md)).
- Never commit credentials. The Kaggle token stays in `~/.kaggle/`; for Colab it is typed at runtime and deleted.

## Status

| Milestone | Status |
|---|---|
| M1 Data collection, preprocessing, EDA | done |
| M2 DR severity model + evaluation | **done (v2 frozen, tested)** · image-quality gate (EyeQ) done ([component](docs/components/quality_gate.md)) |
| M3 Grad-CAM + IDRiD validation, EyePACS generalization, Azure | **done** (Grad-CAM + IDRiD on v2, [component](docs/components/gradcam.md)); EyePACS done · Azure not started |
| M4 MLflow, Streamlit, monitoring | **Streamlit demo app done** (headless-tested) · MLflow, monitoring not started |
| M5 Documentation and presentation | in progress |

Note: `DR_Classification/retinograde_inference.py` runs model **v2** at 384px with the same output keys as v1 ([`docs/components/inference.md`](docs/components/inference.md)). Live status: [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Team

Omar Khaled Mohamed Nasr (team leader) · Omar Ashour Ragheb Abdelkarim · Eyad Tamer Amin Zayed Zayed · Omar Ibrahim Hussein Hussein Tibah · Ahmed Samy Soliman Atia · Yahia Salah Eldeen Fahmy.

*Parts of the code, experiments and documentation were produced with the help of an AI coding assistant and reviewed by the team.*
