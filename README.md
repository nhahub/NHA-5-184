# RetinoGrade AI

**Diabetic retinopathy grading from retinal photos, with an image-quality check and visual explanations.**

Graduation project of the Digital Egypt Pioneers Initiative (DEPI), track *AI & Data Science (Microsoft Machine Learning)*, Round 5.

> ⚠️ **Research prototype for screening support. It is not a diagnostic device.** Every result must be reviewed by a qualified eye-care professional.

---

## Contents

1. [What it does](#what-it-does)
2. [Results](#results)
3. [How it works](#how-it-works)
4. [How we kept the numbers honest](#how-we-kept-the-numbers-honest)
5. [Run it](#run-it)
6. [Repository layout](#repository-layout)
7. [Data and privacy](#data-and-privacy)
8. [Project status](#project-status)
9. [Limitations](#limitations)
10. [Team](#team)

---

## What it does

Diabetic retinopathy (DR) is damage to the retina caused by diabetes. It is a leading cause of preventable blindness, and early screening can prevent most of that vision loss. RetinoGrade AI takes one fundus photo and returns:

| Output | Meaning |
|---|---|
| **Image quality** | Good, Usable or Reject. A rejected photo gets no grade, only a request for a new photo. |
| **DR grade (0–4)** | 0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 Proliferative |
| **Referable flag** | The model's probability of grade ≥ 2 is at or above 0.327: refer to an eye specialist. |
| **Sight-threatening flag** | The model's probability of grade ≥ 3 is at or above 0.028: urgent. |
| **Confidence** | The model's confidence, plus a "needs human review" notice for difficult photos. |
| **Grad-CAM heatmap** | The regions of the photo that pushed the model towards referral. |

```mermaid
flowchart LR
    A[Fundus photo] --> B{Quality gate<br/>Good / Usable / Reject}
    B -- Reject --> R[Ask for a new photo<br/>no grade]
    B -- Good / Usable --> C[Preprocessing<br/>crop, pad, resize 384, CLAHE]
    C --> D[Grading model<br/>EfficientNetB0, 5 grades]
    D --> E[Grade, flags,<br/>confidence, review notice]
    D --> F[Grad-CAM heatmap]
```

---

## Results

The final model, **B384-mix-v2**, was frozen on 21 Nov 2026 (commit `86f7381`) and then scored **once** on each test set. It never trained on these images, and none of its settings were chosen with them.

| Test set | Photos | QWK | Accuracy | Referable AUC | Sight-threatening AUC |
|---|---|---|---|---|---|
| **APTOS 2019, held-out** | 733 | **0.898** | **83.8%** | 0.985 | 0.945 |
| EyePACS, held-out patients | 3,428 | 0.669 | 73.8% | 0.907 | 0.970 |
| IDRiD (India, external) | 516 | 0.714 | 51.2% | 0.946 | 0.916 |

- **QWK** (quadratic weighted kappa) measures how closely the predicted grade agrees with the doctor's grade, and it penalises far-off grades more than near misses. It is the main metric.
- **Against the first version (v1):** on the same 733 APTOS photos, v1 scored QWK 0.840, so v2 adds **+0.058** (95% CI +0.034 to +0.093). v1 was a two-model cascade at 224 px and is kept in [`archive/v1/`](archive/v1).
- **Quality gate:** **94.2%** accuracy on 1,199 photos of patients it never saw. It stops 89% of the photos rated Reject and wrongly refuses 1.2% of the gradable ones.
- **Grad-CAM check on IDRiD lesion masks:** the hottest point of the heatmap lands on a real lesion in **32.1%** of photos. Chance would give 4.8%.

**Full technical report (PDF):** [docs/report/RetinoGrade_AI_Technical_Report.pdf](docs/report/RetinoGrade_AI_Technical_Report.pdf)

Full tables: [`docs/test_results.md`](docs/test_results.md) · model report: [`docs/v2_model_report.md`](docs/v2_model_report.md) · every experiment: [`docs/experiments.md`](docs/experiments.md)

---

## How it works

### 1. Preprocessing ([`retinograde_inference.py`](DR_Classification/retinograde_inference.py), `preprocess_rgb`)
Training and the app run the same function, so the model always sees photos prepared the way it was trained on. A test on 120 photos confirmed both paths give bit-identical inputs.

1. Crop the black background: keep the pixels brighter than 10 and crop to the largest shape.
2. Crop a white frame, only if the crop keeps at least 70% of the area. This rule stops a half-eye crop.
3. Pad to a square with black, so the eye is not stretched.
4. Resize to 384 × 384.
5. Apply CLAHE (contrast-limited adaptive histogram equalisation) to the lightness channel, with clip 2.0 and 8 × 8 tiles.

### 2. Grading model ([`training/train.py`](DR_Classification/training/train.py))
```
384×384×3 → EfficientNetB0 (ImageNet weights) → 12×12×1280 → global average pooling → dropout 0.3 → dense softmax (5 grades)
```
- About 4.06 million parameters.
- **Data:** 2,879 APTOS photos plus 8,000 EyePACS photos, balanced across grades.
  - The EyePACS photos teach the model to handle other cameras and clinics. They raised EyePACS QWK from 0.43 to 0.69 and cost about 0.01 QWK on APTOS.
- **Two training phases:**
  1. 3 epochs with the backbone frozen, learning rate 1e-3, so only the new last layer learns.
  2. Up to 15 epochs fine-tuning the whole backbone, with the learning rate starting at 1e-4 and falling on a cosine curve. BatchNorm layers stay frozen.
- **Class imbalance:** rare grades get a larger weight, equal to the square root of the balanced class weight.
- **Augmentation, during training only:** flips, quarter turns and small brightness and contrast changes, applied inside the retina only.

### 3. Quality gate ([`Quality_Gate/`](Quality_Gate))
- A second EfficientNetB0, at 224 px, trained on the **EyeQ** quality labels for EyePACS photos (Good / Usable / Reject).
- It runs without CLAHE, because CLAHE would hide exactly the darkness and blur it has to detect.
- On photos rated Reject, the grading model makes about **4×** as many far-off errors (23.6% vs 5.6%). That is why the app refuses to grade them.

### 4. Explanation ([`Explainability/gradcam.py`](Explainability/gradcam.py))
- Grad-CAM works on the backbone's last convolution layer. Its 12 × 12 map is enlarged to 384 × 384 and drawn over the photo.
- A sanity check confirmed that the heatmap changes completely when the model's weights are randomised.

### 5. API and web app ([`Backend_API/`](Backend_API), [`Streamlit_App/`](Streamlit_App))
- A FastAPI server is the only place the models run. It answers `POST /predict` with the quality verdict, grade, flags, confidence, review notice and heatmap.
- The Streamlit page only displays that answer.

---

## How we kept the numbers honest

1. **Choices only on cross-validation:**
   - Every decision used 5-fold cross-validation on the training pool: model type, image size (224 vs 384), data mix and number of epochs.
   - The folds are stratified and grouped, so near-duplicate photos never sit in two folds.
2. **Leak removed:** 50 training photos that were near-copies of test photos were dropped.
3. **Patient-level split for EyePACS:** both eyes of a patient are always on the same side of the split.
4. **Decision rules set in advance:**
   - A change was adopted only if it beat the run-to-run noise, measured over 3 seeds.
   - Example: 384 px gained +0.016 QWK, with a 95% CI of +0.009 to +0.023.
5. **Frozen before testing:**
   - The model, the grade rule and the thresholds were committed before any test photo was scored.
   - The thresholds were set on EyePACS development patients, never on a test set.
6. **One-shot test:** each test set was scored once, after the freeze.

---

## Run it

Requires **Python 3.11–3.13**. No GPU and no dataset are needed.

```bash
git clone https://github.com/OmarAshour1/Diabetic-Retinopathy-Project.git
cd Diabetic-Retinopathy-Project
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux / macOS: source .venv/bin/activate
```

**Run the tests**
```bash
pip install -r requirements-local.txt
python -m pytest
```
The tests use synthetic data. Tests that need TensorFlow or FastAPI skip themselves when those packages are not installed.

**Run the demo app on CPU** (both model files come with the clone, in [`models/`](models/README.md))
```bash
pip install -r requirements-app.txt                                  # TensorFlow 2.21, FastAPI, Streamlit
uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000              # terminal 1: the API
streamlit run Streamlit_App/streamlit_app.py                          # terminal 2: the web page
```
- **Try the API without the page:** open http://127.0.0.1:8000/docs, or send a photo:
  ```bash
  curl -F "file=@eye.jpg" "http://127.0.0.1:8000/predict?heatmap=referable"
  ```
- **Speed:** about 0.8 s per photo, heatmap included, on a laptop CPU.
- **Local only:** both servers listen on this computer only.

**Or run everything in one Docker container** (needs [Docker Desktop](https://www.docker.com/products/docker-desktop/), nothing else)
```bash
docker build -t retinograde-ai .
docker run --rm -p 127.0.0.1:8501:8501 retinograde-ai                 # then open http://localhost:8501
```
The container holds the API, the page and both models, and only the page is reachable from outside. It is ready about 10 seconds after start. See [`docs/deployment.md`](docs/deployment.md) for the settings and how we tested it.

**Training** ran on Kaggle and Colab GPUs, not on a laptop; see [`kaggle/README.md`](kaggle/README.md) and [`Notebooks/colab_final_model.ipynb`](Notebooks/colab_final_model.ipynb). `requirements.txt` pins the training environment (TensorFlow 2.21.0, Keras 3.13.2), which the saved models need.

More detail for each component: [inference](docs/components/inference.md) · [quality gate](docs/components/quality_gate.md) · [Grad-CAM](docs/components/gradcam.md) · [calibration and review](docs/components/calibration_review.md) · [API](docs/components/api.md) · [app](docs/components/app.md)

---

## Repository layout

Each folder has its own README.

```
DR_Classification/     the grading model
  retinograde_inference.py   prepare a photo (preprocess_rgb), load the model, predict, decision rules
  training/train.py          the training recipe of the final model
  data/aptos_v2.py           reading the prepared images, augmentation
  evaluation/                metrics (QWK, sensitivity, AUC, confidence intervals), final test, calibration
Quality_Gate/          the image-quality model (Good / Usable / Reject)
Explainability/        Grad-CAM and its check against IDRiD lesion masks
Backend_API/           FastAPI server: quality gate + grading + heatmap for one photo
Streamlit_App/         the web page that shows the API's answer
models/                the two model files the app needs
Dockerfile, docker/    one container with the API, the page and the models (docs/deployment.md)
Notebooks/             training and test notebooks with charts, the team's exploration, the Colab run
experiments/           the analyses behind docs/experiments.md
kaggle/                the Kaggle GPU/CPU jobs (data build, training, final test)
tests/                 automatic tests (pytest)
docs/                  technical report (PDF), model report, experiment log, frozen settings, test results, component pages
data/                  where the datasets come from (no images in the repo)
archive/               version 1 and older plans (not used by the current model)
```

---

## Data and privacy

| Dataset | Use | Link |
|---|---|---|
| APTOS 2019 (3,662 photos) | training, cross-validation, held-out test | [Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection) |
| EyePACS 2015 | mixed training, thresholds, held-out test patients | [Kaggle competition](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| EyeQ | quality labels for EyePACS photos | [GitHub](https://github.com/HzFu/EyeQ) |
| IDRiD (516 photos, lesion masks) | external test, Grad-CAM check | [IDRiD](https://idrid.grand-challenge.org/) |

- **No images or datasets are stored in this repository.**
  - APTOS and EyePACS are competition data: non-commercial use only, and no redistribution.
  - They were used only inside private Kaggle jobs. See [`data/README.md`](data/README.md).
- **No credentials are stored in this repository.**

---

## Project status

We have finished everything we planned for the course except the cloud and MLOps parts, which we left for later.

| Milestone | Where we are |
|---|---|
| M1 Data collection, preprocessing, exploration | ✅ Done. Four datasets cleaned, audited and split, with one shared preprocessing step |
| M2 Grading model and quality gate, with evaluation | ✅ Done. Model v2 was frozen and tested once; the quality gate is trained and checked |
| M3 Grad-CAM with IDRiD validation, EyePACS generalisation | ✅ Done. Heatmaps were checked against expert lesion masks, and the model was tested on patients from other countries |
| M3 Deployment on Microsoft Azure | 🔄 In progress. The app now runs as one [Docker container](docs/deployment.md), tested on a laptop with the same answers. Putting it on Azure is the next step |
| M4 Web app and API | ✅ Done. It runs on a laptop, and the app gives the same answers we evaluated |
| M4 MLflow tracking, monitoring | ⏳ Not started. Every run is logged in [`docs/experiments.md`](docs/experiments.md), ready to move to MLflow |
| M5 Documentation and presentation | ✅ Done. The [technical report](docs/report/RetinoGrade_AI_Technical_Report.pdf) is written and the final presentation is ready |

The status of each part is in [`docs/PROGRESS.md`](docs/PROGRESS.md).

---

## Limitations

- **Weak on mild and severe grades:** grade 1 recall is 0.68 on APTOS and 0.22 on EyePACS; grade 3 recall is 0.26–0.36. The model is strongest at the screening question "refer or not".
- **Lower scores on other cameras:** results drop on EyePACS and IDRiD, so new clinics need their own check before use.
- **Many false alarms from the sight-threatening flag:**
  - The flag is tuned to miss few cases, so it raises many alarms.
  - On EyePACS-like data, about 96 of every 1,000 people screened get a false alarm.
- **Quality labels from one source only:** the gate learned from EyePACS photos only.
- **Optimistic APTOS score:** the 733 APTOS test photos were v1's validation set, so the APTOS test score may be slightly optimistic. The EyePACS and IDRiD scores have no such link.
- **Local prototype only:** no login, no HTTPS, no data storage.

---

## Team

| Name | Role |
|---|---|
| Omar Khaled Mohamed Nasr | Team leader |
| Omar Ashour Ragheb Abdelkarim | Member |
| Eyad Tamer Amin Zayed Zayed | Member |
| Omar Ibrahim Hussein Hussein Tibah | Member |
| Ahmed Samy Soliman Atia | Member |
| Yahia Salah Eldeen Fahmy | Member |

Task board (Notion): [Diabetic Retinopathy Project — Task Board](https://app.notion.com/p/Diabetic-Retinopathy-Project-Task-Board-3e1a4e61702980ef972cd3df4d63dd66)
