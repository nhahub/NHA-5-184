# Component: RetinoGrade API (FastAPI)

**In short:** `Backend_API/API.py` is the only program that loads and runs the models. It takes one fundus photo and answers with the photo-quality verdict, the DR grade (0–4), the class probabilities, a calibrated confidence, the referable and sight-threatening flags, the "needs human review" notice and a Grad-CAM heatmap. The Streamlit page ([app.md](app.md)) only displays this answer. It is a **research prototype for decision support, not a medical device**; every answer carries the disclaimer.

The first version was written by a teammate (FastAPI backend in `nhahub/NHA-5-184`, extended in `omar-khaled67/DR-project-1.2`). On 2026-12-01 it was completed: it now uses the same verified code as the rest of the project (`Backend_API/pipeline.py`, `Backend_API/review.py`, `Explainability/gradcam.py`) and keeps the teammate's response keys (`quality`, `dr`, `gradcam`).

## How to run
From the project folder, with `requirements-app.txt` installed (both model files come with the clone, in `models/`; see `models/README.md`):
```bash
uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000
```
Wait for `Application startup complete` (the models load once, at start; a missing model file stops the start and names the file). Then open http://127.0.0.1:8000/docs to try it in the browser, or:
```bash
curl -F "file=@eye.jpg" "http://127.0.0.1:8000/predict?heatmap=referable"
```
`--host 127.0.0.1` keeps it on this computer only.

## Endpoints
| Method and path | What it returns |
|---|---|
| `GET /` | `{"message": "RetinoGrade AI API is running!"}` |
| `GET /health` | `{"status": "ok", "model": "B384-mix-v2", "quality_gate": true}` |
| `POST /predict` (form field `file`) `?heatmap=referable` (default), `pred` or `none` | the result below |

Result of `/predict` (probabilities, confidences and thresholds are **percentages**, 0–100):
- `quality`: `class` (Good / Usable / Reject), `action` (ok / warn / retake), `confidence`, `message`, `probabilities`. `null` means the quality model is missing and quality was **not** checked.
- `dr`: `predicted_class`, `predicted_grade`, `confidence` (raw), `confidence_calibrated`, `probabilities`, `referable`, `sight_threatening`, `p_referable`, `p_sight_threatening`, `thresholds`. **`null` when the photo is rejected**: no grade is given for a photo that cannot be judged.
- `review`: `needs_review` and its `reasons` (`Backend_API/review.py`).
- `gradcam`: `target`, `target_name`, `image` (heatmap over the prepared image) and `prepared_image`, as PNG data URLs, and `empty` (no region increased the score). `null` with `heatmap=none` or for a rejected photo.
- `filename`, `model_name`, `disclaimer`.

Bad input gets a clear message instead of a crash: empty file, not an image, over 60 megapixels (HTTP 400), over 25 MB (HTTP 413). A photo under 64 pixels is answered as Reject with no grade. Unexpected errors give HTTP 500 with a short message; the details go only to the server terminal.

## Evidence (2026-12-01, real models, laptop CPU)
- **Same numbers as the verified pipeline:** 9 EyePACS dev photos and 10 problem files sent to the API. Every grade, probability and quality label is equal to `RetinoPipeline` (largest probability difference 0.0000, prepared images bit-identical). The empty file, which crashed the first version (HTTP 500), now gets HTTP 400.
- **Through the page:** all 9 photos show the expected quality message, grade, calibrated confidence, flags and review notice (`test_photos/EXPECTED_RESULTS.txt`).
- `tests/test_api.py` (11 tests, TensorFlow environment): result keys and types, same numbers as the pipeline, heatmap choice, bad files, tiny photo, rejection by the real gate, no internal details in errors.
- Both servers started together; both listen on 127.0.0.1 only. About 0.8 s per photo with a heatmap on the laptop CPU.

## Why this design
- **One place runs the models.** The page, a test script or a later front end all get the same answer; the models load once and are reused.
- **Same code as the verified pipeline.** The API does not have its own copy of preprocessing, the gate or the thresholds, so it cannot drift from what was tested. (`PREPOCESSING.py` from the first version is still in the repo but no longer used by the API.)
- **No grade for a rejected photo**, and the flags and review rule use the raw probabilities with the frozen thresholds; the calibrated confidence is for display only.
- **The heatmap is part of the request**, so the page needs no TensorFlow. `heatmap=none` skips it when only numbers are needed.
- **Percentages** were kept because the teammate's first version used them.

## Limits
- One photo per request; no accounts, no storage, no HTTPS. It is meant for this computer only, not for the internet.
- Calibration and the review rule are proposals awaiting the team's decision (`docs/components/calibration_review.md`).

## Five examiner questions
1. **Why an API at all, if Streamlit could run the model?** So the model runs in one place: any client gets the same answer, and the page stays simple. It is also the part that would be deployed to a server later.
2. **What happens if someone sends a non-image or a huge file?** The API refuses it with a clear message (HTTP 400 or 413) before running any model.
3. **How do you know the API gives the same result as your tested model?** It calls the same functions, and on 19 files its grades and probabilities were identical to the tested pipeline.
4. **Why is there no grade for a rejected photo?** The grading model is much less reliable on ungradable photos; a number would invite misuse, so the API asks for a new photo instead.
5. **Is it safe to expose on the internet?** Not yet: there is no login, no HTTPS and no rate limit. It runs on 127.0.0.1 only; putting it online is a separate step (Azure, later).
