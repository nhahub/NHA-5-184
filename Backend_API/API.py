"""
RetinoGrade API: the only program that loads and runs the models. The Streamlit page only shows its answer.

Start it from the project folder:
    uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000
Then try it in the browser at http://127.0.0.1:8000/docs

Endpoints:
    GET  /          -> a "running" message
    GET  /health    -> {"status": "ok", "model": ..., "quality_gate": true/false}
    POST /predict   -> send a photo (form field "file"), get the full result
                       ?heatmap=referable (default) | pred | none

What /predict does with a photo:
    1. read_image      refuse empty, broken, too large or too many-pixel files (HTTP 400 / 413)
    2. quality gate    Good / Usable / Reject; a rejected photo gets NO grade
    3. grading         grade 0-4, probabilities, referable and sight-threatening flags
    4. review rule     calibrated confidence and "needs human review" (Backend_API/review.py)
    5. heatmap         Grad-CAM picture for the chosen target
Probabilities, confidences and thresholds in the answer are percentages (0-100).
Decision support for screening research, not a diagnostic device.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import sys
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for part in ("DR_Classification", "Quality_Gate", "Explainability", "Backend_API"):
    sys.path.insert(0, os.path.join(PROJECT_FOLDER, part))      # so the parts can import each other

import retinograde_inference as R  # noqa: E402
import gradcam as G  # noqa: E402
import quality as Q  # noqa: E402
import review  # noqa: E402
from pipeline import RetinoPipeline  # noqa: E402

MAX_MB = 25
MAX_MEGAPIXELS = 60
HEATMAP_TARGETS = {"referable": "Referral decision (grade >= 2)", "pred": "Predicted grade"}

log = logging.getLogger("retinograde.api")
_pipelines = {}                                 # the loaded models, created once


def get_pipeline() -> RetinoPipeline:
    """Both models, loaded on first use and then reused.
    RG_APP_TEST_NO_GATE=1 switches the quality gate off (for the tests only)."""
    use_gate = not os.environ.get("RG_APP_TEST_NO_GATE")
    if use_gate not in _pipelines:
        _pipelines[use_gate] = RetinoPipeline(use_gate=use_gate)
    return _pipelines[use_gate]


@asynccontextmanager
async def lifespan(_app):
    """Load the models when the server starts, so a missing model file is reported at once."""
    if not os.environ.get("RG_API_LAZY"):       # the tests load them later, only when needed
        get_pipeline()
    yield


app = FastAPI(title="RetinoGrade AI API", description="Diabetic retinopathy grading (0-4), decision support only",
              version="2.0", lifespan=lifespan)


# --- small helpers ---
def percent(p) -> float:
    """0.12345 -> 12.35"""
    return round(float(p) * 100, 2)


def png_data_url(rgb: np.ndarray) -> str:
    """An RGB image as a PNG "data URL", so it can travel inside the JSON answer."""
    ok, png = cv2.imencode(".png", cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()


# --- the five steps ---
def read_image(data: bytes) -> np.ndarray:
    """Step 1: uploaded bytes -> RGB image, or an HTTP error that says what is wrong."""
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_MB} MB.")
    try:
        width, height = Image.open(io.BytesIO(data)).size   # reads only the file header
    except Image.DecompressionBombError:
        raise HTTPException(400, f"It has too many pixels; the limit is {MAX_MEGAPIXELS} megapixels.") from None
    except Exception:
        raise HTTPException(400, "The file is not a valid image.") from None
    if width * height > MAX_MEGAPIXELS * 1e6:
        raise HTTPException(400, f"It has too many pixels ({width}x{height}); "
                                 f"the limit is {MAX_MEGAPIXELS} megapixels.")
    try:
        return R.load_rgb(data)
    except ValueError:
        raise HTTPException(400, "The file could not be read as an image.") from None


def quality_json(q: dict) -> dict:
    """Step 2: the quality gate's result, in percentages."""
    probabilities = None
    if q["probabilities"] is not None:
        probabilities = {name: percent(p) for name, p in q["probabilities"].items()}
    return {"class": q["label"], "action": q["action"], "confidence": percent(q["confidence"]),
            "message": q["message"], "probabilities": probabilities}


def grade_json(r: dict, a: dict) -> dict:
    """Steps 3 and 4: grade, flags and calibrated confidence, in percentages."""
    return {
        "predicted_class": r["grade"],
        "predicted_grade": r["grade_name"],
        "confidence": percent(r["confidence"]),
        "confidence_calibrated": percent(a["confidence_calibrated"]),
        "probabilities": {name: percent(p) for name, p in r["probabilities"].items()},
        "referable": r["referable"],
        "sight_threatening": r["sight_threatening"],
        "p_referable": percent(r["p_referable"]),
        "p_sight_threatening": percent(r["p_sight_threatening"]),
        "thresholds": {name: percent(t) for name, t in r["thresholds"].items()},
    }


def heatmap_json(pipe: RetinoPipeline, img: np.ndarray, target: str) -> dict:
    """Step 5: the Grad-CAM heatmap over the prepared photo, as pictures."""
    prepared = pipe.grader.prepare(img)                     # 0..255, exactly what the model sees
    heatmap, _, used = G.gradcam(pipe.grader.model, prepared, target)
    name = HEATMAP_TARGETS[target]
    if target == "pred":
        name += f" ({R.CLASS_NAMES[used]})"                 # for "pred", `used` is the grade number
    return {"target": target, "target_name": name,
            "image": png_data_url(G.overlay(prepared, heatmap)),
            "prepared_image": png_data_url(np.clip(prepared, 0, 255)),
            "empty": bool(heatmap.max() == 0)}


# --- endpoints ---
@app.get("/")
def home():
    """A short message to show that the server is running."""
    return {"message": "RetinoGrade AI API is running!"}


@app.get("/health")
def health():
    """Status check: is the server up, which model is loaded, is the quality gate available."""
    pipe = get_pipeline()
    return {"status": "ok", "model": R.MODEL_NAME, "quality_gate": pipe.gate is not None}


@app.post("/predict")
def predict(file: UploadFile = File(...), heatmap: str = Query("referable")):
    """The main endpoint: one photo in, the full result out (see the 5 steps at the top of this file)."""
    if heatmap not in ("referable", "pred", "none"):
        raise HTTPException(400, "heatmap must be 'referable', 'pred' or 'none'.")

    # step 1
    img = read_image(file.file.read())
    answer = {"filename": file.filename, "model_name": R.MODEL_NAME, "disclaimer": R.DISCLAIMER,
              "quality": None, "dr": None, "review": None, "gradcam": None}

    if min(img.shape[:2]) < Q.MIN_SIDE:                     # too small to judge or to grade
        answer["quality"] = {"class": "Reject", "action": "retake", "confidence": 100.0, "probabilities": None,
                             "message": f"The image is too small ({img.shape[1]}x{img.shape[0]} px). "
                                        f"Please upload the original photo."}
        return answer

    try:
        pipe = get_pipeline()

        # step 2 (quality stays None when the quality model is missing)
        quality = None
        if pipe.gate is not None:
            quality = pipe.gate.predict(img)
            answer["quality"] = quality_json(quality)
            if quality["action"] == "retake":
                return answer                               # no grade for a photo that cannot be judged

        # steps 3 and 4
        result = pipe.grader.predict(img)
        assessment = review.assess(result["probabilities"], quality["label"] if quality else None)
        answer["dr"] = grade_json(result, assessment)
        answer["review"] = {"needs_review": assessment["needs_review"], "reasons": assessment["reasons"]}

        # step 5
        if heatmap != "none":
            answer["gradcam"] = heatmap_json(pipe, img, heatmap)

    except FileNotFoundError as error:
        log.exception("model file missing")
        raise HTTPException(500, f"A model file is missing: {os.path.basename(str(error.filename or error))}") \
            from None
    except Exception:
        log.exception("analysis failed")                    # the details stay in the server terminal
        raise HTTPException(500, "The photo could not be analysed.") from None
    return answer
