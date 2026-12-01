"""
RetinoGrade API: the only place where the models are loaded and run. The Streamlit app only displays its answer.

    uvicorn API:app --host 127.0.0.1 --port 8000          (from the project folder)

Endpoints
    GET  /                                  -> {"message": ...}
    GET  /health                            -> {"status": "ok", "model": ..., "quality_gate": true/false}
    POST /predict   file=<photo>            -> quality check, grade, flags, review notice, Grad-CAM heatmap
         ?heatmap=referable (default) | pred | none

Response of /predict (probabilities, confidences and thresholds are percentages, 0-100):
    filename, model_name, disclaimer
    quality   {class: Good|Usable|Reject, action: ok|warn|retake, confidence, message, probabilities} or null
              (null = the quality model is not available, so quality was NOT checked)
    dr        null when the photo is rejected (no grade is given for an ungradable photo), else
              {predicted_class, predicted_grade, confidence (raw), confidence_calibrated, probabilities,
               referable, sight_threatening, p_referable, p_sight_threatening, thresholds}
    review    {needs_review, reasons} or null      ("needs human review" rule, src/review.py)
    gradcam   {target, target_name, image (overlay), prepared_image, empty} as PNG data URLs, or null

The grade, the flags and the review rule use the raw probabilities (frozen thresholds); the calibrated
confidence is for display only. Same pipeline as src/pipeline.py: preprocess_rgb, the quality gate and Grad-CAM
from src/. Decision support for screening research, not a diagnostic device.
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

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import retinograde_inference as R  # noqa: E402
import review  # noqa: E402
from explain import gradcam as G  # noqa: E402
from pipeline import RetinoPipeline  # noqa: E402
from quality import quality as Q  # noqa: E402

MAX_MB = 25
MAX_MEGAPIXELS = 60
HEATMAP_TARGETS = {"referable": "Referral decision (grade >= 2)", "pred": "Predicted grade"}

log = logging.getLogger("retinograde.api")
_pipelines: dict[bool, RetinoPipeline] = {}


def get_pipeline() -> RetinoPipeline:
    """Models are loaded once, on the first request (or at start-up, see below), then reused.
    RG_APP_TEST_NO_GATE=1 switches the quality gate off: for the tests only."""
    use_gate = not os.environ.get("RG_APP_TEST_NO_GATE")
    if use_gate not in _pipelines:
        _pipelines[use_gate] = RetinoPipeline(use_gate=use_gate)
    return _pipelines[use_gate]


@asynccontextmanager
async def lifespan(_app):
    if not os.environ.get("RG_API_LAZY"):
        get_pipeline()                      # a missing model file stops the server at start, with its path
    yield


app = FastAPI(title="RetinoGrade AI API", description="Diabetic retinopathy grading (0-4), decision support only",
              version="2.0", lifespan=lifespan)


def pct(p) -> float:
    return round(float(p) * 100, 2)


def png_data_url(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def read_image(data: bytes) -> np.ndarray:
    """Uploaded bytes -> RGB uint8, or a 4xx error that says what is wrong."""
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_MB} MB.")
    try:
        w, h = Image.open(io.BytesIO(data)).size            # reads only the header
    except Image.DecompressionBombError:
        raise HTTPException(400, f"It has too many pixels; the limit is {MAX_MEGAPIXELS} megapixels.") from None
    except Exception:
        raise HTTPException(400, "The file is not a valid image.") from None
    if w * h > MAX_MEGAPIXELS * 1e6:
        raise HTTPException(400, f"It has too many pixels ({w}x{h}); the limit is {MAX_MEGAPIXELS} megapixels.")
    try:
        return R.load_rgb(data)
    except ValueError:
        raise HTTPException(400, "The file could not be read as an image.") from None


def quality_json(q: dict | None) -> dict | None:
    if q is None:
        return None
    return {"class": q["label"], "action": q["action"], "confidence": pct(q["confidence"]), "message": q["message"],
            "probabilities": None if q["probabilities"] is None else {k: pct(v) for k, v in q["probabilities"].items()}}


def heatmap_json(pipe: RetinoPipeline, img: np.ndarray, target: str) -> dict:
    x = pipe.grader.prepare(img)                            # 0..255, exactly what the model sees
    h, _, used = G.gradcam(pipe.grader.model, x, target)      # used = "referable", or the grade number for "pred"
    name = HEATMAP_TARGETS[target] + (f" ({R.CLASS_NAMES[used]})" if target == "pred" else "")
    return {"target": target, "target_name": name, "image": png_data_url(G.overlay(x, h)),
            "prepared_image": png_data_url(np.clip(x, 0, 255)), "empty": bool(h.max() == 0)}


@app.get("/")
def home():
    return {"message": "RetinoGrade AI API is running!"}


@app.get("/health")
def health():
    pipe = get_pipeline()
    return {"status": "ok", "model": R.MODEL_NAME, "quality_gate": pipe.gate is not None}


@app.post("/predict")
def predict(file: UploadFile = File(...), heatmap: str = Query("referable")):
    if heatmap not in (*HEATMAP_TARGETS, "none"):
        raise HTTPException(400, "heatmap must be 'referable', 'pred' or 'none'.")
    img = read_image(file.file.read())
    out = {"filename": file.filename, "model_name": R.MODEL_NAME, "disclaimer": R.DISCLAIMER,
           "quality": None, "dr": None, "review": None, "gradcam": None}
    if min(img.shape[:2]) < Q.MIN_SIDE:                     # too small to judge or to grade
        out["quality"] = {"class": "Reject", "action": "retake", "confidence": 100.0, "probabilities": None,
                          "message": f"The image is too small ({img.shape[1]}x{img.shape[0]} px). "
                                     f"Please upload the original photo."}
        return out
    try:
        pipe = get_pipeline()
        q = pipe.gate.predict(img) if pipe.gate is not None else None
        out["quality"] = quality_json(q)
        if q is not None and q["action"] == "retake":
            return out                                      # no grade for a photo that cannot be judged
        r = pipe.grader.predict(img)
        a = review.assess(r["probabilities"], q["label"] if q else None)
        out["dr"] = {
            "predicted_class": r["grade"], "predicted_grade": r["grade_name"],
            "confidence": pct(r["confidence"]), "confidence_calibrated": pct(a["confidence_calibrated"]),
            "probabilities": {k: pct(v) for k, v in r["probabilities"].items()},
            "referable": r["referable"], "sight_threatening": r["sight_threatening"],
            "p_referable": pct(r["p_referable"]), "p_sight_threatening": pct(r["p_sight_threatening"]),
            "thresholds": {k: pct(v) for k, v in r["thresholds"].items()},
        }
        out["review"] = {"needs_review": a["needs_review"], "reasons": a["reasons"]}
        if heatmap != "none":
            out["gradcam"] = heatmap_json(pipe, img, heatmap)
    except FileNotFoundError as e:
        log.exception("model file missing")
        raise HTTPException(500, f"A model file is missing: {os.path.basename(str(e.filename or e))}") from None
    except Exception:
        log.exception("analysis failed")                    # details stay in the server terminal
        raise HTTPException(500, "The photo could not be analysed.") from None
    return out
