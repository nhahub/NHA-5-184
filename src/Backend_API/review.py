
from __future__ import annotations

import os

import numpy as np

from retinograde_inference import CLASS_NAMES, REFERABLE_THRESHOLD

MIN_TOP_PROBABILITY = 0.50
REFERRAL_MARGIN = 0.20
USABLE_NEEDS_REVIEW = True
TEMPERATURE = 1.21  # fitted on APTOS CV; RG_TEMPERATURE overrides
STATUS = "proposed - chosen on APTOS cross-validation only, not approved by the team"


def temperature() -> float:
    return float(os.environ.get("RG_TEMPERATURE", TEMPERATURE))


def calibrate(probs, T: float | None = None) -> np.ndarray:
    if T is None:
        T = temperature()
    scaled = np.clip(np.asarray(probs, np.float64), 1e-8, 1) ** (1.0 / T)
    return scaled / scaled.sum(axis=-1, keepdims=True)


def _as_array(probabilities) -> np.ndarray:
    if isinstance(probabilities, dict):
        probabilities = [probabilities[name] for name in CLASS_NAMES]
    p = np.asarray(probabilities, np.float64)
    if p.shape != (5,):
        raise ValueError(f"Expected 5 class probabilities, got shape {p.shape}")
    return p


def assess(probabilities, quality_label: str | None = None) -> dict:
   
    p = _as_array(probabilities)
    grade = int(np.argmax(p))
    top = float(p.max())
    p_referable = float(p[2:].sum())

    reasons = []
    if top < MIN_TOP_PROBABILITY:
        reasons.append(f"The model is unsure about the grade (top probability {top:.0%}).")
    if abs(p_referable - REFERABLE_THRESHOLD) < REFERRAL_MARGIN:
        reasons.append(f"The referral decision is borderline (P(grade >= 2) = {p_referable:.2f}, "
                       f"threshold {REFERABLE_THRESHOLD:.2f}).")
    if quality_label == "Usable" and USABLE_NEEDS_REVIEW:
        reasons.append("Image quality is limited (Usable).")

    return {
        "needs_review": bool(reasons),
        "reasons": reasons,
        "confidence_raw": top,
        "confidence_calibrated": float(calibrate(p)[grade]),
        "status": STATUS,
    }
