"""
Calibrated confidence and the "needs human review" rule (no TensorFlow needed).

How to use it:
    from review import assess
    a = assess(result["probabilities"], quality_label="Good")
    a["needs_review"], a["reasons"], a["confidence_calibrated"]

A person should review the result if ANY of these holds:
    1. the model is unsure:              top probability < 0.50
    2. the referral decision is close:   |P(grade >= 2) - 0.3269| < 0.20
    3. the photo is only "Usable"

Calibrated confidence (temperature scaling): each probability is raised to the power 1/T and the five
are scaled to add up to 1 again. T > 1 makes over-confident numbers more modest. It changes only the
number shown to the user; the grade, the flags and the review rule always use the raw probabilities.

PROPOSED VALUES, NOT APPROVED: they were chosen on APTOS cross-validation predictions only
(docs/components/calibration_review.md); the team still has to choose.
"""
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
    """The temperature in use: RG_TEMPERATURE if it is set, else 1.21."""
    return float(os.environ.get("RG_TEMPERATURE", TEMPERATURE))


def calibrate(probs, T: float | None = None) -> np.ndarray:
    """Temperature scaling: p(k) ** (1 / T), then scaled so the probabilities add up to 1."""
    if T is None:
        T = temperature()
    scaled = np.clip(np.asarray(probs, np.float64), 1e-8, 1) ** (1.0 / T)
    return scaled / scaled.sum(axis=-1, keepdims=True)


def _as_array(probabilities) -> np.ndarray:
    """The 5 probabilities as an array (they may come as a dictionary {grade name: probability})."""
    if isinstance(probabilities, dict):
        probabilities = [probabilities[name] for name in CLASS_NAMES]
    p = np.asarray(probabilities, np.float64)
    if p.shape != (5,):
        raise ValueError(f"Expected 5 class probabilities, got shape {p.shape}")
    return p


def assess(probabilities, quality_label: str | None = None) -> dict:
    """-> {"needs_review", "reasons", "confidence_raw", "confidence_calibrated", "status"}"""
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
