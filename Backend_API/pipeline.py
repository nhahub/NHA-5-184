
from __future__ import annotations

import os

import quality as Q
from retinograde_inference import RetinoGrade, load_rgb


class RetinoPipeline:
    

    def __init__(self, model_path=None, quality_model_path=None, require_quality: bool = False,
                 use_gate: bool = True):
        """Load the grading model, and the quality model unless it is switched off."""
        self.grader = RetinoGrade(model_path)
        self.gate = None
        if not use_gate:                        # only the tests switch the gate off
            return
        try:
            self.gate = Q.QualityGate(quality_model_path)
        except FileNotFoundError:
            # the default quality model may be missing; a named one must exist
            if require_quality or quality_model_path or os.environ.get(Q.MODEL_ENV):
                raise

    def predict(self, source) -> dict:
        """One photo -> the grading result plus its "quality" result."""
        img = load_rgb(source)
        quality = None
        if self.gate is not None:
            shorter_side = min(img.shape[:2])
            if shorter_side < Q.MIN_SIDE:
                quality = {"label": "Reject", "action": "retake", "confidence": 1.0, "probabilities": None,
                           "message": f"The image is too small to judge (shorter side {shorter_side} px, "
                                      f"at least {Q.MIN_SIDE} px needed)."}
            else:
                quality = self.gate.predict(img)
        result = self.grader.predict(img)
        result["quality"] = quality
        return result
