"""
The whole path for one photo: quality gate -> grading -> one result dictionary.

How to use it:
    from pipeline import RetinoPipeline
    pipe = RetinoPipeline()                # loads both models from models/
    result = pipe.predict("eye.png")
    result["quality"]["action"]            # "ok" | "warn" | "retake"
    result["grade"], result["referable"]   # every key of RetinoGrade.predict

The `quality` key is added to the grading result. When the action is "retake" the grade is still in the
dictionary, but a user interface must show the quality message instead of the grade (the API does that).
Without a quality model file the pipeline still works and `quality` is None.
"""
from __future__ import annotations

import os

from quality import quality as Q
from retinograde_inference import RetinoGrade, load_rgb


class RetinoPipeline:
    """Both models, loaded once."""

    def __init__(self, model_path=None, quality_model_path=None, require_quality: bool = False,
                 use_gate: bool = True):
        self.grader = RetinoGrade(model_path)
        self.gate = None
        if not use_gate:                        # only the tests switch the gate off
            return
        try:
            self.gate = Q.QualityGate(quality_model_path)
        except FileNotFoundError:
            # the default quality model may be missing (the result then says quality was not checked),
            # but a model file that was named explicitly must exist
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
