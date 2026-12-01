"""
Image-quality gate: is a fundus photo good enough to be graded?

How to use it:
    gate = QualityGate()                   # loads models/quality_b0_224.keras
    q = gate.predict("eye.png")            # {"label": "Usable", "action": "warn", "message": ..., ...}

The model gives 3 probabilities (EyeQ labels) and the label decides what the app does:
    Good   -> "ok"      grade the photo
    Usable -> "warn"    grade it, but show a warning and ask for a human review
    Reject -> "retake"  ask for a new photo and show no grade

The gate sees the photo WITHOUT the contrast enhancement (CLAHE) used for grading,
because CLAHE would hide the darkness and haze the gate has to detect.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

QUALITY_NAMES = ["Good", "Usable", "Reject"]
QUALITY_IMG_SIZE = 224                          # the gate sees 224 x 224 images
DEFAULT_MODEL_PATH = "models/quality_b0_224.keras"
MODEL_ENV = "RG_QUALITY_MODEL"                  # environment variable that can point to another model file
MIN_SIDE = 64                                   # smaller photos cannot be judged (or graded)
ACTIONS = {"Good": "ok", "Usable": "warn", "Reject": "retake"}
MESSAGES = {"Good": "Image quality is good.",
            "Usable": "Image quality is limited. The result needs a human review.",
            "Reject": "Image quality is too low to grade. Please take a new photo."}


def prepare_quality(img_rgb: np.ndarray, size: int = QUALITY_IMG_SIZE) -> np.ndarray:
    """RGB photo -> (size, size, 3) uint8: black border cropped, padded to a square, resized. No CLAHE."""
    # 1. crop the black background around the eye
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        # keep a very dark photo whole, so it stays dark
        if w * h >= 0.2 * gray.size:
            img_rgb = img_rgb[y:y + h, x:x + w]

    # 2. pad to a square with black, so resizing does not stretch the eye
    h, w = img_rgb.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    square = cv2.copyMakeBorder(img_rgb, top, side - h - top, left, side - w - left,
                                cv2.BORDER_CONSTANT, value=[0, 0, 0])

    # 3. resize (area averaging when shrinking, linear when enlarging)
    method = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=method)


def quality_result(probs3) -> dict:
    """3 quality probabilities -> {"label", "action", "message", "confidence", "probabilities"}."""
    p = np.asarray(probs3, dtype=np.float64)
    if p.shape != (3,):
        raise ValueError(f"Expected 3 quality probabilities, got shape {p.shape}")
    label = QUALITY_NAMES[int(np.argmax(p))]
    return {
        "label": label,
        "action": ACTIONS[label],
        "message": MESSAGES[label],
        "confidence": float(p.max()),
        "probabilities": {name: float(value) for name, value in zip(QUALITY_NAMES, p)},
    }


class QualityGate:
    """The quality model: load it once, then call predict() for each photo."""

    def __init__(self, model_path=None):
        """Load the quality model file once and check that it is the quality model (224 x 224, 3 outputs)."""
        from retinograde_inference import default_path

        path = str(model_path or os.environ.get(MODEL_ENV) or default_path(DEFAULT_MODEL_PATH))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Quality model not found: {path}. "
                                    f"Pass model_path or set {MODEL_ENV} (see models/README.md).")

        import tensorflow as tf                 # imported here, so the rest of this file works without TensorFlow
        from model_io import load_model
        self.model_path = path
        self.model = load_model(path)

        # make sure this is the quality model: 224 x 224 input and 3 outputs
        size = int(self.model.input_shape[1])
        n_outputs = int(self.model.output_shape[-1])
        if (size, n_outputs) != (QUALITY_IMG_SIZE, 3):
            raise ValueError(f"{path} expects {size}px and has {n_outputs} outputs; "
                             f"the gate needs {QUALITY_IMG_SIZE}px and 3")

        # compiled once: same numbers, faster
        input_spec = tf.TensorSpec([None, size, size, 3], tf.float32)
        self._forward = tf.function(lambda x: self.model(x, training=False), input_signature=[input_spec])

    def probabilities(self, batch_uint8) -> np.ndarray:
        """(N, 224, 224, 3) prepared photos -> (N, 3) probabilities."""
        return np.asarray(self._forward(np.asarray(batch_uint8, np.float32)), dtype=np.float64)

    def predict(self, source) -> dict:
        """One photo (path, bytes or RGB image) -> the quality result."""
        from retinograde_inference import load_rgb
        prepared = prepare_quality(load_rgb(source))
        return quality_result(self.probabilities(prepared[None])[0])
