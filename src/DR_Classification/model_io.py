
from __future__ import annotations

import numpy as np


def load_model(path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def check_against_reference(model, images_0_255: np.ndarray, reference_probs: np.ndarray, tol: float = 0.02) -> float:

    p = np.asarray(model(np.asarray(images_0_255, np.float32), training=False), np.float64)
    diff = float(np.abs(p - np.asarray(reference_probs, np.float64)).max())
    if diff > tol:
        raise RuntimeError(f"model output differs from reference predictions (max prob diff {diff:.3f})")
    return diff
