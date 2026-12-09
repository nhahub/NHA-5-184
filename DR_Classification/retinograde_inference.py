"""
RetinoGrade AI - grading one fundus photo with model v2.

How to use it:
    from retinograde_inference import RetinoGrade
    model = RetinoGrade()                  # loads models/B_full_s42_384_mix_model.keras
    result = model.predict("eye.png")      # a path, bytes, an uploaded file or a numpy RGB image
    print(result["grade_name"], result["referable"])

From the command line:
    python DR_Classification/retinograde_inference.py eye1.png eye2.png

The steps for one photo:
    1. load_rgb        read the photo as an RGB image
    2. preprocess_rgb  crop, pad to a square, resize to 384x384, contrast enhancement (CLAHE)
    3. the model       5 probabilities, one per grade (0 = No DR ... 4 = Proliferative DR)
    4. make_result     the grade and the two referral flags (rules below)

Decision rules (fixed before the final test, see docs/frozen_config.json):
    grade             = the grade with the highest probability
    referable         = P(grade >= 2) >= 0.3269
    sight_threatening = P(grade >= 3) >= 0.0277
Each flag has its own threshold, so a flag can be on even when the predicted grade is lower.
"""
import argparse
import json
import os

import cv2
import numpy as np

# --- settings (all in one place) ---
IMG_SIZE = 384                                  # the model sees 384 x 384 images
MODEL_VERSION = "v2"
MODEL_NAME = "B384-mix-v2"
DEFAULT_MODEL_PATH = "models/B_full_s42_384_mix_model.keras"
MODEL_ENV = "RG_MODEL"                          # environment variable that can point to another model file
REFERABLE_THRESHOLD = 0.3269                    # same value as docs/frozen_config.json (a test checks it)
SIGHT_THREATENING_THRESHOLD = 0.0277            # same value as docs/frozen_config.json
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
DISCLAIMER = ("Decision-support tool for initial screening only; "
              "it does not replace diagnosis by an ophthalmologist.")


# ------------------------------
# تحميل الصورة
# (loading the photo)
# ------------------------------
def load_rgb(source):
    """source = مسار ملف | bytes | ملف مرفوع (Streamlit UploadedFile) | numpy RGB uint8
    (a file path, bytes, an uploaded file or an RGB image -> the photo as an RGB uint8 image)"""
    # a path: read the bytes ourselves (cv2.imread fails on Arabic names)
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as f:
                return load_rgb(f.read())
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read the image: {source}") from error

    # bytes: decode them as an image file
    if isinstance(source, (bytes, bytearray)):
        img = None
        if len(source) > 0:                     # OpenCV raises an error (not None) on empty bytes
            img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("The file is not a valid image")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # an open file or an uploaded file: read it from the start
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        return load_rgb(source.read())

    # already an image
    img = np.asarray(source)
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8:
        return img
    raise ValueError("Unsupported image type (use a file path, bytes, or a numpy RGB uint8 array)")


# ------------------------------
# المعالجة النهائية (نفس اللي اتدرّبت بيه الموديلات)
# (preprocessing the models were trained on - do not change)
# ------------------------------
def preprocess_rgb(img, target_size=IMG_SIZE, return_geometry=False):
    """img: numpy RGB uint8 -> float32 (target_size,target_size,3) بين 0 و1.
    return_geometry=True بيرجّع كمان معلومات الـ Crop والـ Padding (محتاجينها لتحويل masks بتاعة IDRiD).
    (RGB photo -> (384, 384, 3) image, values 0..1; return_geometry also gives the crop/pad used.)"""
    geom = {"orig_shape": tuple(img.shape[:2]), "crop1": None, "crop2": None, "pad": (0, 0, 0, 0)}

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # المرحلة الأولى: شيل الخلفية السودا الخارجية
    # Step 1: crop the black background around the eye
    _, thresh_outer = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh_outer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        img = img[y:y + h, x:x + w]
        geom["crop1"] = (x, y, w, h)

    original_area_after_stage1 = img.shape[0] * img.shape[1]

    # المرحلة الثانية: شيل أي إطار أبيض (بشرط أمان: متشيلش أكتر من 30% من المساحة)
    # Step 2: crop a white frame, never more than 30% of the area
    # (the 70% rule fixed a half-eye crop bug)
    gray2 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask_retina = cv2.inRange(gray2, 15, 230)
    contours2, _ = cv2.findContours(mask_retina, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours2:
        largest_contour2 = max(contours2, key=cv2.contourArea)
        x2, y2, w2, h2 = cv2.boundingRect(largest_contour2)
        if w2 * h2 >= 0.7 * original_area_after_stage1:
            img = img[y2:y2 + h2, x2:x2 + w2]
            geom["crop2"] = (x2, y2, w2, h2)

    # Padding لمربع قبل الـ Resize (يمنع التمطيط)
    # Step 3: pad to a square so the eye is not stretched
    h, w = img.shape[:2]
    size = max(h, w)
    pad_top = (size - h) // 2
    pad_bottom = size - h - pad_top
    pad_left = (size - w) // 2
    pad_right = size - w - pad_left
    img = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                             cv2.BORDER_CONSTANT, value=[0, 0, 0])
    geom["pad"] = (pad_top, pad_bottom, pad_left, pad_right)

    # Step 4: resize to 384 x 384
    img = cv2.resize(img, (target_size, target_size))

    # Step 5: CLAHE contrast on lightness only: small lesions stand out,
    # colours stay the same
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Step 6: values from 0..255 to 0..1
    img = img.astype(np.float32) / 255.0
    return (img, geom) if return_geometry else img


def preprocess_image(source, target_size=IMG_SIZE):
    """اختصار: مسار/bytes/numpy -> float32 (target_size,target_size,3) بين 0 و1
    (shortcut: load_rgb + preprocess_rgb in one call)"""
    return preprocess_rgb(load_rgb(source), target_size)


def transform_mask(mask, geom, target_size=IMG_SIZE, keep_small=False):
    """Move an IDRiD lesion mask with the same crop, padding and resize as its photo.
    keep_small=True keeps lesions smaller than one output pixel."""
    m = np.asarray(mask)
    if m.dtype == bool:
        m = m.astype(np.uint8)
    if tuple(m.shape[:2]) != tuple(geom["orig_shape"]):
        raise ValueError(f"Mask size {m.shape[:2]} differs from the original image size {geom['orig_shape']}")

    if geom["crop1"]:
        x, y, w, h = geom["crop1"]
        m = m[y:y + h, x:x + w]
    if geom["crop2"]:
        x, y, w, h = geom["crop2"]
        m = m[y:y + h, x:x + w]
    top, bottom, left, right = geom["pad"]
    m = cv2.copyMakeBorder(m, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

    if keep_small:
        # a pixel counts if it touches any lesion pixel
        covered = cv2.resize((m > 0).astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_AREA)
        return (covered > 0).astype(np.uint8)
    return cv2.resize(m, (target_size, target_size), interpolation=cv2.INTER_NEAREST)


# ------------------------------
# From the processed image to the decision
# ------------------------------
def to_model_input(img01):
    """preprocess_rgb output (0..1) -> the array the model was trained on (whole numbers 0..255).

    The training data was stored as round(image * 255) in uint8, so we round the same way.
    """
    return np.round(np.asarray(img01) * 255.0).astype(np.float32)


def make_result(probs5):
    """5 class probabilities -> the result dictionary (no TensorFlow needed)."""
    p = np.asarray(probs5, dtype=np.float64)
    if p.shape != (5,):
        raise ValueError(f"Expected 5 class probabilities, got shape {p.shape}")

    grade = int(np.argmax(p))
    p_referable = float(p[2:].sum())            # P(grade 2, 3 or 4)
    p_sight_threatening = float(p[3:].sum())    # P(grade 3 or 4)

    # older keys, kept for teammates' code (from v1):
    p_any_dr = float(p[1:].sum())               # P(grade 1, 2, 3 or 4)
    if p_any_dr > 0:
        p_grade_if_dr = p[1:] / p_any_dr        # P(grade k | some DR), k = 1..4
    else:
        p_grade_if_dr = np.zeros(4)

    return {
        "model_version": MODEL_VERSION,
        "model_name": MODEL_NAME,
        "grade": grade,
        "grade_name": CLASS_NAMES[grade],
        "confidence": float(p[grade]),
        "probabilities": {CLASS_NAMES[k]: float(p[k]) for k in range(5)},
        "referable": bool(p_referable >= REFERABLE_THRESHOLD),
        "sight_threatening": bool(p_sight_threatening >= SIGHT_THREATENING_THRESHOLD),
        "p_referable": p_referable,
        "p_sight_threatening": p_sight_threatening,
        "thresholds": {"referable": REFERABLE_THRESHOLD, "sight_threatening": SIGHT_THREATENING_THRESHOLD},
        "threshold": REFERABLE_THRESHOLD,
        "stage1_dr_probability": float(1.0 - p[0]),
        "stage2_grade_probabilities": {CLASS_NAMES[k + 1]: float(p_grade_if_dr[k]) for k in range(4)},
        "disclaimer": DISCLAIMER,
    }


v2_result = make_result                         # old name, still used by some scripts


# ------------------------------
# Finding and loading the model file
# ------------------------------
def default_path(relative):
    """A path inside the project, found whether the program starts in the project folder or elsewhere."""
    if os.path.isfile(relative):
        return relative
    project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_folder, relative)


def resolve_model_path(model_path=None):
    """Which model file to load: the argument, else $RG_MODEL, else models/B_full_s42_384_mix_model.keras."""
    path = str(model_path or os.environ.get(MODEL_ENV) or default_path(DEFAULT_MODEL_PATH))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}. "
                                f"Pass model_path or set {MODEL_ENV} (see models/README.md).")
    return path


class RetinoGrade:
    """The grading model: load it once, then call predict() for each photo."""

    def __init__(self, model_path=None):
        """Load the model file once and check that it is a v2 model (384 x 384 input, 5 outputs)."""
        import tensorflow as tf                 # imported here, so the rest of this file works without TensorFlow
        from model_io import load_model

        self.model_path = resolve_model_path(model_path)
        self.model = load_model(self.model_path)

        # make sure this is a v2 model: 384 x 384 input and 5 outputs
        size = int(self.model.input_shape[1])
        n_outputs = int(self.model.output_shape[-1])
        if (size, n_outputs) != (IMG_SIZE, 5):
            raise ValueError(f"{self.model_path} expects {size}px and has {n_outputs} outputs; "
                             f"v2 needs {IMG_SIZE}px and 5")

        # compiled once: same numbers, faster
        input_spec = tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32)
        self._forward = tf.function(lambda x: self.model(x, training=False), input_signature=[input_spec])

    def prepare(self, source):
        """Photo -> the (384, 384, 3) array the model sees (values 0..255)."""
        return to_model_input(preprocess_rgb(load_rgb(source), IMG_SIZE))

    def probabilities(self, batch):
        """(N, 384, 384, 3) prepared photos -> (N, 5) probabilities."""
        return np.asarray(self._forward(np.asarray(batch, np.float32)), dtype=np.float64)

    def predict_batch(self, sources, batch_size=16):
        """Several photos -> a list of result dictionaries (photos are processed in groups of batch_size)."""
        results = []
        for start in range(0, len(sources), batch_size):
            batch = np.stack([self.prepare(s) for s in sources[start:start + batch_size]])
            for probs in self.probabilities(batch):
                results.append(make_result(probs))
        return results

    def predict(self, source):
        """One photo -> one result dictionary."""
        return self.predict_batch([source])[0]


def main():
    """Command line: grade the photos given as arguments and print the results as JSON."""
    parser = argparse.ArgumentParser(description="RetinoGrade AI - diabetic retinopathy grading from fundus images")
    parser.add_argument("images", nargs="+", help="Image file paths")
    parser.add_argument("--model", help=f"model file (default: ${MODEL_ENV} or {DEFAULT_MODEL_PATH})")
    args = parser.parse_args()

    model = RetinoGrade(args.model)
    results = model.predict_batch(args.images)
    print(json.dumps(dict(zip(args.images, results)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
