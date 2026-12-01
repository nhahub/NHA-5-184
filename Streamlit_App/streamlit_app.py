"""
RetinoGrade demo app: upload a fundus photo -> the RetinoGrade API checks quality, grades it and draws a heatmap
-> this page shows the result. The models run in the API only (Backend_API/API.py); the page loads no model.

    uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000   terminal 1, from the project folder
    streamlit run Streamlit_App/streamlit_app.py               terminal 2, localhost only (.streamlit/config.toml)

    RG_API_URL         address of the API (default http://127.0.0.1:8000)
    RG_ALLOW_NETWORK   set to 1 only for a deliberate deployment: other devices may then open the page
Decision support for screening research, not a diagnostic device.
"""
import base64
import io
import logging
import os
import sys

import altair as alt
import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "DR_Classification"))
sys.path.insert(0, os.path.join(ROOT, "Quality_Gate"))
import quality as Q  # noqa: E402
import retinograde_inference as R  # noqa: E402  (no TensorFlow: only file reading, names and thresholds)

st.set_page_config(page_title="RetinoGrade", page_icon="👁", layout="wide")

API_URL = os.environ.get("RG_API_URL", "http://127.0.0.1:8000").rstrip("/")
START_API = "uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000"
MAX_MB = 25
MAX_MEGAPIXELS = 60                                     # fundus cameras give about 1-20; a tiny file can hide a huge image
SHOWN_SIDE = 1000                                       # the uploaded photo is shrunk to this for display only
GRADE_COLORS = ["#388e3c", "#8d8b1e", "#ef6c00", "#e64a19", "#d32f2f"]      # readable on the dark and the light theme
CACHE = {"show_spinner": False, "ttl": 600}             # small caches that expire: photos should not pile up in memory
HEATMAPS = {"Referral decision (grade ≥ 2)": "referable", "Predicted grade": "pred"}


class ApiError(Exception):
    """A message from the API that can be shown on the page as it is."""


@st.cache_data(max_entries=2, **CACHE)
def decode(data: bytes) -> np.ndarray:
    """Bytes -> RGB, refusing images with too many pixels before they are decoded (only the header is read)."""
    try:
        w, h = Image.open(io.BytesIO(data)).size
    except Image.DecompressionBombError:
        raise ValueError(f"It has too many pixels; the limit is {MAX_MEGAPIXELS} megapixels.") from None
    except Exception:
        raise ValueError("The file is not a valid image") from None
    if w * h > MAX_MEGAPIXELS * 1e6:
        raise ValueError(f"It has too many pixels ({w}×{h}); the limit is {MAX_MEGAPIXELS} megapixels.")
    return R.load_rgb(data)


@st.cache_data(max_entries=8, **CACHE)
def analyse(data: bytes, heatmap: str) -> dict:
    """Send the photo to the API. Raises ApiError with a readable message for a 4xx answer."""
    r = requests.post(f"{API_URL}/predict", files={"file": ("photo", data)}, params={"heatmap": heatmap}, timeout=180)
    if 400 <= r.status_code < 500:
        raise ApiError(r.json().get("detail", "The API refused this file."))
    if r.status_code != 200:
        raise RuntimeError(f"API answered HTTP {r.status_code}")
    result = r.json()
    if "quality" not in result or "dr" not in result:
        raise RuntimeError("unexpected answer from the API")
    return result


def image_from_data_url(url: str) -> np.ndarray:
    """A picture sent by the API (PNG data URL) -> an RGB image to show on the page."""
    return np.array(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"))


def percent(p: float) -> str:
    """p in 0..1. Never '100%': the model is never certain."""
    return ">99%" if p >= 0.995 else f"{p:.0%}"


def probability_chart(probs_percent: dict) -> alt.Chart:
    """Grades 0-4 from top to bottom on a fixed 0-100% axis, so bars can be compared between photos."""
    d = pd.DataFrame({"grade": [f"{k} {n}" for k, n in enumerate(R.CLASS_NAMES)],
                      "probability": [probs_percent[n] / 100 for n in R.CLASS_NAMES]})
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
        y=alt.Y("grade:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        tooltip=["grade", alt.Tooltip("probability:Q", format=".1%")],
    ).properties(height=200)


def shrink(img: np.ndarray) -> np.ndarray:
    """Make a big photo smaller for display only (the API always gets the original)."""
    f = SHOWN_SIDE / max(img.shape[:2])
    return img if f >= 1 else cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


# --- page ---
st.title("RetinoGrade - diabetic retinopathy grading")
# outside the project folder Streamlit would listen to the network
if st.get_option("server.address") not in ("localhost", "127.0.0.1", "::1") and not os.environ.get("RG_ALLOW_NETWORK"):
    st.error("Stopped: other devices on the network could open this page. Start the app from the project folder, "
             "or add --server.address localhost to the command.")
    st.stop()
st.caption("Upload one retinal (fundus) photo. " + R.DISCLAIMER)

with st.sidebar:
    st.header("About")
    st.write("One model grades the photo on the 0-4 scale. Two flags mark eyes that should be referred. "
             "A heatmap shows where the model looked.")
    st.markdown("**Grades:** 0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 Proliferative")
    st.warning("This is a research prototype for decision support. It must not be used to diagnose or treat patients. "
               "Every result needs a qualified eye-care professional.")


def uploaded_bytes():
    """Bytes of the uploaded photo. With RG_APP_TEST=1 the tests place them in st.session_state["test_bytes"]
    (Streamlit's test harness cannot press the upload button)."""
    if os.environ.get("RG_APP_TEST") and "test_bytes" in st.session_state:
        return st.session_state["test_bytes"]
    up = st.file_uploader("Fundus photo (PNG or JPG)", type=["png", "jpg", "jpeg"])
    return None if up is None else up.getvalue()


data = uploaded_bytes()
if data is None:
    st.info("Waiting for a photo.")
    st.stop()
if len(data) > MAX_MB * 1024 * 1024:
    st.error(f"The file is larger than {MAX_MB} MB.")
    st.stop()
try:
    img = decode(data)
except ValueError as e:
    st.error(f"This file could not be read as an image. {e}")
    st.stop()
if min(img.shape[:2]) < Q.MIN_SIDE:
    st.error(f"The image is too small ({img.shape[1]}×{img.shape[0]} px). Please upload the original photo.")
    st.stop()

# heatmap choice (part of the API call); its button is further down
choice = st.session_state.get("heatmap_choice", next(iter(HEATMAPS)))


def call_api(heatmap: str):
    """Ask the API about the photo; on any problem show a clear message and stop the page."""
    try:
        return analyse(data, heatmap)
    except requests.exceptions.ConnectionError:
        st.error(f"The RetinoGrade API is not running at {API_URL}. Start it in a second terminal, from the project "
                 f"folder: `{START_API}`")
    except requests.exceptions.Timeout:
        st.error("The analysis took too long. Please try again.")
    except ApiError as e:
        st.error(f"The photo could not be analysed. {e}")
    except Exception:
        logging.exception("analysis failed")            # details go to the terminal, not to the page
        st.error("The photo could not be analysed. Please try another photo; the details are in the API terminal.")
    st.stop()


with st.spinner("Analysing the photo..."):
    result = call_api(HEATMAPS[choice])

quality, dr = result["quality"], result["dr"]
left, right = st.columns([1, 1])
with left:
    st.image(shrink(img), caption=f"Uploaded photo ({img.shape[1]}×{img.shape[0]})", use_container_width=True)

with right:
    if quality is None:
        st.warning("The quality model is not available. Image quality was NOT checked.")
    elif quality["action"] == "retake":
        st.error(f"❌ {quality['message']}")
        st.markdown("No grade is shown for a photo that cannot be judged reliably.")
        if quality["probabilities"]:
            st.caption("Quality check: " + " · ".join(f"{n} {v / 100:.0%}" for n, v in quality["probabilities"].items()))
        st.stop()
    elif quality["action"] == "warn":
        st.warning(f"⚠️ {quality['message']}")
    else:
        st.success(f"✅ {quality['message']}")

    g = dr["predicted_class"]
    st.markdown(f"<h2 style='color:{GRADE_COLORS[g]};margin-bottom:0'>Grade {g} - {dr['predicted_grade']}</h2>",
                unsafe_allow_html=True)
    st.metric("Calibrated confidence", percent(dr["confidence_calibrated"] / 100),
              help="Temperature-scaled probability of the predicted grade (see docs/components/calibration_review.md).")
    rev = result["review"]
    if rev and rev["needs_review"]:
        st.error("👤 **Needs human review**\n\n" + "\n".join(f"- {r}" for r in rev["reasons"]))
    t = dr["thresholds"]
    c1, c2 = st.columns(2)
    c1.metric("Referable DR (grade ≥ 2)", "YES" if dr["referable"] else "no",
              help=f"P(grade ≥ 2) = {dr['p_referable'] / 100:.2f}, threshold {t['referable'] / 100:.2f}")
    c2.metric("Sight-threatening DR (grade ≥ 3)", "YES" if dr["sight_threatening"] else "no",
              help=f"P(grade ≥ 3) = {dr['p_sight_threatening'] / 100:.3f}, threshold {t['sight_threatening'] / 100:.3f}")
    st.caption("The flags use their own thresholds, so they can be on although the predicted grade is lower.")

st.subheader("Class probabilities")
st.altair_chart(probability_chart(dr["probabilities"]), use_container_width=True)
st.caption("The bars are the model's raw probabilities. The calibrated confidence above is adjusted, "
           "so it can differ from the longest bar.")

st.subheader("Where did the model look? (Grad-CAM)")
st.radio("Explain", list(HEATMAPS), horizontal=True, key="heatmap_choice",
         help="The referral map is the default: on IDRiD it pointed at real lesions more often than the predicted-grade map.")
cam = result["gradcam"]
h1, h2 = st.columns(2)
h1.image(image_from_data_url(cam["prepared_image"]), caption="Prepared image the model sees", use_container_width=True)
h2.image(image_from_data_url(cam["image"]), caption=f"Heatmap: {choice.lower()}", use_container_width=True)
if cam["empty"]:
    st.info("No region increased this score, so the heatmap is empty.")
st.caption("The heatmap shows regions that increased the chosen score. Colours are scaled separately for each map: red is the "
           "strongest region of this map, not how serious it is, so red appears even when the answer is \"no\". "
           "It is coarse (12x12 cells) and does not outline lesions.")

st.divider()
st.markdown(f"⚕️ **{R.DISCLAIMER}**")
