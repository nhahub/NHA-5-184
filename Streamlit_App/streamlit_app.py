"""
RetinoGrade demo app: upload one or more fundus photos -> the RetinoGrade API checks quality, grades each photo and
draws a heatmap -> this page shows the results. The models run in the API only (Backend_API/API.py); the page loads
no model.

    uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000   terminal 1, from the project folder
    streamlit run Streamlit_App/streamlit_app.py               terminal 2, localhost only (.streamlit/config.toml)

    RG_API_URL         address of the API (default http://127.0.0.1:8000)
    RG_ALLOW_NETWORK   set to 1 only for a deliberate deployment: other devices may then open the page
Decision support for screening research, not a diagnostic device.
"""
import base64
import datetime as dt
import hashlib
import html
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

st.set_page_config(page_title="RetinoGrade AI", page_icon="👁", layout="wide", initial_sidebar_state="expanded")

API_URL = os.environ.get("RG_API_URL", "http://127.0.0.1:8000").rstrip("/")
START_API = "uvicorn Backend_API.API:app --host 127.0.0.1 --port 8000"
MAX_MB = 25
MAX_MEGAPIXELS = 60                                     # fundus cameras give about 1-20; a tiny file can hide a huge image
SHOWN_SIDE = 1000                                       # the uploaded photo is shrunk to this for display only
CACHE = {"show_spinner": False, "ttl": 600}             # small caches that expire: photos should not pile up in memory
HEATMAPS = {"Referral decision (grade ≥ 2)": "referable", "Predicted grade": "pred"}

# one colour per grade (always shown together with the grade's name, never colour alone)
GRADE_COLORS = ["#2E7D32", "#9A8A00", "#EF6C00", "#D84315", "#C62828"]
GRADE_TEXT = [
    "No signs of diabetic retinopathy were found.",
    "Only microaneurysms: tiny bulges in the walls of small vessels.",
    "More than microaneurysms, but less than severe disease.",
    "Many haemorrhages, beaded veins or abnormal vessels, without new vessel growth.",
    "New, fragile blood vessels growing on the retina.",
]
TEAL, TEAL_DARK, INK, GREY = "#0F8B80", "#134E4A", "#1F2933", "#5F6B73"

CSS = f"""
<style>
.block-container {{padding-top: 3.2rem; max-width: 1280px;}}
[data-testid="stMetricLabel"] p {{font-size: .82rem; white-space: normal;}}
[data-testid="stMetricLabel"] div {{white-space: normal; overflow: visible;}}
[data-testid="stMetricValue"] {{font-size: 1.9rem;}}
.rg-hero {{background: linear-gradient(120deg, {TEAL_DARK} 0%, {TEAL} 100%); color: #fff; border-radius: 18px;
           padding: 22px 28px 20px; margin-bottom: 1.1rem;}}
.rg-hero h1 {{color: #fff; margin: 0; padding: 0; font-size: 2rem; font-weight: 750; letter-spacing: -0.01em;}}
.rg-hero p {{color: #D5EFEB; margin: 4px 0 12px; font-size: 1.02rem;}}
.rg-pill {{display: inline-block; padding: 3px 11px; margin: 0 6px 4px 0; border-radius: 999px; font-size: .78rem;
           background: rgba(255,255,255,.16); color: #fff;}}
.rg-step {{border: 1px solid #D6E2E0; border-radius: 14px; padding: 16px 18px; height: 100%; background: #FBFDFD;}}
.rg-step .n {{display: inline-block; width: 26px; height: 26px; line-height: 26px; text-align: center; border-radius: 50%;
             background: {TEAL}; color: #fff; font-weight: 700; font-size: .85rem; margin-bottom: 6px;}}
.rg-step b {{display: block; color: {TEAL_DARK}; margin-bottom: 2px;}}
.rg-step span {{color: {GREY}; font-size: .9rem;}}
.rg-grade {{border-left: 7px solid var(--c); background: #F4F8F8; border-radius: 14px; padding: 14px 18px; margin: 4px 0 10px;}}
.rg-grade .lbl {{font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; color: {GREY};}}
.rg-grade .big {{font-size: 2.05rem; font-weight: 760; color: var(--c); line-height: 1.15; margin: 2px 0 4px;}}
.rg-grade .desc {{color: {INK}; font-size: .95rem;}}
.rg-scale {{display: flex; gap: 5px; margin: 4px 0 12px;}}
.rg-scale div {{flex: 1; text-align: center; padding: 7px 2px; border-radius: 9px; font-size: .74rem; line-height: 1.2;
               background: #EEF3F3; color: {GREY};}}
.rg-scale div.on {{background: var(--c); color: #fff; font-weight: 700; box-shadow: 0 2px 8px rgba(0,0,0,.18);}}
.rg-triage {{border-radius: 14px; padding: 12px 16px; margin: 10px 0 6px; background: var(--bg); border: 1px solid var(--c);}}
.rg-triage b {{color: var(--c); font-size: 1.05rem;}}
.rg-triage div {{color: {INK}; font-size: .9rem; margin-top: 2px;}}
.rg-flag {{margin: 10px 0 16px;}}
.rg-flag .top {{display: flex; justify-content: space-between; font-size: .9rem; color: {INK}; margin-bottom: 5px;}}
.rg-flag .track {{position: relative; height: 12px; border-radius: 6px; background: #E8EEEE;}}
.rg-flag .fill {{position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px;}}
.rg-flag .mark {{position: absolute; top: -4px; bottom: -4px; width: 3px; background: {INK}; border-radius: 2px;}}
.rg-legend {{height: 10px; border-radius: 6px; margin: 4px 0 2px;
             background: linear-gradient(90deg, #00008F, #0000FF, #00FFFF, #FFFF00, #FF0000, #800000);}}
.rg-legend-txt {{display: flex; justify-content: space-between; font-size: .78rem; color: {GREY};}}
.rg-side-row {{font-size: .86rem; padding: 5px 0; border-bottom: 1px solid #E3ECEB;}}
.rg-dot {{display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px;}}
</style>
"""


class ApiError(Exception):
    """A message from the API that can be shown on the page as it is."""


# --- talking to the API ---
@st.cache_data(max_entries=4, **CACHE)
def decode(data: bytes) -> np.ndarray:
    """Bytes -> RGB, refusing images with too many pixels before they are decoded (only the header is read)."""
    try:
        w, h = Image.open(io.BytesIO(data)).size
    except Image.DecompressionBombError:
        raise ValueError(f"It has too many pixels; the limit is {MAX_MEGAPIXELS} megapixels.") from None
    except Exception:
        raise ValueError("The file is not a valid image.") from None
    if w * h > MAX_MEGAPIXELS * 1e6:
        raise ValueError(f"It has too many pixels ({w}×{h}); the limit is {MAX_MEGAPIXELS} megapixels.")
    return R.load_rgb(data)


@st.cache_data(max_entries=24, **CACHE)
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


@st.cache_data(ttl=15, show_spinner=False)
def api_health():
    """The API's /health answer, or None when it cannot be reached (shown in the sidebar only)."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


class ApiDown(Exception):
    """The API cannot be reached at all: nothing on the page can work."""


def call_api(data: bytes, heatmap: str):
    """(result, None) or (None, readable message). Raises ApiDown when the API is not running."""
    try:
        return analyse(data, heatmap), None
    except requests.exceptions.ConnectionError:
        raise ApiDown from None
    except requests.exceptions.Timeout:
        return None, "The analysis took too long. Please try again."
    except ApiError as e:
        return None, f"The photo could not be analysed. {e}"
    except Exception:
        logging.exception("analysis failed")            # details go to the terminal, not to the page
        return None, "The photo could not be analysed. Please try another photo; the details are in the API terminal."


# --- small helpers ---
def image_from_data_url(url: str) -> np.ndarray:
    """A picture sent by the API (PNG data URL) -> an RGB image to show on the page."""
    return np.array(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"))


def percent(p: float) -> str:
    """p in 0..1. Never '100%': the model is never certain."""
    return ">99%" if p >= 0.995 else f"{p:.0%}"


def shrink(img: np.ndarray) -> np.ndarray:
    """Make a big photo smaller for display only (the API always gets the original)."""
    f = SHOWN_SIDE / max(img.shape[:2])
    return img if f >= 1 else cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def blend(prepared: np.ndarray, overlay: np.ndarray, strength: float) -> np.ndarray:
    """strength 0 -> the prepared photo, 1 -> the heatmap exactly as the API drew it."""
    mixed = prepared.astype(np.float32) * (1 - strength) + overlay.astype(np.float32) * strength
    return np.clip(mixed, 0, 255).astype(np.uint8)


def probability_chart(probs_percent: dict, grade: int) -> alt.Chart:
    """Grades 0-4 from top to bottom on a fixed 0-100% axis, so bars can be compared between photos.
    The predicted grade is drawn in its colour, the others in grey."""
    d = pd.DataFrame({"grade": [f"{k} {n}" for k, n in enumerate(R.CLASS_NAMES)],
                      "probability": [probs_percent[n] / 100 for n in R.CLASS_NAMES],
                      "colour": [GRADE_COLORS[k] if k == grade else "#B8C7C5" for k in range(5)]})
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=True), title=None),
        y=alt.Y("grade:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
        color=alt.Color("colour:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("grade:N", title="Grade"), alt.Tooltip("probability:Q", title="Probability", format=".1%")],
    )
    labels = bars.mark_text(align="left", dx=5, fontSize=12, color=INK).encode(
        text=alt.Text("probability:Q", format=".1%"), color=alt.value(INK))
    return (bars + labels).properties(height=220)


def triage(dr: dict) -> tuple:
    """What the two flags mean for screening, in words: (title, explanation, colour, background)."""
    if dr["sight_threatening"]:
        return ("Urgent referral suggested", "The model flags possible sight-threatening disease (grade 3 or higher).",
                "#C62828", "#FDECEC")
    if dr["referable"]:
        return ("Referral suggested", "The model flags referable disease (grade 2 or higher).", "#E65100", "#FFF3E6")
    return ("No referral flag", "Nothing here calls for a referral; routine re-screening as usual.", "#2E7D32", "#EAF6EC")


def grade_scale_html(g: int) -> str:
    cells = "".join(f'<div class="{"on" if k == g else ""}" style="--c:{GRADE_COLORS[k]}">{k}<br>{n}</div>'
                    for k, n in enumerate(R.CLASS_NAMES))
    return f'<div class="rg-scale">{cells}</div>'


def flag_bar_html(label: str, p: float, threshold: float, on: bool, colour: str) -> str:
    """A probability bar with the threshold marked; p and threshold in 0..1."""
    state = "flag ON" if on else "flag off"
    return (f'<div class="rg-flag"><div class="top"><span>{label}</span>'
            f'<span><b>{p:.1%}</b> · threshold {threshold:.1%} · <b>{state}</b></span></div>'
            f'<div class="track"><div class="fill" style="width:{min(p, 1) * 100:.1f}%;background:{colour}"></div>'
            f'<div class="mark" style="left:{threshold * 100:.1f}%" title="threshold"></div></div></div>')


def report_html(name: str, result: dict, when: str) -> str:
    """A self-contained HTML report of one photo, for download (no uploaded photo inside, only what the API sent)."""
    q, dr, rev, cam = result["quality"], result["dr"], result["review"], result["gradcam"]
    e = html.escape
    rows = "".join(f"<tr><td>{k} {e(n)}</td><td>{dr['probabilities'][n]:.1f}%</td></tr>"
                   for k, n in enumerate(R.CLASS_NAMES))
    reasons = "".join(f"<li>{e(r)}</li>" for r in (rev or {}).get("reasons", [])) or "<li>None</li>"
    pics = ""
    if cam:
        pics = (f'<h2>Heatmap ({e(cam["target_name"])})</h2><div class="pics"><figure><img src="{cam["prepared_image"]}">'
                f'<figcaption>Prepared image</figcaption></figure><figure><img src="{cam["image"]}">'
                f'<figcaption>Grad-CAM heatmap</figcaption></figure></div>')
    t = dr["thresholds"]
    title, text, colour, _ = triage(dr)
    quality = f"{e(q['class'])}: {e(q['message'])}" if q else "Not checked (quality model not available)"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>RetinoGrade report: {e(name)}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;color:{INK};max-width:820px;margin:32px auto;padding:0 20px}}
h1{{color:{TEAL_DARK};margin-bottom:0}} h2{{color:{TEAL_DARK};font-size:1.1rem;margin-top:26px}}
.sub{{color:{GREY}}} .grade{{font-size:1.7rem;font-weight:700;color:{GRADE_COLORS[dr['predicted_class']]}}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #C9D4D3;padding:6px 10px;text-align:left}}
th{{background:{TEAL_DARK};color:#fff}} .pics{{display:flex;gap:16px}} figure{{margin:0;flex:1}} img{{width:100%;border-radius:8px}}
figcaption{{color:{GREY};font-size:.85rem;text-align:center}} .note{{background:#FFF4EC;border-left:5px solid #C2410C;padding:10px 14px;margin-top:28px}}
</style></head><body><h1>RetinoGrade AI report</h1>
<div class="sub">Photo: {e(name)} · Model: {e(result['model_name'])} · {e(when)}</div>
<h2>Result</h2><div class="grade">Grade {dr['predicted_class']} – {e(dr['predicted_grade'])}</div>
<p><b style="color:{colour}">{title}.</b> {text}</p>
<table><tr><th>Item</th><th>Value</th></tr>
<tr><td>Image quality</td><td>{quality}</td></tr>
<tr><td>Calibrated confidence</td><td>{percent(dr['confidence_calibrated'] / 100)}</td></tr>
<tr><td>Referable DR (grade ≥ 2)</td><td>{'YES' if dr['referable'] else 'no'} (P = {dr['p_referable']:.1f}%, threshold {t['referable']:.1f}%)</td></tr>
<tr><td>Sight-threatening DR (grade ≥ 3)</td><td>{'YES' if dr['sight_threatening'] else 'no'} (P = {dr['p_sight_threatening']:.1f}%, threshold {t['sight_threatening']:.1f}%)</td></tr>
<tr><td>Needs human review</td><td>{'YES' if rev and rev['needs_review'] else 'no'}</td></tr></table>
<h2>Reasons for human review</h2><ul>{reasons}</ul>
<h2>Probability of each grade</h2><table><tr><th>Grade</th><th>Probability</th></tr>{rows}</table>
{pics}<div class="note"><b>{e(R.DISCLAIMER)}</b></div></body></html>"""


def uploaded_files():
    """[(name, bytes), ...] of the uploaded photos. With RG_APP_TEST=1 the tests place the photo bytes, or a list of
    (name, bytes), in st.session_state["test_bytes"] (Streamlit's test harness cannot press the upload button)."""
    if os.environ.get("RG_APP_TEST") and "test_bytes" in st.session_state:
        given = st.session_state["test_bytes"]
        return list(given) if isinstance(given, list) else [("test photo.png", given)]
    ups = st.file_uploader("Upload fundus photos (PNG or JPG)", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                           help=f"One photo per eye; up to {MAX_MB} MB each. You can drop several photos at once.")
    return [(u.name, u.getvalue()) for u in ups or []]


def check_file(name: str, data: bytes):
    """(image, None) or (None, readable message) for one uploaded file."""
    if len(data) > MAX_MB * 1024 * 1024:
        return None, f"**{name}** is larger than {MAX_MB} MB."
    try:
        img = decode(data)
    except ValueError as e:
        return None, f"**{name}** could not be read as an image. {e}"
    if min(img.shape[:2]) < Q.MIN_SIDE:
        return None, f"**{name}**: the image is too small ({img.shape[1]}×{img.shape[0]} px). Please upload the original photo."
    return img, None


# --- the page ---
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f"""<div class="rg-hero"><h1>👁 RetinoGrade AI</h1>
<p>Diabetic retinopathy grading with an image-quality check and a visual explanation</p>
<span class="rg-pill">Model {html.escape(R.MODEL_NAME)}</span><span class="rg-pill">5 grades (0-4)</span>
<span class="rg-pill">Quality gate</span><span class="rg-pill">Grad-CAM heatmap</span>
<span class="rg-pill">Research prototype</span></div>""", unsafe_allow_html=True)

# outside the project folder Streamlit would listen to the network
if st.get_option("server.address") not in ("localhost", "127.0.0.1", "::1") and not os.environ.get("RG_ALLOW_NETWORK"):
    st.error("Stopped: other devices on the network could open this page. Start the app from the project folder, "
             "or add --server.address localhost to the command.")
    st.stop()

with st.sidebar:
    st.markdown(f"<h3 style='color:{TEAL_DARK};margin-bottom:0'>RetinoGrade AI</h3>", unsafe_allow_html=True)
    health = api_health()
    if health:
        gate = "with quality gate" if health.get("quality_gate") else "quality gate missing"
        st.markdown(f"<span class='rg-dot' style='background:#2E7D32'></span>API online · {gate}", unsafe_allow_html=True)
    else:
        st.markdown("<span class='rg-dot' style='background:#C62828'></span>API not reachable", unsafe_allow_html=True)
    st.divider()
    st.markdown("**The five grades**")
    for k, n in enumerate(R.CLASS_NAMES):
        st.markdown(f"<div class='rg-side-row'><span class='rg-dot' style='background:{GRADE_COLORS[k]}'></span>"
                    f"<b>{k}</b> · {n}</div>", unsafe_allow_html=True)
    st.caption("Referable = grade 2 or higher · Sight-threatening = grade 3 or higher")
    st.divider()
    st.warning("Research prototype for decision support. It must not be used to diagnose or treat patients. "
               "Every result needs a qualified eye-care professional.")

files = uploaded_files()
if not files:
    st.info("Waiting for a photo. Upload a retinal (fundus) photo above to start.")
    steps = [("Quality check", "A first model decides whether the photo is clear enough to grade. Unusable photos get "
                               "no grade, only a request for a new one."),
             ("Grade and flags", "The grading model gives a grade from 0 to 4 and flags referable and "
                                 "sight-threatening disease."),
             ("Explanation", "A Grad-CAM heatmap shows which parts of the retina drove the decision.")]
    for col, (i, (title, text)) in zip(st.columns(3), enumerate(steps, 1)):
        col.markdown(f"<div class='rg-step'><span class='n'>{i}</span><b>{title}</b><span>{text}</span></div>",
                     unsafe_allow_html=True)
    with st.expander("Tips for a good photo"):
        st.markdown("- Use the original photo from the fundus camera, not a screenshot or a phone picture of a screen.\n"
                    "- The whole round retina should be visible and in focus.\n"
                    "- Very dark, blurred or overexposed photos will be refused by the quality check.")
    st.stop()

# check every file before calling the API
photos, problems = [], []
for name, data in files:
    img, problem = check_file(name, data)
    if problem:
        problems.append(problem)
    else:
        photos.append((name, data, img))
for p in problems:
    st.error(p)
if not photos:
    st.stop()

choice = st.session_state.get("heatmap_choice", next(iter(HEATMAPS)))
target = HEATMAPS[choice]
results = {}
try:
    with st.spinner(f"Analysing {len(photos)} photo{'s' if len(photos) > 1 else ''}..."):
        bar = st.progress(0.0) if len(photos) > 1 else None
        for i, (name, data, _) in enumerate(photos):
            results[name] = call_api(data, target)
            if bar:
                bar.progress((i + 1) / len(photos))
        if bar:
            bar.empty()
except ApiDown:
    st.error(f"The RetinoGrade API is not running at {API_URL}. Start it in a second terminal, from the project "
             f"folder: `{START_API}`")
    st.stop()


# this session's results, newest first (kept in memory only, for this browser tab)
history = st.session_state.setdefault("history", {})
for n, d, _ in photos:
    res, err = results[n]
    if not err:
        key = hashlib.sha1(d).hexdigest()[:12]
        history.pop(key, None)
        history[key] = (n, res["dr"]["predicted_class"] if res["dr"] else None)
with st.sidebar:
    st.divider()
    st.markdown("**This session**")
    for n, gr in list(history.values())[::-1][:8]:
        label = f"{gr} · {R.CLASS_NAMES[gr]}" if gr is not None else "retake photo"
        colour = GRADE_COLORS[gr] if gr is not None else "#9AA5A4"
        st.markdown(f"<div class='rg-side-row'><span class='rg-dot' style='background:{colour}'></span>"
                    f"{html.escape(n)} → {label}</div>", unsafe_allow_html=True)


def summary_row(name: str) -> dict:
    res, err = results[name]
    if err:
        return {"Photo": name, "Quality": "–", "Grade": "Not analysed", "Confidence": "–",
                "Referable": "–", "Sight-threatening": "–", "Review": "–"}
    q, dr = res["quality"], res["dr"]
    if dr is None:
        return {"Photo": name, "Quality": q["class"] if q else "–", "Grade": "Retake photo", "Confidence": "–",
                "Referable": "–", "Sight-threatening": "–", "Review": "–"}
    return {"Photo": name, "Quality": q["class"] if q else "not checked",
            "Grade": f"{dr['predicted_class']} · {dr['predicted_grade']}",
            "Confidence": percent(dr["confidence_calibrated"] / 100),
            "Referable": "YES" if dr["referable"] else "no",
            "Sight-threatening": "YES" if dr["sight_threatening"] else "no",
            "Review": "needed" if res["review"]["needs_review"] else "–"}


names = [p[0] for p in photos]
selected = names[0]
if len(photos) > 1:
    st.subheader(f"Screening list · {len(photos)} photos")
    table = pd.DataFrame([summary_row(n) for n in names])
    st.dataframe(table, hide_index=True, use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Referable", int((table["Referable"] == "YES").sum()))
    c2.metric("Sight-threatening", int((table["Sight-threatening"] == "YES").sum()))
    c3.metric("Need a new photo or review", int(table["Grade"].isin(["Retake photo", "Not analysed"]).sum()
                                                 + (table["Review"] == "needed").sum()))
    selected = st.selectbox("Show the details of", names)
    st.divider()

name, data, img = next(p for p in photos if p[0] == selected)
result, error = results[selected]
if error:
    st.error(error)
    st.stop()

quality, dr = result["quality"], result["dr"]
left, right = st.columns([5, 6], gap="large")
with left:
    st.image(shrink(img), caption=f"{name} · {img.shape[1]}×{img.shape[0]} px", use_container_width=True)

with right:
    if quality is None:
        st.warning("The quality model is not available. Image quality was NOT checked.")
    elif quality["action"] == "retake":
        st.error(f"❌ {quality['message']}")
        st.markdown("No grade is shown for a photo that cannot be judged reliably. Please take a new photo: "
                    "well lit, in focus, with the whole retina visible.")
        if quality["probabilities"]:
            st.caption("Quality check: " + " · ".join(f"{n} {v / 100:.0%}" for n, v in quality["probabilities"].items()))
        st.divider()
        st.markdown(f"⚕️ **{R.DISCLAIMER}**")
        st.stop()
    elif quality["action"] == "warn":
        st.warning(f"⚠️ {quality['message']}")
    else:
        st.success(f"✅ {quality['message']}")

    g = dr["predicted_class"]
    st.markdown(f"<div class='rg-grade' style='--c:{GRADE_COLORS[g]}'><div class='lbl'>Predicted grade</div>"
                f"<div class='big'>Grade {g} – {html.escape(dr['predicted_grade'])}</div>"
                f"<div class='desc'>{GRADE_TEXT[g]}</div></div>" + grade_scale_html(g), unsafe_allow_html=True)

    t = dr["thresholds"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Calibrated confidence", percent(dr["confidence_calibrated"] / 100),
              help="Temperature-scaled probability of the predicted grade (see docs/components/calibration_review.md).")
    m2.metric("Referable DR (grade ≥ 2)", "YES" if dr["referable"] else "no",
              help=f"P(grade ≥ 2) = {dr['p_referable'] / 100:.2f}, threshold {t['referable'] / 100:.2f}")
    m3.metric("Sight-threatening DR (grade ≥ 3)", "YES" if dr["sight_threatening"] else "no",
              help=f"P(grade ≥ 3) = {dr['p_sight_threatening'] / 100:.3f}, threshold {t['sight_threatening'] / 100:.3f}")

    title, text, colour, bg = triage(dr)
    st.markdown(f"<div class='rg-triage' style='--c:{colour};--bg:{bg}'><b>{title}</b><div>{text} "
                f"A qualified professional must confirm it.</div></div>", unsafe_allow_html=True)
    rev = result["review"]
    if rev and rev["needs_review"]:
        st.error("👤 **Needs human review**\n\n" + "\n".join(f"- {r}" for r in rev["reasons"]))

tab_map, tab_prob, tab_report = st.tabs(["🔥 Heatmap", "📊 Probabilities", "📄 Report"])

with tab_map:
    c1, c2 = st.columns([3, 2])
    c1.radio("Explain", list(HEATMAPS), horizontal=True, key="heatmap_choice",
             help="The referral map is the default: on IDRiD it pointed at real lesions more often than the "
                  "predicted-grade map.")
    strength = c2.slider("Heatmap strength", 0, 100, 100, step=5, format="%d%%",
                         help="Slide to the left to fade the heatmap and see the retina underneath.")
    cam = result["gradcam"]
    prepared = image_from_data_url(cam["prepared_image"])
    h1, h2 = st.columns(2)
    h1.image(prepared, caption="Prepared image the model sees (cropped, 384×384, contrast-enhanced)",
             use_container_width=True)
    h2.image(blend(prepared, image_from_data_url(cam["image"]), strength / 100),
             caption=f"Heatmap: {choice.lower()}", use_container_width=True)
    if cam["empty"]:
        st.info("No region increased this score, so the heatmap is empty.")
    st.markdown("<div class='rg-legend'></div><div class='rg-legend-txt'><span>little influence</span>"
                "<span>strongest influence in this photo</span></div>", unsafe_allow_html=True)
    st.caption("The heatmap shows regions that increased the chosen score. Colours are scaled separately for each map: red "
               "is the strongest region of this map, not how serious it is, so red appears even when the answer is "
               "\"no\". It is coarse (12x12 cells) and does not outline lesions.")

with tab_prob:
    st.altair_chart(probability_chart(dr["probabilities"], g), use_container_width=True)
    st.caption("The bars are the model's raw probabilities. The calibrated confidence above is adjusted, "
               "so it can differ from the longest bar.")
    st.markdown("**The two referral flags**")
    st.markdown(flag_bar_html("Referable (grade ≥ 2)", dr["p_referable"] / 100, t["referable"] / 100,
                              dr["referable"], "#E65100")
                + flag_bar_html("Sight-threatening (grade ≥ 3)", dr["p_sight_threatening"] / 100,
                                t["sight_threatening"] / 100, dr["sight_threatening"], "#C62828"),
                unsafe_allow_html=True)
    st.caption("A flag is on when its probability reaches the black mark. The thresholds were fixed before testing, "
               "so the flags can be on although the predicted grade is lower.")

with tab_report:
    when = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    st.markdown("Download a one-page summary of this photo's result: grade, flags, confidence, review reasons, "
                "probabilities and heatmap. The uploaded photo itself is not included.")
    stem = os.path.splitext(os.path.basename(name))[0] or "photo"
    st.download_button("⬇️ Download report (HTML)", report_html(name, result, when),
                       file_name=f"retinograde_{stem}.html", mime="text/html", type="primary")
    st.caption("Open the file in any browser; use the browser's Print → Save as PDF to keep a PDF copy.")

st.divider()
st.markdown(f"⚕️ **{R.DISCLAIMER}**")
