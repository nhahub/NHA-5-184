"""FastAPI backend tests (API.py) with the real models, through FastAPI's TestClient (no server needed).
Need FastAPI + httpx + TensorFlow + the v2 model file (the `.venv-tf` environment); skipped otherwise.
No real photos: synthetic fundus-like images and garbage bytes."""
import base64
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_inference_v2 import fundus  # noqa: E402

pytest.importorskip("tensorflow")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import retinograde_inference as R  # noqa: E402
from quality import quality as Q  # noqa: E402

MODEL = os.environ.get(R.MODEL_ENV) or os.path.join(ROOT, R.DEFAULT_MODEL_PATH)
GATE = os.environ.get(Q.MODEL_ENV) or os.path.join(ROOT, Q.DEFAULT_MODEL_PATH)
pytestmark = pytest.mark.skipif(not os.path.isfile(MODEL), reason="real v2 model file not available")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RG_API_LAZY", "1")
    monkeypatch.setenv(R.MODEL_ENV, MODEL)
    monkeypatch.setenv("RG_APP_TEST_NO_GATE", "1")         # gate off unless a test turns it on
    sys.path.insert(0, ROOT)
    import API
    return TestClient(API.app, raise_server_exceptions=False)


def png(img):
    return cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()


def post(client, data, **params):
    return client.post("/predict", files={"file": ("photo.png", data)}, params=params)


def test_home_and_health(client):
    assert client.get("/").status_code == 200
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model"] == R.MODEL_NAME


def test_result_has_grade_flags_review_confidence_and_heatmap(client):
    r = post(client, png(fundus(h=1200, w=1600)))
    assert r.status_code == 200
    j = r.json()
    dr = j["dr"]
    assert 0 <= dr["predicted_class"] <= 4 and dr["predicted_grade"] == R.CLASS_NAMES[dr["predicted_class"]]
    assert abs(sum(dr["probabilities"].values()) - 100) < 0.1
    assert isinstance(dr["referable"], bool) and isinstance(dr["sight_threatening"], bool)
    assert dr["referable"] == (dr["p_referable"] >= dr["thresholds"]["referable"])
    assert 0 < dr["confidence_calibrated"] <= 100
    assert set(j["review"]) == {"needs_review", "reasons"}
    assert j["disclaimer"] == R.DISCLAIMER and j["quality"] is None          # gate off in this test
    cam = j["gradcam"]
    assert cam["target"] == "referable"
    for key in ("image", "prepared_image"):
        raw = base64.b64decode(cam[key].split(",", 1)[1])
        assert cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape == (384, 384, 3)


def test_same_numbers_as_the_verified_pipeline(client):
    """The API must give exactly the pipeline's grade and probabilities (it uses the same code)."""
    data = png(fundus(h=900, w=1200, seed=5))
    j = post(client, data, heatmap="none").json()
    ref = R.RetinoGrade(MODEL).predict(data)
    assert j["dr"]["predicted_class"] == ref["grade"]
    for k, v in ref["probabilities"].items():
        assert abs(j["dr"]["probabilities"][k] - v * 100) <= 0.005 + 1e-9
    assert j["gradcam"] is None


def test_heatmap_target_can_be_chosen(client):
    assert post(client, png(fundus(h=900, w=1200, seed=6)), heatmap="pred").json()["gradcam"]["target"] == "pred"
    assert post(client, png(fundus(h=900, w=1200, seed=6)), heatmap="nonsense").status_code == 400


@pytest.mark.parametrize("data,status,expected", [
    (b"", 400, "empty"),                                                   # crashed with HTTP 500 before
    (b"this is not an image", 400, "not a valid image"),
    (png(np.zeros((8000, 8000, 3), np.uint8)), 400, "too many pixels"),
    (b"\0" * (26 * 1024 * 1024), 413, "larger than"),
])
def test_bad_files_get_a_clear_4xx(client, data, status, expected):
    r = post(client, data)
    assert r.status_code == status and expected in r.json()["detail"]


def test_tiny_image_is_rejected_without_a_grade(client):
    j = post(client, png(np.full((40, 500, 3), 80, np.uint8))).json()
    assert j["quality"]["class"] == "Reject" and j["dr"] is None and j["gradcam"] is None


def test_photo_rejected_by_the_real_gate_gets_no_grade(client, monkeypatch):
    if not os.path.isfile(GATE):
        pytest.skip("quality model not available")
    monkeypatch.setenv("RG_APP_TEST_NO_GATE", "")
    monkeypatch.setenv(Q.MODEL_ENV, GATE)
    j = post(client, png(fundus(h=1200, w=1600))).json()
    assert j["quality"]["action"] == "retake" and j["dr"] is None and j["review"] is None


def test_internal_errors_do_not_leak_details(client, monkeypatch):
    def boom(self, source):
        raise RuntimeError("secret path C:/x")
    monkeypatch.setattr(R.RetinoGrade, "predict", boom)
    r = post(client, png(fundus(h=700, w=900, seed=11)))
    assert r.status_code == 500 and "secret" not in r.text
