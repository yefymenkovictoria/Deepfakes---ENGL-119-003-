"""Tests for the OPTIONAL HQ Swap backend: the Fast/HQ switch and the missing-model fallback.

Author: Victoria Yefymenko -- ENGL 119 Section 003
Run:  python -m pytest -q tests

These tests never load the real 550 MB model: a small fake swapper stands in for it,
so they run in under a second and work even where insightface is not installed.
To also smoke-test the real model on this computer:  HQ_TESTS=1 python -m pytest -q tests
"""
import os
import time

import cv2
import numpy as np
import pytest

import simulator.app as A
import simulator.hq_swap as H
from tests.synthetic import tutte_mesh, sample_frame

CONSENT = {"adult": True, "consent": True}


class Stub:
    """Pretends to be MediaPipe (see test_app.py)."""
    def track(self, img, t): return tutte_mesh((img.shape[1] // 2, img.shape[0] // 2), (80, 100))
    def detect_still(self, img): return tutte_mesh((img.shape[1] // 2, img.shape[0] // 2), (80, 100))


class FakeSwapper:
    """Stands in for HQSwapper: 'swaps' by inverting the image, and records what happened."""
    providers = ["CPUExecutionProvider"]
    every_other = False

    def __init__(self):
        self.renders = 0
        self.has_source = False
        self.cleared = False

    def set_source(self, img):
        self.has_source = True
        return True

    def clear_source(self):
        self.has_source = False
        self.cleared = True

    def render(self, frame, pts, strength):
        self.renders += 1
        return 255 - frame, True


def _jpg():
    return cv2.imencode(".jpg", sample_frame())[1].tobytes()


def _client_with_reference():
    c = A.app.test_client()
    h = {"X-Consent-Token": c.post("/api/consent", json=CONSENT).get_json()["token"]}
    assert c.post("/api/reference", data=_jpg(), headers=h).status_code == 200
    return c, h


def _ready_manager():
    mgr = H.HQManager(factory=FakeSwapper)
    mgr.ensure_loading()
    for _ in range(100):                          # loads on a background thread
        if mgr.state == "ready":
            break
        time.sleep(0.01)
    assert mgr.state == "ready"
    return mgr


def setup_function():
    A._tracker = Stub()
    A._engine.set_reference(None)
    A._hq = H.HQManager()


# ------------------------------------------------------------------ missing-model fallback
def test_missing_model_falls_back_to_fast(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "SWAP_MODEL", tmp_path / "inswapper_128.onnx")      # not there
    A._hq = H.HQManager()
    c, h = _client_with_reference()
    r = c.post("/api/frame?mode=swap&backend=hq", data=_jpg(), headers=h)
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert r.headers["X-Backend"] == "fast"                    # still shows a (classical) swap
    assert r.headers["X-HQ-State"] == "unavailable"
    assert "inswapper_128.onnx" in r.headers["X-HQ-Note"]      # clear message for the UI
    st = c.get("/api/status").get_json()["hq"]
    assert st["state"] == "unavailable" and "inswapper_128.onnx" in st["reason"]


def test_hq_swapper_refuses_to_start_without_files(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "BUFFALO_DIR", tmp_path / "buffalo_l")
    with pytest.raises(H.HQUnavailable) as e:
        H.HQSwapper()
    assert "buffalo_l" in str(e.value) and "Fast" in str(e.value)


def test_hq_never_downloads(monkeypatch, tmp_path):
    # If anything tried insightface's downloader, this would blow up.
    try:
        import insightface.utils.storage as storage
    except Exception:
        pytest.skip("insightface not installed (optional)")
    def boom(*a, **k): raise AssertionError("tried to download a model")
    monkeypatch.setattr(storage, "download", boom)
    monkeypatch.setattr(storage, "download_onnx", boom)
    monkeypatch.setattr(H, "SWAP_MODEL", tmp_path / "missing.onnx")
    with pytest.raises(H.HQUnavailable):
        H.HQSwapper()


# ------------------------------------------------------------------ the backend switch
def test_backend_switch_picks_hq_or_fast():
    A._hq = _ready_manager()
    sw = A._hq.swapper
    c, h = _client_with_reference()
    r = c.post("/api/frame?mode=swap&backend=hq", data=_jpg(), headers=h)
    assert r.headers["X-Backend"] == "hq" and sw.renders == 1
    r = c.post("/api/frame?mode=swap&backend=fast", data=_jpg(), headers=h)
    assert r.headers["X-Backend"] == "fast" and sw.renders == 1           # HQ not used
    r = c.post("/api/frame?mode=forge&backend=hq", data=_jpg(), headers=h)
    assert r.headers["X-Backend"] == "fast" and sw.renders == 1           # HQ is a swap backend only


def test_hq_is_off_by_default():
    c, h = _client_with_reference()
    r = c.post("/api/frame?mode=swap", data=_jpg(), headers=h)            # no backend given
    assert r.headers["X-Backend"] == "fast"
    assert A._hq.state == "off"                                          # never even loaded


def test_hq_without_reference_falls_back_with_message():
    A._hq = _ready_manager()
    c = A.app.test_client()
    h = {"X-Consent-Token": c.post("/api/consent", json=CONSENT).get_json()["token"]}
    r = c.post("/api/frame?mode=swap&backend=hq", data=_jpg(), headers=h)
    assert r.headers["X-Backend"] == "fast" and "reference" in r.headers["X-HQ-Note"]


def test_hq_still_needs_consent():
    A._hq = _ready_manager()
    r = A.app.test_client().post("/api/frame?mode=swap&backend=hq", data=_jpg())
    assert r.status_code == 403 and A._hq.swapper.renders == 0


def test_next_visitor_forgets_hq_identity():
    A._hq = _ready_manager()
    sw = A._hq.swapper
    c, h = _client_with_reference()
    c.post("/api/frame?mode=swap&backend=hq", data=_jpg(), headers=h)
    assert sw.has_source
    c.post("/api/session/end", headers=h)
    assert sw.cleared and not sw.has_source


def test_hq_output_still_carries_the_badge():
    A._hq = _ready_manager()
    c, h = _client_with_reference()
    r = c.post("/api/frame?mode=swap&backend=hq", data=_jpg(), headers=h)
    out = cv2.imdecode(np.frombuffer(r.data, np.uint8), cv2.IMREAD_COLOR)
    hgt = out.shape[0]
    badge = out[hgt - 24: hgt - 10, 10:60]
    assert badge.mean() < 90                         # dark badge box drawn over the inverted frame


# ------------------------------------------------------------------ small pieces
def test_providers_are_coreml_or_cpu_only():
    got = H.pick_providers(["AzureExecutionProvider", "CPUExecutionProvider", "CoreMLExecutionProvider"])
    assert got == ["CoreMLExecutionProvider", "CPUExecutionProvider"]       # never the cloud one
    assert H.pick_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_similarity_transform_recovers_a_known_move():
    src = np.array([[10, 10], [50, 12], [30, 30], [15, 50], [45, 52]], np.float32)
    ang, s, t = np.deg2rad(20), 1.7, np.array([5.0, -3.0])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = (s * src @ R.T + t).astype(np.float32)
    M = H.similarity_transform(src, dst)
    assert np.allclose(np.hstack([src, np.ones((5, 1))]) @ M.T, dst, atol=1e-3)


def test_header_text_is_ascii():
    assert A._header_text("café – ok") == "caf? ? ok"


# ------------------------------------------------------------------ optional: real model
@pytest.mark.skipif(not os.environ.get("HQ_TESTS"), reason="set HQ_TESTS=1 to load the real 550 MB model")
def test_real_hq_model_loads_and_is_safe_without_source():
    if H.missing_files():
        pytest.skip("HQ model files not present")
    sw = H.HQSwapper()
    assert set(sw.providers) <= set(H.ALLOWED_PROVIDERS)
    f = sample_frame()
    out, swapped = sw.render(f, None, 1.0)
    assert out is f and not swapped                  # no reference identity -> nothing changes
