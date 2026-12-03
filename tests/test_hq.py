# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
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

    def __init__(self):
        self.renders = 0
        self.has_source = False
        self.cleared = False
        self.last_enhancer = "never called"

    def set_source(self, img):
        self.has_source = True
        return True

    def clear_source(self):
        self.has_source = False
        self.cleared = True

    def render(self, frame, pts, strength, enhancer=None, enh_blend=0.8, quality=None):
        self.renders += 1
        self.last_enhancer = enhancer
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
    monkeypatch.setattr(H, "SWAP_CANDIDATES", [tmp_path / "inswapper_128_fp16.onnx",
                                               tmp_path / "inswapper_128.onnx"])   # not there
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
    monkeypatch.setattr(H, "SWAP_CANDIDATES", [tmp_path / "missing.onnx"])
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


@pytest.mark.skipif(not os.environ.get("HQ_TESTS"), reason="set HQ_TESTS=1 to load the real 550 MB model")
def test_real_hq_model_renders_every_quality():
    """crude / standard / high all swap the face; crude is the plainest (hard edge, no
    colour match), so it differs most from the live frame around the face edge."""
    if H.missing_files():
        pytest.skip("HQ model files not present")
    from simulator.landmarks import FaceTracker
    sw = H.HQSwapper()
    rng = np.random.default_rng(0)
    lat = rng.normal(size=(1, 512)).astype(np.float32)
    sw._latent = lat / np.linalg.norm(lat)
    tr = FaceTracker()
    f = cv2.resize(sample_frame(), (480, 360))
    outs = {}
    for q in H.QUALITIES:
        for _ in range(12):
            out, swapped = sw.render(f, tr.track(f, time.monotonic()), 1.0, quality=q)
        assert swapped and out.shape == f.shape and sw.quality == q
        outs[q] = out
    assert not np.array_equal(outs["crude"], outs["standard"])


# ------------------------------------------------------------------ face enhancer (step 1)
import simulator.enhancer as E


class FakeAsyncEnhancer:
    """Stands in for AsyncEnhancer (no 377 MB model needed)."""
    def __init__(self): self.resets = 0; self.enhancer = type("N", (), {"name": "fake"})(); self.ms = 1.0
    def submit(self, crop): pass
    def latest(self): return None
    def reset(self): self.resets += 1


def _manager_with(enh_factory):
    mgr = H.HQManager(factory=FakeSwapper, enh_factory=enh_factory)
    mgr.ensure_loading()
    for _ in range(100):
        if mgr.state == "ready":
            break
        time.sleep(0.01)
    return mgr


def _wait(pred):
    for _ in range(200):
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_enhancer_missing_shows_message_and_hq_keeps_running(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "MODELS", tmp_path)                    # no codeformer/gfpgan here
    A._hq = _manager_with(None)
    c, h = _client_with_reference()
    r = c.post("/api/frame?mode=swap&backend=hq&enh=1", data=_jpg(), headers=h)
    assert r.headers["X-Backend"] == "hq"                         # swap still runs
    assert "GFPGANv1.4.onnx" in r.headers["X-HQ-Note"]          # default enhancer is GFPGAN
    assert A._hq.swapper.last_enhancer is None
    with pytest.raises(E.EnhancerUnavailable):
        E.FaceEnhancer()


def test_enhancer_toggle_passes_enhancer_only_when_on():
    A._hq = _manager_with(FakeAsyncEnhancer)
    c, h = _client_with_reference()
    c.post("/api/frame?mode=swap&backend=hq&enh=1", data=_jpg(), headers=h)    # starts loading
    assert _wait(lambda: A._hq.enh_state == "ready")
    c.post("/api/frame?mode=swap&backend=hq&enh=1&enh_blend=40", data=_jpg(), headers=h)
    assert isinstance(A._hq.swapper.last_enhancer, FakeAsyncEnhancer)
    c.post("/api/frame?mode=swap&backend=hq&enh=0", data=_jpg(), headers=h)
    assert A._hq.swapper.last_enhancer is None


def test_next_visitor_resets_enhancer():
    A._hq = _manager_with(FakeAsyncEnhancer)
    A._hq.ensure_enhancer(); assert _wait(lambda: A._hq.enh_state == "ready")
    c, h = _client_with_reference()
    c.post("/api/session/end", headers=h)
    assert A._hq.enhancer.resets >= 1


def test_async_enhancer_drops_results_from_before_reset():
    gate = __import__("threading").Event()
    class Slow:
        name = "slow"
        def enhance(self, crop): gate.wait(2); return 255 - crop
    ae = E.AsyncEnhancer(Slow())
    ae.submit(np.zeros((8, 8, 3), np.uint8))
    time.sleep(0.05)                 # worker is now busy with the old visitor's face
    ae.reset()
    gate.set()
    time.sleep(0.1)
    assert ae.latest() is None       # the old face never comes back
    ae.submit(np.zeros((8, 8, 3), np.uint8))
    assert _wait(lambda: ae.latest() is not None)
    ae.close()


def test_enhancer_detail_only_where_face_unchanged():
    face = np.full((512, 512, 3), 120, np.uint8)
    inp = face.copy()
    enhanced = np.full((512, 512, 3), 140, np.uint8)               # "+20 detail" everywhere
    class Latest:
        def submit(self, c): pass
        def latest(self): return (inp, enhanced, 1)
    now = face.copy()
    now[:, 300:] = 200                                             # right side changed (mouth moved)
    sw = H.HQSwapper.__new__(H.HQSwapper)
    out = sw._add_enhancer_detail(now, Latest(), 1.0)
    assert abs(int(out[256, 100, 0]) - 140) <= 1                   # unchanged area: full detail
    assert abs(int(out[256, 450, 0]) - 200) <= 1                   # changed area: no ghost detail
    half = sw._add_enhancer_detail(face, Latest(), 0.5)
    assert abs(int(half[256, 100, 0]) - 130) <= 1                  # blend slider scales it


def test_512_pipeline_round_trip_is_aligned():
    # If the "swap" returns the face unchanged, lifting to 512 and pasting back must
    # reproduce the frame: proves the crop/inverse-warp maths line up.
    f = cv2.resize(sample_frame(), (480, 360))
    kps = np.array([[200, 150], [280, 150], [240, 190], [210, 230], [270, 230]], np.float32)
    sw = H.HQSwapper.__new__(H.HQSwapper)
    M128 = H.similarity_transform(kps, H._TEMPLATE_128)
    M512 = H.similarity_transform(kps, H.FFHQ_512)
    fake = cv2.warpAffine(f, M128, (128, 128))
    face, live, mask = sw._lift(f, fake, M128, M512, None)
    out = sw._paste(f, face, mask, M512, 1.0)
    m = cv2.warpAffine(mask, cv2.invertAffineTransform(M512), (480, 360)) > 200
    assert m.sum() > 500
    assert np.abs(out[m].astype(int) - f[m].astype(int)).mean() < 6   # only resampling blur + grain


# ------------------------------------------------------------------ colour + seams (step 2)
def test_pyramid_blend_limits_and_soft_seam():
    base = np.full((64, 64, 3), 50, np.float32)
    top = np.full((64, 64, 3), 200, np.float32)
    assert np.allclose(H.pyramid_blend(base, top, np.ones((64, 64), np.float32)), 200, atol=0.5)
    assert np.allclose(H.pyramid_blend(base, top, np.zeros((64, 64), np.float32)), 50, atol=0.5)
    hard = np.zeros((64, 64), np.float32); hard[:, 32:] = 1
    out = H.pyramid_blend(base, top, hard)[32, :, 0]
    assert np.abs(np.diff(out)).max() < 150 * 0.6        # the 150-level step is spread out, no hard edge


def test_colour_match_pulls_skin_tone_towards_live_face():
    sw = H.HQSwapper.__new__(H.HQSwapper)
    live = np.zeros((512, 512, 3), np.uint8); live[:] = (90, 120, 170)      # warm skin (BGR)
    face = np.zeros((512, 512, 3), np.uint8); face[:] = (150, 120, 110)     # blue-ish swap
    mask = np.zeros((512, 512), np.uint8); mask[150:400, 150:400] = 255
    out = sw._match_colour(face, live, mask)
    err_before = np.abs(face[200:350, 200:350].astype(int) - live[200:350, 200:350]).mean()
    err_after = np.abs(out[200:350, 200:350].astype(int) - live[200:350, 200:350]).mean()
    assert err_after < 0.3 * err_before


def test_forehead_fades_out_before_the_hairline():
    assert H.FOREHEAD_FADE[60, 256] == 0.0 and H.FOREHEAD_FADE[300, 256] == 1.0


# ------------------------------------------------------------------ mouth (step 3)
def _mouth_pts(open_px):
    """A synthetic MediaPipe-like point set with only the inner lips placed (mouth at 256,350)."""
    pts = np.zeros((468, 2), np.float32)
    n = len(H.INNER_LIPS)
    for k, idx in enumerate(H.INNER_LIPS):
        ang = 2 * np.pi * k / n
        pts[idx] = (256 - 50 * np.cos(ang), 350 + open_px * np.sin(ang))
    return pts


def test_mouth_mask_is_empty_when_closed_and_present_when_open():
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)                      # crop == frame
    assert H.mouth_mask_512(_mouth_pts(0.5), I).max() == 0
    open_m = H.mouth_mask_512(_mouth_pts(25), I)
    assert open_m[350, 256] > 0.95 and open_m[100, 100] == 0
    half = H.mouth_mask_512(_mouth_pts(2.5), I)                           # lips just parting: partial
    assert 0 < half[350, 256] < open_m[350, 256]


def test_open_mouth_shows_the_real_teeth():
    sw = H.HQSwapper.__new__(H.HQSwapper)
    f = cv2.resize(sample_frame(), (512, 512))
    pts = _mouth_pts(25)
    pts[H.FACE_OVAL] = [(256 + 200 * np.cos(a), 280 + 230 * np.sin(a))
                        for a in np.linspace(0, 2 * np.pi, len(H.FACE_OVAL), endpoint=False)]
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    M128 = np.array([[0.25, 0, 0], [0, 0.25, 0]], np.float32)            # 512 frame -> 128 crop
    fake = np.full((128, 128, 3), 30, np.uint8)                           # a very different "face"
    face, live, mask = sw._lift(f, fake, M128, I, pts)
    inner = face[343:357, 236:276].astype(int)
    assert np.abs(inner - f[343:357, 236:276].astype(int)).mean() < 3     # live mouth interior


# ------------------------------------------------------------------ stability (step 4)
def test_fused_keypoints_are_steady_but_follow_the_detector_offset():
    sw = H.HQSwapper.__new__(H.HQSwapper)
    mp = np.array([[200, 150], [280, 150], [240, 190], [210, 230], [270, 230]], np.float32)
    rng = np.random.default_rng(1)
    true_offset = np.array([0.0, 4.0], np.float32)                  # detector sits 4 px lower
    outs = [sw._fuse_keypoints(mp + true_offset + rng.normal(0, 2, mp.shape).astype(np.float32), mp)
            for _ in range(80)]
    last = np.array(outs[-20:])
    assert np.abs(last.mean(0) - (mp + true_offset)).max() < 1.0     # follows the detector's placement
    assert last.std(0).max() < 0.8                                   # but with far less than its 2 px jitter


def test_temporal_smoothing_reduces_flicker_but_not_motion():
    sw = H.HQSwapper.__new__(H.HQSwapper)
    rng = np.random.default_rng(2)
    base = np.full((64, 64, 3), 128, np.float32)
    outs = []
    for i in range(20):
        frame = np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)   # "boiling" texture
        outs.append(sw._temporal_smooth(frame).astype(np.float32))
    assert np.std(np.diff(np.array(outs[5:]), axis=0)) < 0.8 * 4 * np.sqrt(2)          # less frame-to-frame change
    moved = np.full((64, 64, 3), 220, np.uint8)                                          # big real change
    assert np.abs(sw._temporal_smooth(moved).astype(int) - 220).mean() < 3               # passes straight through


# ------------------------------------------------------------------ performance (step 5)
def test_small_crop_masks_scale_with_size():
    assert H.forehead_fade(256).shape == (256, 256) and H.forehead_fade(256)[150, 128] == 1.0
    assert H.default_face_mask_512(256).shape == (256, 256)
    I = np.array([[0.5, 0, 0], [0, 0.5, 0]], np.float32)                 # 512 frame -> 256 crop
    m = H.mouth_mask_512(_mouth_pts(25), I, 256)
    assert m.shape == (256, 256) and m[175, 128] > 0.9


def test_enhancer_is_throttled():
    sw = H.HQSwapper.__new__(H.HQSwapper)
    class Count:
        n = 0
        def submit(self, c): Count.n += 1
        def latest(self): return None
    face = np.zeros((512, 512, 3), np.uint8)
    for _ in range(10):
        sw._add_enhancer_detail(face, Count(), 1.0)                       # 10 quick frames
    assert Count.n == 1                                                    # only one enhancer job


# ------------------------------------------------------------------ models (Deep-Live-Cam port, step 2)
def test_fp16_swap_model_is_preferred(monkeypatch, tmp_path):
    fp16, fp32 = tmp_path / "inswapper_128_fp16.onnx", tmp_path / "inswapper_128.onnx"
    monkeypatch.setattr(H, "SWAP_CANDIDATES", [fp16, fp32])
    fp32.write_bytes(b"x")
    assert H.swap_model_path() == fp32                 # only fp32 present -> fp32
    fp16.write_bytes(b"x")
    assert H.swap_model_path() == fp16                 # both present -> fp16 (faster)


def test_enhancer_kinds_and_messages(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "MODELS", tmp_path)
    assert E.find_enhancer("gfpgan") is None
    assert "GFPGANv1.4.onnx" in E.missing_message("gfpgan")
    (tmp_path / "codeformer.onnx").write_bytes(b"x")
    assert E.find_enhancer("codeformer").name == "codeformer.onnx"
    assert E.find_enhancer("gfpgan") is None            # asking for GFPGAN never silently gives CodeFormer


def test_manager_loads_the_requested_enhancer_kind(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "MODELS", tmp_path)
    A._hq = _manager_with(None)
    A._hq.ensure_enhancer("gfpgan")
    assert A._hq.enh_state == "unavailable" and "GFPGAN" in A._hq.enh_reason
    A._hq.ensure_enhancer("not-a-model")                # unknown -> default (gfpgan), no crash
    assert A._hq.enh_kind == "gfpgan"


def test_swap_model_uses_coreml_mlprogram_when_available():
    assert H.coreml_mlprogram(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    (name, opts), cpu = H.coreml_mlprogram(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert name == "CoreMLExecutionProvider" and opts["ModelFormat"] == "MLProgram" and cpu == "CPUExecutionProvider"


# ------------------------------------------------------------------ async swap (Deep-Live-Cam port, step 3)
import threading
from simulator.workers import LatestOnlyWorker


def test_worker_works_on_newest_job_and_drops_stale_results():
    gate = threading.Event()
    seen = []
    def slow(job):
        gate.wait(2)
        seen.append(job)
        return job * 10
    w = LatestOnlyWorker(slow)
    w.submit(1); time.sleep(0.05)          # job 1 starts running
    w.submit(2); w.submit(3)               # 2 is replaced by 3 before it ever starts
    gate.set()
    assert w.latest(wait=2) is not None
    deadline = time.time() + 2
    while (w.latest() or (0, 0))[1] != 30 and time.time() < deadline:
        time.sleep(0.01)
    assert w.latest()[1] == 30 and 2 not in seen
    w.close()


def test_worker_reset_discards_a_job_already_running():
    gate = threading.Event()
    w = LatestOnlyWorker(lambda j: (gate.wait(2), j)[1])
    w.submit("old visitor"); time.sleep(0.05)
    w.reset()                              # e.g. "Next visitor" pressed while the model runs
    gate.set(); time.sleep(0.1)
    assert w.latest() is None              # the old visitor's face never comes back
    w.close()


def test_worker_wait_returns_first_result_or_times_out():
    w = LatestOnlyWorker(lambda j: j + 1)
    assert w.latest(wait=0.05) is None     # nothing submitted: gives up after the timeout
    w.submit(1)
    assert w.latest(wait=1.0)[1] == 2
    w.close()


def _bare_swapper():
    """An HQSwapper without models: just enough to test the per-frame bookkeeping."""
    sw = H.HQSwapper.__new__(H.HQSwapper)
    sw._latent = np.ones((1, 512), np.float32)
    sw._net = LatestOnlyWorker(lambda j: j)
    sw._lost_at = None
    sw._last_eyes = None
    sw._prev_face = None
    return sw


def test_new_target_detection():
    sw = _bare_swapper()
    kps = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], np.float32)
    assert not sw._is_new_target(kps)                  # first frame: nothing to compare with
    assert not sw._is_new_target(kps + 10)             # normal head movement
    assert sw._is_new_target(kps + 200)                # jumped 5 eye-distances: someone else
    far = kps.copy(); far[1, 0] = 220                  # eye distance 40 -> 120 px
    sw._last_eyes = None; sw._is_new_target(kps)
    assert sw._is_new_target(far)


def test_face_loss_keeps_result_briefly_then_forgets(monkeypatch):
    sw = _bare_swapper()
    sw._keypoints = lambda frame, mp=None: None        # face not found
    sw._net.submit(np.zeros(3)); assert sw._net.latest(wait=1) is not None
    clock = [100.0]
    monkeypatch.setattr(H.time, "monotonic", lambda: clock[0])
    f = sample_frame()
    assert sw.render(f)[0] is f                        # lost: frame passes through untouched
    clock[0] += 0.3
    sw.render(f)
    assert sw._net.latest() is not None                # within 0.5 s: still remembered
    clock[0] += 0.3
    sw.render(f)
    assert sw._net.latest() is None                    # gone > 0.5 s: dropped
    sw._net.close()


# ------------------------------------------------------------------ masks (Deep-Live-Cam port, step 4)
def test_soft_ellipse_has_no_hard_corners():
    m = H.soft_ellipse_128()
    assert m.shape == (128, 128) and m[64, 64] == 255
    assert m[0, 0] == 0 and m[0, 127] == 0 and m[127, 0] == 0 and m[127, 127] == 0
    assert H.soft_ellipse_128() is m                       # made once, then cached


# ------------------------------------------------------------------ head turns (step 1: diagnosis tools)
from simulator.headpose import estimate_pose, project_face, visible_face_mask
from simulator.debug_view import draw_debug


def test_pose_round_trip_on_the_average_face():
    for yaw, pitch, roll in ((0, 0, 0), (40, -15, 10), (-65, 20, -20)):
        est = estimate_pose(project_face(yaw, pitch, roll), (480, 640))
        assert np.allclose(est.as_tuple(), (yaw, pitch, roll), atol=0.5)


def test_turned_face_hides_the_far_side():
    front = (visible_face_mask(yaw=0) > 0).sum()
    turned = (visible_face_mask(yaw=60) > 0).sum()
    assert turned < 0.8 * front


def test_debug_overlay_draws_without_changing_the_input():
    f = sample_frame(); before = f.copy()
    out = draw_debug(f, tutte_mesh(), {"pose": estimate_pose(project_face(20), (480, 640))})
    assert np.array_equal(f, before) and not np.array_equal(out, f)


def test_debug_view_is_off_unless_asked():
    A._hq = _manager_with(None)
    c, h = _client_with_reference()
    plain = c.post("/api/frame?mode=swap&backend=hq", data=_jpg(), headers=h).data
    dbg = c.post("/api/frame?mode=swap&backend=hq&debug=1", data=_jpg(), headers=h).data
    assert plain != dbg


# ------------------------------------------------------------------ head turns (step 2: alignment)
def _corners(M, size=128):
    """Where the crop's corners land in the frame (what a viewer would see jump)."""
    return cv2.transform(np.float32([[0, 0], [size, 0], [size, size], [0, size]])[None],
                         cv2.invertAffineTransform(M))[0]


def test_transform_filter_removes_jitter_but_follows_motion():
    f = H.TransformFilter()
    rng = np.random.default_rng(1)
    kps0 = H.mediapipe_keypoints(project_face(0))
    raw, smooth = [], []
    for i in range(300):                                      # head still, landmarks jitter 1.5 px
        M = H.similarity_transform(kps0 + rng.normal(0, 1.5, kps0.shape).astype(np.float32), H._TEMPLATE_128)
        raw.append(_corners(M)); smooth.append(_corners(f(M, i / 25, 128)))
    assert np.std(smooth[50:], 0).mean() < 0.5 * np.std(raw[50:], 0).mean()
    f.reset()
    for i in range(50):                                       # head moves steadily, 100 px/s
        kps = kps0 + np.float32([4 * i, 0])
        out = f(H.similarity_transform(kps, H._TEMPLATE_128), i / 25, 128)
    assert np.abs(_corners(out) - _corners(H.similarity_transform(kps, H._TEMPLATE_128))).mean() < 2.5


def test_transform_filter_keeps_a_still_transform():
    f = H.TransformFilter()
    M = H.similarity_transform(H.mediapipe_keypoints(project_face(10, 5, 20)), H._TEMPLATE_128)
    for i in range(5):
        out = f(M, i / 25, 128)
    assert np.allclose(out, M, atol=1e-3)


def test_catch_up_moves_old_face_to_new_landmarks():
    sw = H.HQSwapper.__new__(H.HQSwapper); sw._warp = None
    img = np.zeros((128, 128, 3), np.uint8); cv2.circle(img, (64, 70), 6, (255, 255, 255), -1)
    from simulator.meshwarp import WARP_POINTS
    p0 = project_face(0); M0 = H.similarity_transform(H.mediapipe_keypoints(p0), H._TEMPLATE_128)
    then = cv2.transform(p0[WARP_POINTS][None], M0)[0]
    assert sw._catch_up(img, then, then) is img                 # nothing moved: untouched
    moved = sw._catch_up(img, then, then + np.float32([5, 0]))   # everything 5 px right
    xs = np.where(moved[..., 0] > 128)[1]
    assert 66 < xs.mean() < 72                                   # the dot followed (64 -> ~69)


def test_offset_is_learned_only_when_facing_the_camera():
    sw = H.HQSwapper.__new__(H.HQSwapper)
    sw.analysis = type("D", (), {"det_model": type("M", (), {"detect": staticmethod(
        lambda f, max_num=1: (np.ones((1, 5)), (H.mediapipe_keypoints(project_face(40)) + 3)[None]))})()})()
    sw._kp_calls = 0
    sw.debug = {"pose": estimate_pose(project_face(40), (480, 640))}       # turned 40 degrees
    sw._keypoints(sample_frame(), project_face(40))
    assert getattr(sw, "_kps_offset", None) is None
    sw.debug = {"pose": estimate_pose(project_face(5), (480, 640))}        # facing the camera
    sw._kp_calls = 0
    sw._keypoints(sample_frame(), project_face(5))
    assert sw._kps_offset is not None


# ------------------------------------------------------------------ head turns (step 3: mask)
def _frame_mask(pts, fn=None, mask_pts=None):
    import tools.headturn_report as R
    return R._mask_in_frame(pts, mask_fn=fn, mask_pts=mask_pts)[0]


def test_new_mask_leaks_less_than_the_old_hull_when_far_side_landmarks_are_off():
    import tools.headturn_report as R
    for yaw in (30, 60):
        pts = project_face(yaw); vis = visible_face_mask(yaw=yaw) > 0
        bad = R.far_side_error(pts)
        leak = lambda a: a[~vis].sum() / a.sum()
        assert leak(_frame_mask(pts, H.face_mask, bad)) < leak(_frame_mask(pts, R.legacy_hull_mask, bad))


def test_far_side_trim_moves_only_the_far_edge():
    pts = project_face(50)
    kps = H.mediapipe_keypoints(pts); Mc = H.similarity_transform(kps, H.FFHQ_512 * 0.5)
    full = np.full((256, 256), 255, np.uint8)
    pose = estimate_pose(pts, (480, 640))
    frontal_like = H.face_mask(pts, Mc, full, 256, None) > 128   # no pose: no trim, smaller erosion
    turned = H.face_mask(pts, Mc, full, 256, pose) > 128
    cols = lambda m: np.where(m.any(0))[0]
    assert cols(turned).min() > cols(frontal_like).min() + 3      # far (left) edge pulled in
    assert abs(int(cols(turned).max()) - int(cols(frontal_like).max())) <= 4   # near edge ~unchanged


def test_hidden_triangles_are_left_out_of_the_mask():
    pts = project_face(75)
    kps = H.mediapipe_keypoints(pts); Mc = H.similarity_transform(kps, H.FFHQ_512 * 0.5)
    m = H.face_mask(pts, Mc, np.full((256, 256), 255, np.uint8), 256, estimate_pose(pts, (480, 640)))
    vis = cv2.warpAffine(visible_face_mask(yaw=75), Mc, (256, 256))
    assert (m > 200).sum() < 1.05 * (vis > 0).sum()               # no bigger than the visible face


# ------------------------------------------------------------------ head turns (step 4: fallback)
def _stubbed_swapper():
    """HQSwapper with the networks and image work stubbed out: tests the per-frame decisions."""
    sw = _bare_swapper()
    sw._M128_filter, sw._Mc_filter = H.TransformFilter(), H.TransformFilter()
    sw._warp = None
    sw.submitted = 0
    real_submit = sw._net.submit
    def submit(job):
        sw.submitted += 1
        real_submit(job)
    sw._net.submit = submit
    sw._net = type("N", (), {"submit": staticmethod(submit), "latest": sw._net.latest,
                             "reset": sw._net.reset, "ms": 0.0})()
    sw._run_net = lambda job: (np.zeros((128, 128, 3), np.uint8), job[1])
    sw._lift = lambda frame, fake, M128, Mc, pts, size: (np.zeros((size, size, 3), np.uint8),) * 2 + (np.zeros((size, size), np.uint8),)
    sw._temporal_smooth = lambda face: face
    sw.opacity = []
    def paste(frame, face, mask, Mc, strength):
        sw.opacity.append(round(strength, 2))
        return frame
    sw._paste = paste
    sw._keypoints = lambda frame, pts=None: None if pts is None else H.mediapipe_keypoints(pts)
    return sw


def test_swap_fades_in_out_at_extreme_yaw_and_back():
    sw = _stubbed_swapper()
    f = cv2.resize(sample_frame(), (640, 480))          # same size the test faces are drawn for
    for _ in range(6):
        sw.render(f, project_face(0))
    assert sw.opacity[:5] == [0.2, 0.4, 0.6, 0.8, 1.0]          # fades in, no pop
    for yaw in (10, 20, 30, 40, 50):                               # a real head turns gradually
        sw.render(f, project_face(yaw))
    n_before = sw.submitted
    sw.opacity.clear()
    for _ in range(6):
        sw.render(f, project_face(60))                             # turned too far
    assert sw.opacity == [0.8, 0.6, 0.4, 0.2]                      # fades out over frames
    assert sw.submitted == n_before                                # no broken faces made meanwhile
    sw.opacity.clear()
    sw.render(f, project_face(52))                                 # inside the limit, but not by 5 deg
    assert sw.opacity == []
    for _ in range(3):
        sw.render(f, project_face(30))
    assert sw.opacity == [0.2, 0.4, 0.6]                           # back: fades in again


def test_short_tracking_drop_holds_last_position_then_lets_go():
    sw = _stubbed_swapper()
    f = cv2.resize(sample_frame(), (640, 480))          # same size the test faces are drawn for
    for _ in range(6):
        sw.render(f, project_face(10))
    sw.opacity.clear()
    outs = [sw.render(f, None) for _ in range(5)]                  # tracking lost
    assert sw.opacity == [0.8, 0.6, 0.4]                           # 3 held frames, fading
    assert outs[-1][0] is f and not outs[-1][1]                    # then: the real frame


# ------------------------------------------------------------------ step 5: colour variants
def test_hist_match_moves_face_colours_to_the_live_face():
    rng = np.random.default_rng(0)
    face = np.clip(rng.normal(90, 20, (64, 64, 3)), 0, 255).astype(np.uint8)
    live = np.clip(rng.normal(160, 30, (64, 64, 3)), 0, 255).astype(np.uint8)
    core = np.ones((64, 64), bool)
    out = H.apply_lut_lab(face, H.hist_match_lab(face, live, core, 64))
    lab = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    assert np.abs(lab(out).mean(0) - lab(live).mean(0)).max() < 4


# ------------------------------------------------------------------ step 6: performance rule
def test_enhancer_detail_on_alternate_frames_only_when_slow():
    sw = _stubbed_swapper()
    calls = []
    sw._add_enhancer_detail = lambda face, enh, blend: calls.append(1) or face
    f = cv2.resize(sample_frame(), (640, 480))
    for _ in range(6):
        sw.render(f, project_face(0), enhancer=object())
    assert len(calls) == 6                                       # fast: every frame
    calls.clear(); sw.frame_ms = 150.0                           # pretend we run at ~7 fps
    for _ in range(6):
        sw.render(f, project_face(0), enhancer=object())
        sw.frame_ms = 150.0
    assert len(calls) == 3                                       # slow: every 2nd frame
