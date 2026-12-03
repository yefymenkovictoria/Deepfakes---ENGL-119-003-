# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the four safeguards, the attack panel, the summary grid and the quiz.

Author: Victoria Yefymenko -- ENGL 119 Section 003
Run:  python -m pytest -q tests

Every number checked here is about THIS demo only (demo-measured), never a claim about
real-world accuracy. No webcam or model is needed: frames are synthetic.
"""
import cv2
import numpy as np

import simulator.app as A
from simulator import attacks
from simulator.lab import Lab, QUIZ_EVERY
from simulator.safeguards import PUBLISHED, DemoDetector, PerceptualHash, Watermark, dhash, phash
from tests.synthetic import sample_frame, tutte_mesh
from tests.test_app import CONSENT, Stub, _jpg

BOX = (240, 130, 400, 350)


def _frame():
    return cv2.resize(sample_frame(), (640, 480))


# ------------------------------------------------------------------ published figures
def test_published_figures_are_cited_labels():
    for key, author in [("detection", "Carlini & Farid (2020)"), ("watermark", "Saberi et al. (2024)"),
                        ("hash", "Jain et al. (2022)"), ("literacy", "Kobis et al. (2021)")]:
        assert author in PUBLISHED[key]
    assert "Huang & Hu (2025)" in PUBLISHED["literacy"]


# ------------------------------------------------------------------ b. watermark
def test_watermark_round_trip_is_invisible_and_exact():
    img = _frame()
    wm = Watermark()
    marked = wm.embed(img)
    assert np.abs(marked.astype(int) - img).mean() < 2          # invisible: under 2 levels on average
    r = wm.inspect(img, marked)
    assert r["works"] and r["score"] == 1.0
    assert not wm.inspect(img, img)["works"]                     # an unmarked frame has no mark


def test_watermark_survives_jpeg_but_not_crop():
    img = Watermark().embed(_frame())
    j, _ = attacks.jpeg(img, BOX, 40)
    assert Watermark().inspect(None, j, expected_shape=img.shape)["works"]
    c, _ = attacks.crop(img, BOX, 0.06)
    assert not Watermark().inspect(None, c, expected_shape=img.shape)["works"]


# ------------------------------------------------------------------ c. perceptual hash
def test_hashes_are_64_bit_and_stable_under_mild_edits():
    img = _frame()
    for h in (phash, dhash):
        a, b = h(img), h(attacks.jpeg(img, BOX, 60)[0])
        assert a.shape == (64,) and set(np.unique(a)) <= {0, 1}
        assert int(np.sum(a != b)) <= 6


def test_hash_blocklist_and_threshold():
    img = _frame()
    ph = PerceptualHash()
    ph.add(img)
    assert ph.inspect(None, img, threshold=10)["works"]          # exact re-upload is caught
    assert ph.inspect(None, img, threshold=10)["score"] == 0
    cropped = attacks.crop(img, BOX, 0.12)[0]
    far = ph.inspect(None, cropped, threshold=10)
    assert not far["works"]                                      # a crop gets past the blocklist
    assert ph.inspect(None, cropped, threshold=32)["works"]      # ... unless the threshold is loose
    ph.clear()
    assert not ph.inspect(None, img, threshold=10)["works"]


# ------------------------------------------------------------------ a. demo detector
def test_detector_flags_a_smoothed_face_after_calibration():
    rng = np.random.default_rng(1)
    det = DemoDetector()
    real = _frame()
    for _ in range(12):                                          # calibrate on "real" frames
        noisy = np.clip(real + rng.normal(0, 2, real.shape), 0, 255).astype(np.uint8)
        det.calibrate(noisy, BOX, None)
    fake = real.copy()
    x0, y0, x1, y1 = BOX
    fake[y0:y1, x0:x1] = cv2.GaussianBlur(fake[y0:y1, x0:x1], (0, 0), 3)   # too-smooth face
    r = det.inspect(real, fake, box=BOX, prev=None)
    assert 0.0 <= r["score"] <= 1.0 and r["works"]
    assert "likely synthetic" in r["detail"]


# ------------------------------------------------------------------ attacks
def test_every_attack_keeps_a_valid_image_and_box():
    img = _frame()
    for name in attacks.ORDER:
        out, box = attacks.apply(img, BOX, {name: attacks.DEFAULTS[name]})
        assert out.dtype == np.uint8 and out.ndim == 3
        assert box[2] > box[0] and box[3] > box[1]
    assert attacks.describe({}) == "no attack"
    assert attacks.describe({"jpeg": 40, "lsb": 1}) == "lowest-bit edit, JPEG compression"


def test_lsb_edit_changes_pixels_by_at_most_one_level():
    img = _frame()
    out, _ = attacks.lsb(img, BOX, 1)
    d = np.abs(out.astype(int) - img)
    assert d.max() == 1 and d.sum() > 0


def test_attacks_clamp_silly_strengths():
    img = _frame()
    for name, v in [("jpeg", -5), ("resize", 99), ("reencode", 1e6), ("blur", 0)]:
        out, _ = attacks.apply(img, BOX, {name: v})
        assert out.shape == img.shape


# ------------------------------------------------------------------ the lab (panel, grid, quiz)
def _fill(lab, n=QUIZ_EVERY * 5):
    pts = tutte_mesh((320, 240), (80, 100))
    for _ in range(n):
        orig = _frame()
        fake = orig.copy()
        fake[150:330, 250:390] = cv2.GaussianBlur(fake[150:330, 250:390], (0, 0), 2.5)
        sent = cv2.imencode(".jpg", lab.mark(fake), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        lab.on_frame(orig, sent, pts, True)


def test_lab_attack_grid_and_reset():
    lab = Lab()
    assert "error" in lab.attack({"jpeg": 40})                   # nothing yet
    _fill(lab)
    live = lab.live_status()
    assert live["ready"] and live["results"]["watermark"]["works"] and live["results"]["hash"]["works"]
    r = lab.attack({"crop": 0.1, "jpeg": 40})
    assert r["image"].startswith("data:image/jpeg;base64,") and len(r["lines"]) >= 3
    assert not r["attacked"]["watermark"]["works"]               # crop breaks the watermark
    g = lab.grid()
    assert g["columns"][0] == "none" and len(g["columns"]) == len(attacks.ORDER) + 1
    assert all(len(v) == len(g["columns"]) for v in g["rows"].values())
    assert g["takeaway"].startswith("Demo-measured")
    lab.reset()
    assert lab.last is None and not lab.live and not lab.quiz_bank["real"]


def test_quiz_scores_accuracy_confidence_and_gap():
    lab = Lab()
    _fill(lab, QUIZ_EVERY * 8)
    q = lab.new_quiz()
    assert len(q["items"]) >= 3
    truth = dict(lab.quiz)
    answers = {k: {"guess": "real", "confidence": 100} for k in truth}   # always "real", fully sure
    s = lab.score_quiz(answers)
    assert s["confidence"] == 100 and s["gap"] == 100 - s["accuracy"] > 0
    assert "error" in lab.score_quiz(answers)                    # a quiz can be scored only once


def test_live_check_skips_instead_of_waiting_when_the_lab_is_busy():
    import threading, time
    lab = Lab()
    _fill(lab, 10)
    before = dict(lab.live)
    got = threading.Event()

    def busy():                                                  # another thread holds the lock
        with lab._lock:
            got.set()
            time.sleep(0.3)
    t = threading.Thread(target=busy); t.start(); got.wait()
    start = time.perf_counter()
    _fill(lab, 5)                                                # includes a check frame
    assert time.perf_counter() - start < 0.2                     # did not wait for the lock
    t.join()
    assert lab.live.keys() == before.keys()


# ------------------------------------------------------------------ server endpoints
def test_lab_endpoints_need_consent_and_session_end_resets():
    A._tracker = Stub()
    A._engine.set_reference(None)
    c = A.app.test_client()
    for method, url in [("get", "/api/lab/live"), ("post", "/api/lab/attack"), ("post", "/api/lab/grid"),
                        ("get", "/api/lab/quiz"), ("post", "/api/lab/quiz")]:
        assert getattr(c, method)(url).status_code == 403
    h = {"X-Consent-Token": c.post("/api/consent", json=CONSENT).get_json()["token"]}
    c.post("/api/reference", data=_jpg(), headers=h)
    for _ in range(10):
        assert c.post("/api/frame?mode=swap&backend=fast", data=_jpg(), headers=h).status_code == 200
    assert c.get("/api/lab/live", headers=h).get_json()["ready"]
    r = c.post("/api/lab/attack", json={"settings": {"jpeg": "40", "evil": 1, "blur": "nan"}, "threshold": 99},
               headers=h)
    assert r.status_code == 200 and r.get_json()["attack"] == "JPEG compression"
    assert c.post("/api/lab/grid", json={"threshold": 10}, headers=h).status_code == 200
    c.post("/api/session/end", headers=h)
    assert A._lab.last is None and not A._lab.live


# ------------------------------------------------------------------ Stage 2: the interactive lab
from simulator.safeguards import psnr                                    # noqa: E402


def test_budget_zero_is_no_attack_and_strength_grows_with_budget():
    assert attacks.budget_settings(0, attacks.ORDER) == {}
    lo, hi = attacks.budget_settings(0.2, ["jpeg", "crop"]), attacks.budget_settings(0.9, ["jpeg", "crop"])
    assert set(lo) == {"jpeg", "crop"}
    assert hi["jpeg"] < lo["jpeg"] and hi["crop"] > lo["crop"]          # lower quality, bigger crop
    assert attacks.budget_settings(5, ["evil"]) == {}                   # unknown names ignored, budget clamped


def test_watermark_strength_trades_quality_for_robustness():
    img = _frame()
    weak, strong = Watermark(8), Watermark(60)
    mw, ms = weak.embed(img), strong.embed(img)
    assert psnr(img, mw) > psnr(img, ms) > 40                           # stronger = more change, still invisible
    assert strong.read(attacks.jpeg(ms, BOX, 40)[0])[1] >= 0.9           # strong survives JPEG 40 ...
    assert weak.read(attacks.jpeg(mw, BOX, 40)[0])[1] < 0.9              # ... weak does not
    assert psnr(img, img) == 99.0


def test_lab_config_is_clamped_and_applied():
    lab = Lab()
    c = lab.set_config({"det_threshold": 7, "hash_threshold": -3, "wm_step": "abc", "evil": 1})
    assert c == {"det_threshold": 0.95, "hash_threshold": 0, "wm_step": 28.0}
    assert lab.detector.threshold == 0.95
    lab.set_config({"wm_step": 45})
    assert lab.watermark.step == 45.0
    lab.reset()
    assert lab.config["wm_step"] == Watermark.STEP                       # a new visitor starts from defaults


def test_pools_and_curve_from_live_frames():
    lab = Lab()
    _fill(lab)
    st = lab.live_status()
    for k in ("det_real", "det_fake", "hash_real", "hash_innocent", "hash_edited"):
        assert len(st["pools"][k]) > 0
    assert st["psnr"] and st["psnr"] > 40
    c = lab.curve(["crop", "jpeg"])
    assert [r["budget"] for r in c["rows"]] == [round(0.1 * i, 1) for i in range(11)]
    first, last = c["rows"][0], c["rows"][-1]
    assert min(first["wm"]) >= 0.9 and max(first["hash"]) == 0          # budget 0 = the clean fake: caught
    assert max(last["wm"]) < 0.9 and min(last["hash"]) > 10             # strongest crop + JPEG: lost
    assert "error" in Lab().curve(["jpeg"])                              # no frames yet


def test_quality_change_clears_old_scores():
    lab = Lab()
    _fill(lab)
    assert lab.quality == "high" and lab.pairs
    pts = tutte_mesh((320, 240), (80, 100))
    orig = _frame()
    for _ in range(5):
        lab.on_frame(orig, cv2.imencode(".jpg", lab.mark(orig))[1].tobytes(), pts, True, "crude")
    assert lab.quality == "crude" and len(lab.pairs) == 1


def test_lab_config_curve_and_budget_endpoints():
    A._tracker = Stub()
    A._engine.set_reference(None)
    c = A.app.test_client()
    assert c.post("/api/lab/config", json={}).status_code == 403
    assert c.post("/api/lab/curve", json={}).status_code == 403
    h = {"X-Consent-Token": c.post("/api/consent", json=CONSENT).get_json()["token"]}
    assert c.post("/api/lab/curve", json={"enabled": ["jpeg"]}, headers=h).status_code == 409   # no frames yet
    c.post("/api/reference", data=_jpg(), headers=h)
    for _ in range(10):
        c.post("/api/frame?mode=swap&backend=fast&quality=crude", data=_jpg(), headers=h)
    r = c.post("/api/lab/config", json={"hash_threshold": 99}, headers=h).get_json()
    assert r["hash_threshold"] == 32
    cv = c.post("/api/lab/curve", json={"enabled": ["jpeg", "evil"]}, headers=h).get_json()
    assert cv["quality"] == "crude" and cv["enabled"] == ["jpeg"] and len(cv["rows"]) == 11
    at = c.post("/api/lab/attack", json={"budget": 0.5, "enabled": ["crop"]}, headers=h).get_json()
    assert at["attack"] == "small crop"
    at0 = c.post("/api/lab/attack", json={"budget": "nan", "enabled": ["crop"]}, headers=h).get_json()
    assert at0["attack"] == "no attack"
    c.post("/api/session/end", headers=h)
    assert A._lab.config["hash_threshold"] == 10
