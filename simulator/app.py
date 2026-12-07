# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Flask server for the Live Deepfake Simulator.

Author: Victoria Yefymenko -- ENGL 119 Section 003

The browser sends each webcam frame here; this file runs face tracking + the deepfake
engine and sends the synthetic frame back. Everything runs locally. Frames arrive from the browser as JPEG, are processed in
memory, and are returned; nothing is written to disk. A consent step is enforced
on the server, not just in the page, and every output frame carries a visible
"SYNTHETIC" badge so an exported screenshot cannot be passed off as real.
"""
from __future__ import annotations

import secrets
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, send_file, Response

from .engine import DeepfakeEngine, Params, Reference, edit_landmarks
from .hq_swap import HQManager
from .debug_view import draw_debug
from .lab import Lab
from .safeguards import PUBLISHED
from .headpose import estimate_pose
from .landmarks import FaceTracker, ModelMissing, MODEL_PATH, ensure_model

STATIC = Path(__file__).resolve().parent / "static"
PHOTO_BANK = Path(__file__).resolve().parent / "photo_bank"
MAX_W = 480                      # processing width: keeps the live loop responsive on a CPU
MAX_UPLOAD = 8 * 1024 * 1024
REFERENCE_WATERMARK_OPACITY = 0.28

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD

_lock = threading.Lock()
_engine = DeepfakeEngine()
_tracker: FaceTracker | None = None
_tracker_error: str | None = None
_consent_tokens: set[str] = set()
_hq = HQManager()                # optional neural swap; loads only when someone picks "HQ"
_t0 = time.monotonic()
_lab = None                      # safeguards lab (memory only), created below once _badge exists


def tracker() -> FaceTracker | None:
    global _tracker, _tracker_error
    if _tracker is None and _tracker_error is None:
        try:
            _tracker = FaceTracker()
        except ModelMissing as e:
            _tracker_error = str(e)
        except Exception as e:  # mediapipe import/runtime problems
            _tracker_error = f"Could not start face tracker: {e}"
    return _tracker


def _decode(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _badge(img):
    """Burn a disclosure badge into every output frame (cannot be disabled from the UI)."""
    h, w = img.shape[:2]
    text = "SYNTHETIC - ENGL 119 DEMO"
    scale = max(0.5, w / 900)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (8, h - th - 20), (tw + 24, h - 8), (20, 20, 20), -1)
    cv2.putText(img, text, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    # It is drawn on the pixels on the server, after all processing, so the page has
    # no setting that can turn it off, and a screenshot of the output always includes it.
    return img


def _mark_reference_before_swap(img, pts):
    """Add a subtle visible watermark to the in-memory source before face swapping.

    The photo-bank original is never changed. The source pixels used by the Fast swap
    carry this mark into the synthetic face; the optional neural backend may weaken it.
    """
    h, w = img.shape[:2]
    x0, y0 = np.min(pts, axis=0).astype(int)
    x1, y1 = np.max(pts, axis=0).astype(int)
    face_w = max(1, x1 - x0)
    cx, cy = (x0 + x1) // 2, int(y0 + (y1 - y0) * 0.56)
    text = "ENGL 119 / SYNTHETIC"
    scale = max(0.45, face_w / 520.0)
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if tw > face_w * 0.94:
        scale *= (face_w * 0.94) / tw
        thickness = max(1, int(round(scale * 2)))
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    origin = (max(0, min(w - tw - 1, cx - tw // 2)), max(th + baseline, min(h - 1, cy)))

    shadow = np.zeros((h, w), np.uint8)
    ink = np.zeros((h, w), np.uint8)
    cv2.putText(shadow, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, 255,
                thickness + 2, cv2.LINE_AA)
    cv2.putText(ink, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, 255,
                thickness, cv2.LINE_AA)
    center = (float(cx), float(cy))
    rotate = cv2.getRotationMatrix2D(center, -12, 1.0)
    shadow = cv2.warpAffine(shadow, rotate, (w, h), flags=cv2.INTER_LINEAR)
    ink = cv2.warpAffine(ink, rotate, (w, h), flags=cv2.INTER_LINEAR)

    out = img.astype(np.float32)
    a_shadow = (shadow.astype(np.float32) / 255.0 * (REFERENCE_WATERMARK_OPACITY * 0.55))[..., None]
    out *= 1.0 - a_shadow
    a_ink = (ink.astype(np.float32) / 255.0 * REFERENCE_WATERMARK_OPACITY)[..., None]
    out = out * (1.0 - a_ink) + 255.0 * a_ink
    return np.clip(out, 0, 255).astype(np.uint8)


_lab = Lab(badge=lambda img: _badge(img))


def _num(args, key, default, lo, hi):
    """Read one slider value from the URL and clamp it to its legal range.

    Bad or out-of-range input (typos, 'nan', 1e9) must not crash the server or
    fold the face mesh inside out.
    """
    try:
        v = float(args.get(key, default))
    except (TypeError, ValueError):
        return default
    if v != v:                       # NaN is the only value not equal to itself
        return default
    return min(max(v, lo), hi)


def _params(args) -> Params:
    mode = args.get("mode", "forge")
    return Params(
        mode=mode if mode in ("forge", "swap") else "forge",
        smile=_num(args, "smile", 0.0, -1, 1), brow=_num(args, "brow", 0.0, -1, 1),
        eyes=_num(args, "eyes", 0.0, -1, 1), jaw=_num(args, "jaw", 0.0, -1, 1),
        nose=_num(args, "nose", 0.0, -1, 1), lips=_num(args, "lips", 0.0, -1, 1),
        smooth=_num(args, "smooth", 0.35, 0, 1), swap_strength=_num(args, "strength", 1.0, 0, 1))


def _header_text(msg) -> str:
    """HTTP headers must be plain ASCII; strip anything else from status messages."""
    return str(msg or "").encode("ascii", "replace").decode("ascii")[:300]


def _consented() -> bool:
    return request.headers.get("X-Consent-Token", "") in _consent_tokens


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/status")
def status():
    ok = tracker() is not None
    return jsonify(ready=ok, error=_tracker_error, model=str(MODEL_PATH.name),
                   has_reference=_engine.reference is not None, hq=_hq.status())


@app.post("/api/consent")
def consent():
    """Issue a session token ONLY if the page sends an explicit 18+ and consent answer.

    WHY on the server too: a gate that exists only in the web page can be skipped by
    anyone who calls the API directly. Every frame/photo request must carry the token.
    """
    body = request.get_json(silent=True) or {}
    if body.get("adult") is not True or body.get("consent") is not True:
        return jsonify(error="consent required: confirm you are 18+ and agree"), 400
    token = secrets.token_urlsafe(16)
    _consent_tokens.add(token)
    return jsonify(token=token)


@app.post("/api/session/end")
def end_session():
    """'Next visitor' button: forget the reference photo and revoke the consent token.

    Nothing was ever written to disk, so dropping the references in memory is all it
    takes for the previous visitor's face to be gone.
    """
    _consent_tokens.discard(request.headers.get("X-Consent-Token", ""))
    with _lock:
        _engine.set_reference(None)
        _hq.forget()                 # the HQ identity fingerprint goes too
        _lab.reset()                 # safeguard data, quiz frames and hashes go too
    return jsonify(ok=True)


@app.post("/api/reference")
def reference():
    if not _consented():
        return jsonify(error="consent required"), 403
    t = tracker()
    if t is None:
        return jsonify(error=_tracker_error), 503
    img = _decode(request.get_data())
    if img is None:
        return jsonify(error="could not read image"), 400
    h, w = img.shape[:2]
    if max(h, w) > 1280:                       # big photos only slow us down
        s = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    with _lock:
        pts = t.detect_still(img)
        if pts is None:
            return jsonify(error="no face found in that photo"), 422
        img = _mark_reference_before_swap(img, pts)
        _engine.set_reference(Reference(img, pts))
    return jsonify(ok=True, source_watermark={"placement": "before_swap", "opacity": REFERENCE_WATERMARK_OPACITY})


@app.get("/api/photo-bank")
def photo_bank_list():
    if not _consented():
        return jsonify(error="consent required"), 403
    PHOTO_BANK.mkdir(parents=True, exist_ok=True)
    photos = [{"id": p.stem, "name": f"Reference photo {i + 1}"}
              for i, p in enumerate(sorted(PHOTO_BANK.glob("*.jpg")))]
    return jsonify(photos=photos)


@app.get("/api/photo-bank/<photo_id>")
def photo_bank_image(photo_id):
    if not _consented():
        return jsonify(error="consent required"), 403
    if not (len(photo_id) == 32 and all(c in "0123456789abcdef" for c in photo_id)):
        return jsonify(error="invalid photo id"), 404
    path = PHOTO_BANK / f"{photo_id}.jpg"
    if not path.is_file():
        return jsonify(error="photo not found"), 404
    return send_file(path, mimetype="image/jpeg", max_age=0)


@app.post("/api/photo-bank")
def photo_bank_add():
    if not _consented():
        return jsonify(error="consent required"), 403
    img = _decode(request.get_data())
    if img is None:
        return jsonify(error="could not read image"), 400
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    PHOTO_BANK.mkdir(parents=True, exist_ok=True)
    photo_id = uuid.uuid4().hex
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return jsonify(error="could not prepare image"), 400
    (PHOTO_BANK / f"{photo_id}.jpg").write_bytes(encoded.tobytes())
    return jsonify(ok=True, photo={"id": photo_id})


@app.delete("/api/photo-bank/<photo_id>")
def photo_bank_delete(photo_id):
    if not _consented():
        return jsonify(error="consent required"), 403
    if not (len(photo_id) == 32 and all(c in "0123456789abcdef" for c in photo_id)):
        return jsonify(error="invalid photo id"), 404
    path = PHOTO_BANK / f"{photo_id}.jpg"
    if not path.is_file():
        return jsonify(error="photo not found"), 404
    path.unlink()
    return jsonify(ok=True)


@app.delete("/api/reference")
def clear_reference():
    with _lock:
        _engine.set_reference(None)
        _hq.forget()
    return jsonify(ok=True)


def _render_hq(img, pts, prm, enhance=False, enh_blend=0.8):
    """Try the optional HQ (InsightFace) swap. Returns (frame or None, note for the UI).

    None means "fall back to the Fast swap"; the note says why (loading, missing model...).
    """
    _hq.ensure_loading()
    if enhance:
        _hq.ensure_enhancer(request.args.get("enh_model"))   # start early: it takes longest to load
    st = _hq.status()
    if st["state"] != "ready":
        return None, ("HQ model loading..." if st["state"] == "loading" else st["reason"])
    if not _hq.sync_source(_engine.reference):
        return None, _hq.source_error or "HQ needs a reference photo"
    base = img
    if prm.has_edits() and pts is not None:      # forge sliders still work: reshape first, then swap
        base = _engine._reshape_live(img, pts, edit_landmarks(pts, prm))
    notes = []
    enhancer = None
    if enhance:
        if _hq.enh_state == "ready":
            enhancer = _hq.enhancer
        elif _hq.enh_state == "loading":
            notes.append("enhancer loading (first time ~20 s, then ~3 s)...")
        else:
            notes.append(_hq.enh_reason or "enhancer unavailable")
    out, _ = _hq.swapper.render(base, pts, prm.swap_strength, enhancer=enhancer, enh_blend=enh_blend,
                                quality=_quality(request.args))
    return out, "; ".join(notes)


@app.post("/api/frame")
def frame():
    if not _consented():
        return jsonify(error="consent required"), 403
    t = tracker()
    if t is None:
        return jsonify(error=_tracker_error), 503
    img = _decode(request.get_data())
    if img is None:
        return jsonify(error="bad frame"), 400
    h, w = img.shape[:2]
    if w > MAX_W:
        img = cv2.resize(img, (MAX_W, int(h * MAX_W / w)), interpolation=cv2.INTER_AREA)
    prm = _params(request.args)
    want_hq = prm.mode == "swap" and request.args.get("backend") == "hq"
    with _lock:
        t0 = time.perf_counter()
        pts = t.track(img, time.monotonic() - _t0)
        # the enhancer runs only for the "high" quality fake
        enhance = request.args.get("enh") == "1" and _quality(request.args) == "high"
        enh_blend = _num(request.args, "enh_blend", 80, 0, 100) / 100.0
        out, note = (_render_hq(img, pts, prm, enhance, enh_blend) if want_hq else (None, ""))
        used = "hq" if out is not None else "fast"
        if out is None:
            out = _engine.render(img, pts, prm)
        if request.args.get("debug") == "1":         # developer overlay, off by default
            info = getattr(_hq.swapper, "debug", None) if used == "hq" else None
            if info is None:
                info = {"pose": estimate_pose(pts, img.shape) if pts is not None else None,
                        "note": "Fast (classical) swap: no HQ mask to show"}
            out = draw_debug(out, pts, info)
        # Badge first, then the invisible watermark over the whole frame (safeguard b).
        sent = _lab.mark(_badge(out))
        ms = (time.perf_counter() - t0) * 1000
    ok, buf = cv2.imencode(".jpg", sent, [cv2.IMWRITE_JPEG_QUALITY, 88])
    is_fake = prm.mode == "swap" and _engine.reference is not None and pts is not None
    _lab.on_frame(img, buf.tobytes(), pts, is_fake, _quality(request.args))   # live checks, 1 in 5 frames
    resp = Response(buf.tobytes(), mimetype="image/jpeg")
    resp.headers["X-Face"] = "1" if pts is not None else "0"
    resp.headers["X-Process-Ms"] = f"{ms:.0f}"
    resp.headers["X-Safeguards"] = "3"                     # detection, watermark, hash run live
    resp.headers["X-Backend"] = used                       # which swap actually ran
    resp.headers["X-HQ-State"] = _hq.state
    resp.headers["X-HQ-Note"] = _header_text(note)
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ------------------------------------------------------------------ safeguards lab
def _json_settings(raw) -> dict:
    """Only known attack names, only numbers: anything else from the page is ignored."""
    from .attacks import FUNCS
    out = {}
    for k, v in (raw or {}).items():
        if k in FUNCS:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if f == f:                                    # not NaN
                out[k] = f
    return out


def _quality(args) -> str:
    """The fake's quality from the page: crude / standard / high (anything else = high)."""
    q = args.get("quality", "high")
    return q if q in ("crude", "standard", "high") else "high"


def _enabled(raw) -> list:
    """Attack names for the budget slider: only known ones."""
    from .attacks import FUNCS
    return [n for n in (raw if isinstance(raw, list) else []) if isinstance(n, str) and n in FUNCS]


def _threshold(body):
    """Hash threshold from the request, or None to use the Lab's current setting."""
    if "threshold" not in (body or {}):
        return None
    try:
        v = float(body["threshold"])
    except (TypeError, ValueError):
        return None
    return None if v != v else int(min(max(v, 0), 32))


@app.get("/api/lab/published")
def lab_published():
    """The cited published figures (no consent needed: they contain no visitor data)."""
    return jsonify(PUBLISHED)


@app.get("/api/lab/live")
def lab_live():
    if not _consented():
        return jsonify(error="consent required"), 403
    return jsonify(_lab.live_status())


@app.post("/api/lab/attack")
def lab_attack():
    if not _consented():
        return jsonify(error="consent required"), 403
    body = request.get_json(silent=True) or {}
    if "budget" in body:                           # the Lab's attack-budget slider
        from .attacks import budget_settings
        try:
            b = float(body["budget"])
        except (TypeError, ValueError):
            b = 0.0
        settings = budget_settings(0.0 if b != b else b, _enabled(body.get("enabled")))
    else:                                          # explicit strengths per attack
        settings = _json_settings(body.get("settings"))
    r = _lab.attack(settings, _threshold(body))
    return jsonify(r), (409 if "error" in r else 200)


@app.post("/api/lab/grid")
def lab_grid():
    if not _consented():
        return jsonify(error="consent required"), 403
    body = request.get_json(silent=True) or {}
    r = _lab.grid(_threshold(body), _json_settings(body.get("settings")))
    return jsonify(r), (409 if "error" in r else 200)


@app.post("/api/lab/config")
def lab_config():
    """Defender sliders: detector threshold, hash threshold, watermark strength."""
    if not _consented():
        return jsonify(error="consent required"), 403
    return jsonify(_lab.set_config(request.get_json(silent=True) or {}))


@app.post("/api/lab/curve")
def lab_curve():
    """Demo-measured detector score, watermark recovery and hash distance vs attack budget."""
    if not _consented():
        return jsonify(error="consent required"), 403
    r = _lab.curve(_enabled((request.get_json(silent=True) or {}).get("enabled")))
    return jsonify(r), (409 if "error" in r else 200)


@app.get("/api/lab/quiz")
def lab_quiz():
    if not _consented():
        return jsonify(error="consent required"), 403
    r = _lab.new_quiz()
    return jsonify(r), (409 if "error" in r else 200)


@app.post("/api/lab/quiz")
def lab_quiz_answer():
    if not _consented():
        return jsonify(error="consent required"), 403
    r = _lab.score_quiz((request.get_json(silent=True) or {}).get("answers") or {})
    return jsonify(r), (409 if "error" in r else 200)


def main(host="127.0.0.1", port=5000):
    ensure_model()                              # first run only: fetch the ~4 MB landmark model
    # 127.0.0.1 only: the webcam feed must never be reachable from other machines.
    print(f"\n  Live Deepfake Simulator -> http://{host}:{port}\n")
    app.run(host=host, port=port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
