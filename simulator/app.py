"""Flask server for the Live Deepfake Simulator.

Author: Victoria Yefymenko

Everything runs locally. Frames arrive from the browser as JPEG, are processed in
memory, and are returned; nothing is written to disk. A consent step is enforced
on the server, not just in the page, and every output frame carries a visible
"SYNTHETIC" badge so an exported screenshot cannot be passed off as real.
"""
from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, Response

from . import safeguards
from .engine import DeepfakeEngine, Params, Reference
from .landmarks import FaceTracker, ModelMissing, MODEL_PATH, MODEL_URL

STATIC = Path(__file__).resolve().parent / "static"
MAX_W = 480                      # processing width: keeps the live loop responsive on a CPU
MAX_UPLOAD = 8 * 1024 * 1024

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD

_lock = threading.Lock()
_engine = DeepfakeEngine()
_tracker: FaceTracker | None = None
_tracker_error: str | None = None
_consent_tokens: set[str] = set()
_t0 = time.monotonic()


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
    scale = max(0.4, w / 1000)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (8, h - th - 20), (tw + 24, h - 8), (20, 20, 20), -1)
    cv2.putText(img, text, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _consented() -> bool:
    return request.headers.get("X-Consent-Token", "") in _consent_tokens


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/status")
def status():
    ok = tracker() is not None
    return jsonify(ready=ok, error=_tracker_error, model=str(MODEL_PATH.name),
                   has_reference=_engine.reference is not None)


@app.post("/api/consent")
def consent():
    token = secrets.token_urlsafe(16)
    _consent_tokens.add(token)
    return jsonify(token=token)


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
        _engine.set_reference(Reference(img, pts))
    return jsonify(ok=True)


@app.delete("/api/reference")
def clear_reference():
    with _lock:
        _engine.set_reference(None)
    return jsonify(ok=True)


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
    a = request.args
    f = lambda k, d=0.0: float(a.get(k, d))
    prm = Params(mode=a.get("mode", "forge"), smile=f("smile"), brow=f("brow"), eyes=f("eyes"),
                 jaw=f("jaw"), nose=f("nose"), lips=f("lips"), smooth=f("smooth", 0.35),
                 swap_strength=f("strength", 1.0))
    with _lock:
        t0 = time.perf_counter()
        pts = t.track(img, time.monotonic() - _t0)
        out = _engine.render(img, pts, prm)
        verdicts = safeguards.run_all(img, out)
        ms = (time.perf_counter() - t0) * 1000
    ok, buf = cv2.imencode(".jpg", _badge(out), [cv2.IMWRITE_JPEG_QUALITY, 88])
    resp = Response(buf.tobytes(), mimetype="image/jpeg")
    resp.headers["X-Face"] = "1" if pts is not None else "0"
    resp.headers["X-Process-Ms"] = f"{ms:.0f}"
    resp.headers["X-Safeguards"] = str(len(verdicts))
    resp.headers["Cache-Control"] = "no-store"
    return resp


def main(host="127.0.0.1", port=5000):
    if not MODEL_PATH.exists():                 # first run: fetch the ~4 MB landmark model
        try:
            import urllib.request
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading face-landmark model (one time)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as e:
            print("Model download failed:", e, "\n  Run `python download_models.py` or save it manually.")
    # 127.0.0.1 only: the webcam feed must never be reachable from other machines.
    print(f"\n  Live Deepfake Simulator -> http://{host}:{port}\n")
    app.run(host=host, port=port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
