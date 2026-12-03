# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face landmark tracking.

Author: Victoria Yefymenko

Wraps MediaPipe's FaceLandmarker (Tasks API) and adds temporal smoothing.
Smoothing matters for realism: raw per-frame landmarks jitter by a pixel or two,
and a warp driven by jittery points shimmers. The report notes that detectors
look for exactly this kind of temporal inconsistency, so a fake that does not
shimmer is a *harder* test for the safeguards we implement later.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class ModelMissing(RuntimeError):
    pass


def ensure_model(verbose=True) -> bool:
    """Download the ~4 MB landmark model once, if it is not already in models/.

    This is the ONLY network call the project makes, and it only downloads Google's
    public model file; no video, photo or user data is ever sent anywhere.
    We pass certifi's certificate bundle because the python.org installer on macOS
    ships without system certificates, which makes a plain download fail with
    CERTIFICATE_VERIFY_FAILED.
    """
    import ssl
    import urllib.request
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return True
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    if verbose:
        print("Downloading face-landmark model (one time):", MODEL_URL)
    try:
        with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=60) as r:
            data = r.read()
        tmp = MODEL_PATH.with_suffix(".part")        # write-then-rename: no half-written model
        tmp.write_bytes(data)
        tmp.replace(MODEL_PATH)
        return True
    except Exception as e:
        if verbose:
            print("Model download failed:", e)
            print("Open the URL above in a browser and save the file as", MODEL_PATH)
        return False


class OneEuro:
    """One-Euro filter (Casiez et al., 2012): heavy smoothing when still, light when moving.

    Removes jitter without making the face lag behind fast head turns.
    """

    def __init__(self, min_cutoff=1.5, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        dx = (x - self.x) / dt
        self.dx = a_d * dx + (1 - a_d) * self.dx
        # per-point speed -> per-point cutoff
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class FaceTracker:
    """Detects one face and returns 468 (x, y) pixel landmarks, smoothed over time."""

    def __init__(self, model_path: os.PathLike = MODEL_PATH):
        if not Path(model_path).exists():
            raise ModelMissing(
                f"Landmark model not found at {model_path}. Run: python download_models.py"
            )
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self._mp = mp
        base = mpt.BaseOptions(model_asset_path=str(model_path))
        self._video = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base, running_mode=vision.RunningMode.VIDEO, num_faces=1,
                min_face_detection_confidence=0.5, min_tracking_confidence=0.5,
            )
        )
        self._image = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base, running_mode=vision.RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=0.4,
            )
        )
        self._filter = OneEuro()
        self._t_ms = 0

    def _to_points(self, result, w, h):
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0][:468]
        return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

    def track(self, frame_bgr: np.ndarray, t_seconds: float):
        """Live frame -> smoothed landmarks, or None if no face."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._t_ms = max(self._t_ms + 1, int(t_seconds * 1000))  # must strictly increase
        pts = self._to_points(self._video.detect_for_video(img, self._t_ms), w, h)
        if pts is None:
            self._filter.reset()
            return None
        return self._filter(pts, t_seconds)

    def detect_still(self, image_bgr: np.ndarray):
        """Single photo -> landmarks (used for the consenting reference face)."""
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        return self._to_points(self._image.detect(img), w, h)
