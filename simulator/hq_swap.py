"""OPTIONAL "HQ Swap" backend: a neural face swap with InsightFace's inswapper_128.

Author: Victoria Yefymenko -- ENGL 119 Section 003

RESEARCH USE ONLY, OFF BY DEFAULT. As far as we know, inswapper_128 and the buffalo_l
models are released by InsightFace for NON-COMMERCIAL RESEARCH use only. We have NOT
verified the exact licence terms; check them before any other use (see README.md).

WHAT THIS FILE DOES
-------------------
The classical "Fast" swap (engine.py) stretches a photo over your face. This backend
uses a neural network that was trained to *redraw* a face with someone else's identity:

  reference photo -> find face -> ArcFace "identity fingerprint" (512 numbers), ONCE
  each live frame -> find face + 5 key points (eyes, nose, mouth corners)
                  -> cut out a 128x128 face crop, lined up the same way every time
                  -> inswapper redraws that crop with the reference identity
                  -> paste it back through a soft face-shaped mask.

WHY IT IS IN THE DEMO
---------------------
It shows how much better a *free, downloadable* model is than our hand-made fake,
which is why the report argues detection alone cannot keep up (Carlini & Farid;
Ciftci et al.). Same consent gate, same SYNTHETIC badge, same memory-only rule.

PRIVACY
-------
Nothing here downloads anything. insightface CAN auto-download models; we avoid that
by checking the files exist first and giving insightface exact file/folder paths.
The identity fingerprint is a biometric, so it lives in memory only and is dropped
with the reference photo (Remove reference / Next visitor).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .engine import (CHEEK_L, CHEEK_R, EYE_L_RING, EYE_R_RING, MOUTH_L, MOUTH_R, NOSE_TIP,
                     oval_mask, match_grain)
from .landmarks import OneEuro

MODELS = Path(__file__).resolve().parent.parent / "models"
SWAP_MODEL = MODELS / "inswapper_128.onnx"
BUFFALO_DIR = MODELS / "buffalo_l"                       # face detector + identity model
BUFFALO_FILES = ("det_10g.onnx", "w600k_r50.onnx")

# Only these two "execution providers" are ever allowed. onnxruntime also ships an
# "AzureExecutionProvider" that runs models in the cloud; we never let it be used.
ALLOWED_PROVIDERS = ("CoreMLExecutionProvider", "CPUExecutionProvider")

# Where the 5 key points must land in the 128x128 crop (InsightFace's ArcFace template,
# shifted for 128 px). Lining every frame up the same way is what lets the model work.
_TEMPLATE_128 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                          [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
_TEMPLATE_128[:, 0] += 8.0      # the template is for 112 px; a 128 px crop adds 8 px each side

TARGET_FPS = 12           # below this, swap only every 2nd frame and re-use the last face


class HQUnavailable(RuntimeError):
    """HQ cannot run (missing model, missing package...). The message is shown in the UI."""


def missing_files() -> list[str]:
    """Model files the HQ backend needs that are not on this computer (relative paths)."""
    need = [SWAP_MODEL] + [BUFFALO_DIR / f for f in BUFFALO_FILES]
    def short(p):                       # "models/inswapper_128.onnx" reads better than a full path
        try:
            return str(p.relative_to(MODELS.parent))
        except ValueError:
            return str(p)
    return [short(p) for p in need if not p.is_file()]


def pick_providers(available) -> list[str]:
    """CoreML (Apple Neural Engine / GPU) first if present, then CPU. Never anything else."""
    chosen = [p for p in ALLOWED_PROVIDERS if p in available]
    return chosen or ["CPUExecutionProvider"]


def similarity_transform(src, dst):
    """Best rotation + uniform scale + shift mapping 5 points `src` onto `dst`.

    (Umeyama 1991 least-squares fit.) This is the "line the face up" step: it rotates
    and scales the frame so the eyes, nose and mouth sit where the model expects them.
    Returns a 2x3 matrix for cv2.warpAffine.
    """
    src = np.asarray(src, np.float64); dst = np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    cov = d0.T @ s0 / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # avoid a mirror-image solution
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / (s0 ** 2).sum(1).mean()
    t = md - scale * R @ ms
    return np.hstack([scale * R, t[:, None]]).astype(np.float32)


def mediapipe_keypoints(p):
    """InsightFace-style 5 points from MediaPipe landmarks, ordered left-to-right on screen."""
    eyes = sorted([p[EYE_L_RING].mean(0), p[EYE_R_RING].mean(0)], key=lambda q: q[0])
    mouth = sorted([p[MOUTH_L], p[MOUTH_R]], key=lambda q: q[0])
    return np.array([eyes[0], eyes[1], p[NOSE_TIP], mouth[0], mouth[1]], np.float32)


class HQSwapper:
    """Loads the models once and swaps faces frame by frame."""

    def __init__(self):
        missing = missing_files()
        if missing:
            raise HQUnavailable("HQ model files missing: " + ", ".join(missing)
                                + ". Using the Fast (classical) swap instead.")
        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis
            from insightface.model_zoo import get_model
        except Exception as e:        # package not installed / wrong Python version
            raise HQUnavailable("HQ needs the optional packages: pip install -r requirements-hq.txt "
                                "&& pip install --no-deps insightface==2.1 (Python 3.12-3.14). "
                                f"Details: {e}") from e
        ort.set_default_logger_severity(3)
        self.providers = pick_providers(ort.get_available_providers())
        # name=<folder path> makes insightface load from that folder and never download.
        self.analysis = FaceAnalysis(name=str(BUFFALO_DIR), allowed_modules=["detection", "recognition"],
                                     providers=self.providers)
        self.analysis.prepare(ctx_id=0, det_size=(320, 320))
        # An exact .onnx path (with the default download=False) also never downloads.
        self.swapper = get_model(str(SWAP_MODEL), providers=self.providers)
        self._latent = None                  # reference identity, in the swap model's format
        self._kps_filter = OneEuro(min_cutoff=1.0, beta=0.05)   # steadier crop = less flicker
        self._last_fake = None               # last 128x128 swapped crop (for skip frames)
        self._frame_no = 0
        self.swap_ms = 0.0                   # running average, shown as a hint in the UI
        self.every_other = False

    # -- the reference identity ----------------------------------------------------
    def set_source(self, image_bgr) -> bool:
        """Compute the reference identity once. Returns False if no face is found."""
        faces = self.analysis.get(image_bgr)
        if not faces:
            self._latent = None
            return False
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        latent = face.normed_embedding.reshape(1, -1) @ self.swapper.emap   # model-specific mapping
        self._latent = (latent / np.linalg.norm(latent)).astype(np.float32)
        self._last_fake = None
        return True

    def clear_source(self):
        """Forget the identity fingerprint (biometric data: memory only, dropped on request)."""
        self._latent = None
        self._last_fake = None
        self._kps_filter.reset()

    @property
    def has_source(self) -> bool:
        return self._latent is not None

    # -- one live frame ------------------------------------------------------------------
    def _keypoints(self, frame, mp_pts=None):
        """5 key points (left eye, right eye, nose, left/right mouth corner) for this frame.

        InsightFace's own detector first; if it misses (odd angle, low light) but MediaPipe
        is tracking the face, take the same 5 points from MediaPipe's 468 landmarks so the
        swap does not flicker back to the real face.
        """
        bboxes, kpss = self.analysis.det_model.detect(frame, max_num=1)
        if bboxes.shape[0] and kpss is not None:
            kps = kpss[0].astype(np.float32)
        elif mp_pts is not None:
            kps = mediapipe_keypoints(mp_pts)
        else:
            self._kps_filter.reset()
            return None
        return self._kps_filter(kps, time.monotonic())

    def render(self, frame, mp_pts=None, strength=1.0):
        """Swap the face in `frame`. Returns (output, swapped_this_frame: bool)."""
        if self._latent is None:
            return frame, False
        t_start = time.perf_counter()
        kps = self._keypoints(frame, mp_pts)
        if kps is None:
            return frame, False
        M = similarity_transform(kps, _TEMPLATE_128)
        self._frame_no += 1
        reuse = self.every_other and self._last_fake is not None and self._frame_no % 2 == 0
        if reuse:
            fake = self._last_fake            # skip frame: re-use last face, lined up to NEW position
        else:
            crop = cv2.warpAffine(frame, M, (128, 128), borderValue=0.0)
            blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (128, 128), (0, 0, 0), swapRB=True)
            names = self.swapper.input_names
            pred = self.swapper.session.run(self.swapper.output_names,
                                            {names[0]: blob, names[1]: self._latent})[0]
            fake = np.clip(255 * pred[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)[:, :, ::-1]
            self._last_fake = fake
        out = self._paste(frame, fake, M, mp_pts, strength)
        if not reuse:
            # Time the WHOLE frame (detect + swap + paste), averaged over recent frames.
            # Adaptive: if a full swap frame is too slow for TARGET_FPS, swap only every
            # 2nd frame; the frames in between re-use the last face, lined up to where the
            # head is NOW, so motion stays smooth while expressions update ~half as often.
            ms = (time.perf_counter() - t_start) * 1000
            self.swap_ms = ms if self.swap_ms == 0 else 0.8 * self.swap_ms + 0.2 * ms
            self.every_other = self.swap_ms > 1000.0 / TARGET_FPS
        return out, not reuse

    def _paste(self, frame, fake, M, mp_pts, strength):
        """Put the 128x128 swapped face back into the full frame, softly."""
        h, w = frame.shape[:2]
        IM = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(fake, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        inside = cv2.warpAffine(np.full((128, 128), 255, np.uint8), IM, (w, h), borderValue=0)
        fw = float(np.linalg.norm(mp_pts[CHEEK_R] - mp_pts[CHEEK_L])) if mp_pts is not None else w / 4
        inside = cv2.erode(inside, np.ones((max(3, int(0.04 * fw)),) * 2, np.uint8))
        if mp_pts is not None:
            # MediaPipe's face outline (already tracked for the Fast mode) gives a tighter,
            # face-shaped mask than the square crop: no background or hair gets pasted.
            mask = cv2.min(oval_mask(mp_pts, frame.shape, feather=0.05, erode=0.03), inside)
        else:
            mask = cv2.GaussianBlur(inside, (0, 0), max(2.0, 0.05 * fw))
        back = match_grain(back, frame, mask)         # a 128 px face is too clean when upscaled
        a = (mask.astype(np.float32) / 255.0 * float(np.clip(strength, 0, 1)))[..., None]
        return np.clip(frame * (1 - a) + back * a, 0, 255).astype(np.uint8)


class HQManager:
    """Loads HQSwapper in the background (it takes several seconds) and reports its state.

    States: "off" (never asked for), "loading", "ready", "unavailable" (with a reason).
    While it loads, frames keep using the Fast swap so the video never freezes.
    """

    def __init__(self, factory=HQSwapper):
        self._factory = factory
        self._lock = threading.Lock()
        self.state, self.reason, self.swapper = "off", None, None
        self._source_ref = None              # which Reference the identity was computed from
        self.source_error = None             # e.g. "no face found in the reference photo"

    def ensure_loading(self):
        with self._lock:
            if self.state != "off":
                return
            missing = missing_files() if self._factory is HQSwapper else []
            if missing:                       # answer at once, no thread needed
                self.state = "unavailable"
                self.reason = ("HQ model files missing: " + ", ".join(missing)
                               + ". Using the Fast (classical) swap instead.")
                return
            self.state = "loading"
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            sw = self._factory()
            with self._lock:
                self.swapper, self.state, self.reason = sw, "ready", None
        except Exception as e:
            with self._lock:
                self.state = "unavailable"
                self.reason = str(e) if isinstance(e, HQUnavailable) else f"HQ failed to load: {e}"

    def status(self) -> dict:
        return {"state": self.state, "reason": self.reason,
                "providers": getattr(self.swapper, "providers", None),
                "every_other": bool(getattr(self.swapper, "every_other", False))}

    def sync_source(self, reference) -> bool:
        """Make sure the swapper's identity matches the current reference photo."""
        sw = self.swapper
        if sw is None:
            return False
        if reference is None:
            if self._source_ref is not None:
                sw.clear_source(); self._source_ref = None
            self.source_error = None
            return False
        if reference is not self._source_ref:
            self._source_ref = reference
            ok = sw.set_source(reference.image)
            self.source_error = None if ok else "HQ could not find a face in the reference photo"
        return sw.has_source

    def forget(self):
        """Drop the identity fingerprint (Remove reference / Next visitor)."""
        if self.swapper is not None:
            self.swapper.clear_source()
        self._source_ref = None
        self.source_error = None
