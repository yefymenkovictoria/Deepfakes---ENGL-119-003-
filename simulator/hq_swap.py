# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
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
                  -> lift it into a 512x512 crop (the layout face enhancers expect)
                  -> optional enhancer adds skin/eye/teeth detail (enhancer.py)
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

import functools
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .engine import (EYE_L_RING, EYE_R_RING, FACE_OVAL, MOUTH_L, MOUTH_R, NOSE_TIP, TRIANGLES_FILLED, match_grain,
                     match_lighting)
from .landmarks import OneEuro
from .workers import LatestOnlyWorker
from .headpose import estimate_pose, project_face
from .meshwarp import MeshWarp, WARP_POINTS
from .enhancer import FFHQ_512, AsyncEnhancer, EnhancerUnavailable, FaceEnhancer, find_enhancer, \
    missing_message as enhancer_missing_message, ENHANCERS, COREML_CACHE, DEFAULT_KIND as DEFAULT_ENHANCER

ENHANCER_KINDS = tuple(ENHANCERS)

MODELS = Path(__file__).resolve().parent.parent / "models"
# fp16 first: on this MacBook Air it runs in ~42 ms instead of ~74 ms (measured), and its
# output differs from fp32 by ~0.5 brightness levels on average. Adapted from Deep-Live-Cam,
# which ships both variants (they pick fp16 for NVIDIA GPUs; on Apple silicon CoreML we
# measured fp16 to be faster too).
SWAP_CANDIDATES = [MODELS / "inswapper_128_fp16.onnx", MODELS / "inswapper_128.onnx"]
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

# Async swap (adapted from Deep-Live-Cam's AsyncLiveSwapper, AGPL-3.0): the swap network
# runs in its own thread; each frame pastes the NEWEST swapped face at the CURRENT head
# position. The video runs at tracking speed; the face's expression is one model run behind.
FIRST_RESULT_WAIT = 0.25  # s to wait for the very first swapped face (no flash of the real one)
FACE_LOSS_GRACE = 0.5     # s: keep the last swapped face this long after the face is lost
MAX_TARGET_JUMP = 2.0     # eye centre moved > 2 eye-distances in one frame -> treat as a new face
MAX_TARGET_SCALE = 1.5    # eye distance changed by > 1.5x in one frame   -> treat as a new face
CROP = 512                # working size of the aligned face crop when the enhancer is on
FAST_CROP = 256           # without the enhancer: the face is only ~180 px on screen anyway,
                          # so a 256 crop looks the same and costs 4x fewer pixels
DETECT_EVERY = 5          # with MediaPipe tracking, InsightFace's detector only refines the
                          # alignment slowly (see _fuse_keypoints), so every 5th frame is enough
# Face mask settings (px at 512; tuned with tools/headturn_report.py --synthetic, against
# exact landmarks AND far-side landmarks placed 4 % of the face width too far out):
# Graceful fallback (head-turn step 4): past these limits inswapper's output breaks up, so
# the swap fades out over FADE frames instead, and fades back in when the head returns.
YAW_LIMIT = 55.0          # degrees
PITCH_LIMIT = 40.0        # degrees
POSE_HYSTERESIS = 5.0     # come back this much further before fading back in
MIN_DET_SCORE = 0.45      # InsightFace detector confidence below this -> fade out
SLOW_FPS = 10.0           # below this, the enhancer detail is added on alternate frames only
FADE_STEP = 0.2           # opacity change per frame: 5 frames from full to none (~0.2 s)
HOLD_FRAMES = 3           # keep the last alignment this many frames when tracking drops

# Colour transfer from the live face to the swapped one: "reinhard" (LAB mean/spread,
# default) or "hist" (LAB histogram matching, from DeepFaceLab). Compare both on a recorded
# clip with tools/headturn_report.py --colour reinhard / --colour hist.
COLOUR_MODE = "reinhard"
# Swap quality, so the Safeguard Lab can test crude AND convincing fakes:
#   crude     the raw network output pasted through a hard-edged mask: no colour or light
#             match, no temporal smoothing, no live mouth, no grain, no multi-band blend
#   standard  the full pipeline below, without the face enhancer
#   high      the full pipeline with the GFPGAN enhancer (the app turns it on for "high")
QUALITIES = ("crude", "standard", "high")

MASK_TRIM_FROM = 5.0      # yaw (deg) where the far-side trim starts ...
MASK_TRIM_FULL = 60.0     # ... and where it reaches its full size
MASK_FAR_TRIM = 0.03      # far-side cut-back at full turn, as a share of the crop
MASK_ERODE = (16, 6)      # shrink: 16 px facing the camera, +6 when turned
MASK_BLUR = (8, 6)        # feather (Gaussian sigma): 8 px facing the camera, +6 when turned
FRONTAL_DEG = 20.0        # |yaw| and |pitch| below this count as "facing the camera"
ENHANCE_MIN_INTERVAL = 0.2    # seconds between enhancer runs at the very least: leaves the
                              # GPU free part of the time for the swap network itself

# Enhancer detail is only re-used where the face looks the same as when the enhancer saw
# it. Brightness change (0-255) at which re-use fades to zero:
DETAIL_CHANGE_LIMIT = 14.0
# Frame-to-frame smoothing of the swapped face: how much of the previous frame to keep
# where nothing moved (0 = none). Changes bigger than TEMPORAL_CHANGE_LIMIT are never smoothed.
TEMPORAL_KEEP = 0.5
TEMPORAL_CHANGE_LIMIT = 10.0


def _to3x3(M):
    return np.vstack([M, [0.0, 0.0, 1.0]])


@functools.lru_cache(maxsize=4)
def forehead_fade(size=CROP):
    """Vertical ramp in the face crop: 0 near the hairline, 1 from the brows down.

    The hairline is where a pasted face looks most fake (skin meets someone else's hair).
    Fading the swap out over the upper forehead lets the real forehead and hair take over.
    """
    k = size / CROP                                              # positions below are for 512 px
    y = np.arange(size, dtype=np.float32)
    t = np.clip((y - 95.0 * k) / (70.0 * k), 0, 1)
    ramp = t * t * (3 - 2 * t)                                   # smoothstep
    return np.repeat(ramp[:, None], size, axis=1)


FOREHEAD_FADE = forehead_fade(CROP)


# Inner edge of the lips (MediaPipe numbering), going round the mouth opening.
INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]


def mouth_mask_512(mp_pts, M512, size=CROP):
    """Soft mask of the OPEN mouth (teeth, tongue) in the 512 crop; all zero when closed.

    inswapper draws the inside of the mouth at only 128 px, so teeth smear when people talk.
    We put the user's REAL mouth interior back inside the swapped lips. The mask:
      * follows the inner lip contour, shrunk ~2 px so the user's own lip edge stays hidden;
      * fades in with how open the mouth is (no popping when the lips just part).
    """
    lips = cv2.transform(mp_pts[INNER_LIPS][None].astype(np.float32), M512)[0]
    width = float(np.linalg.norm(lips[0] - lips[10])) + 1e-6          # corner to corner
    area = abs(cv2.contourArea(lips))
    openness = area / (width * width)                                  # 0 closed ... ~0.4 wide open
    weight = float(np.clip((openness - 0.02) / 0.05, 0, 1))
    k = size / CROP
    m = np.zeros((size, size), np.uint8)
    if weight > 0:
        cv2.fillPoly(m, [np.round(lips).astype(np.int32)], 255)
        e = max(3, int(5 * k) | 1)
        m = cv2.erode(m, np.ones((e, e), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 2.5 * k))
    return (m.astype(np.float32) / 255.0) * weight


@functools.lru_cache(maxsize=2)
def soft_ellipse_128(axis=0.44, blur=12.0):
    """Soft elliptical alpha in inswapper's aligned 128 crop, made ONCE and cached.

    Warping a plain white square left the crop's straight edges near-opaque, and they
    could show as a faint box at the jaw. An ellipse fades the corners out completely.
    Adapted from Deep-Live-Cam (AGPL-3.0): axes 0.44 x size, Gaussian blur sigma 12.
    """
    m = np.zeros((128, 128), np.uint8)
    r = int(128 * axis)
    cv2.ellipse(m, (64, 64), (r, r), 0, 0, 360, 255, -1)
    return cv2.GaussianBlur(m, (31, 31), blur)


def hist_match_lab(face, live, core, q):
    """Per-channel histogram matching in LAB inside the face (the alternative to Reinhard).

    Maps each L/a/b value of the swapped face to the value at the same rank (quantile) in
    the live face, using only the pixels inside `core` (a q x q downscaled mask).
    Adapted from DeepFaceLab (GPL-3.0): core/imagelib/color_transfer.channel_hist_match.
    """
    lab_f = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    small_f = cv2.cvtColor(cv2.resize(face, (q, q), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    small_l = cv2.cvtColor(cv2.resize(live, (q, q), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    luts = []
    qs = np.linspace(0, 1, 256)
    for c in range(3):
        src = np.sort(small_f[..., c][core].astype(np.float32))
        ref = np.sort(small_l[..., c][core].astype(np.float32))
        cdf = np.searchsorted(src, np.arange(256), side="right") / len(src)     # value -> rank
        luts.append(np.interp(cdf, qs, np.quantile(ref, qs)))                  # rank -> live value
    return np.stack(luts, 1)                                                     # (256, 3) look-up table


def apply_lut_lab(face, lut):
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    out = np.stack([lut[lab[..., c], c] for c in range(3)], -1)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def lab_stats(img, m):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[m]
    return px.mean(0), px.std(0) + 1e-3


def pyramid_blend(base, top, alpha, levels=4):
    """Laplacian-pyramid ("multi-band") blend of `top` over `base` (Burt & Adelson 1983).

    Each image is split into frequency bands. Coarse bands (overall brightness/colour)
    are blended over a WIDE soft edge, fine bands (pores, eyelashes) over a NARROW one.
    Result: no visible seam, and no blurry halo either. Works on float32 arrays.
    """
    gb, gt, ga = [base], [top], [alpha]
    for _ in range(levels):
        gb.append(cv2.pyrDown(gb[-1])); gt.append(cv2.pyrDown(gt[-1])); ga.append(cv2.pyrDown(ga[-1]))
    out = gt[-1] * ga[-1][..., None] + gb[-1] * (1 - ga[-1][..., None])
    for i in range(levels - 1, -1, -1):
        size = (gb[i].shape[1], gb[i].shape[0])
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=size)
        lt = gt[i] - cv2.pyrUp(gt[i + 1], dstsize=size)
        a = ga[i][..., None]
        out = cv2.pyrUp(out, dstsize=size) + lt * a + lb * (1 - a)
    return out


def default_face_mask_512(size=CROP):
    """Soft face-shaped ellipse in the face crop, used when MediaPipe has no landmarks."""
    k = size / CROP
    m = np.zeros((size, size), np.uint8)
    cv2.ellipse(m, (int(256 * k), int(290 * k)), (int(150 * k), int(195 * k)), 0, 0, 360, 255, -1)
    return cv2.GaussianBlur(m, (0, 0), 12 * k)


@functools.lru_cache(maxsize=1)
def _frontal_winding():
    """Which way round each mesh triangle's corners go when the face looks at the camera.
    A triangle whose corners go the other way round on screen has turned away (hidden)."""
    p = project_face(0, 0, 0)
    t = TRIANGLES_FILLED
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    return np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _turn_amount(yaw):
    """0 when facing the camera, rising to 1 by MASK_TRIM_FULL degrees of yaw."""
    return float(np.clip((abs(yaw) - MASK_TRIM_FROM) / (MASK_TRIM_FULL - MASK_TRIM_FROM), 0, 1))


def face_mask(mp_pts, M512, cover, size=CROP, pose=None):
    """Where the swapped face is shown, in the aligned face crop (uint8, 0..255).

    1. The face mesh's triangles that FACE THE CAMERA, warped by the same transform as the
       face. When the head turns, the far cheek's triangles turn away and drop out, so the
       mask ends at the real cheek edge instead of the outline's convex hull.
    2. Shrunk and feathered; both grow with the head turn (landmarks are least reliable on
       the far side, so we stay further inside there).
    3. Extra trim on the far side only: the mask is cut back by up to 3 % of the crop.
    4. Limited to where the swap network has output (`cover`), faded out at the hairline.
    Idea adapted from DeepFaceLab (GPL-3.0): masks from the landmark hull warped with the
    face (get_image_hull_mask), eroded and blurred in proportion to the face size
    (blur_image_hull_mask). Visible-triangle culling and the pose-dependent trim are ours.
    """
    if mp_pts is not None and size > FAST_CROP:
        # The mask is soft anyway: build it at 256 px (4x fewer pixels) and scale it up.
        r = FAST_CROP / size
        small = face_mask(mp_pts, (M512 * r).astype(np.float32),
                          np.full((FAST_CROP, FAST_CROP), 255, np.uint8), FAST_CROP, pose)
        big = cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR)
        return cv2.min(big, (cover.astype(np.float32) * forehead_fade(size)).astype(np.uint8))
    k = size / CROP
    if mp_pts is None:
        return (cv2.min(default_face_mask_512(size), cover).astype(np.float32) * forehead_fade(size)).astype(np.uint8)
    q = cv2.transform(mp_pts[None].astype(np.float32), M512)[0]
    t = TRIANGLES_FILLED
    a, b, c = q[t[:, 0]], q[t[:, 1]], q[t[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    try:
        facing = (np.sign(area) == _frontal_winding()) & (np.abs(area) > 0.5 * k * k)
    except Exception:                       # no face model to compare with: keep every triangle
        facing = np.abs(area) > 0.5 * k * k
    mask = np.zeros((size, size), np.uint8)
    polys = np.round(q[t[facing]] * 4).astype(np.int32)        # 2 bits of sub-pixel precision
    for tri in polys:
        cv2.fillConvexPoly(mask, tri, 255, cv2.LINE_8, 2)
    yaw = pose.yaw if pose is not None else 0.0
    turn = _turn_amount(yaw)
    e = max(3, int((MASK_ERODE[0] + MASK_ERODE[1] * turn) * k) | 1)   # grows with the turn
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
    if turn > 0:
        # Cut back the far edge only: AND the mask with itself shifted towards the near side.
        dx = int(round(MASK_FAR_TRIM * size * turn)) * (1 if yaw > 0 else -1)
        if dx != 0:
            shifted = np.zeros_like(mask)
            if dx > 0:
                shifted[:, dx:] = mask[:, :-dx]
            else:
                shifted[:, :dx] = mask[:, -dx:]
            mask = cv2.min(mask, shifted)
    mask = cv2.GaussianBlur(mask, (0, 0), (MASK_BLUR[0] + MASK_BLUR[1] * turn) * k)
    return (cv2.min(mask, cover).astype(np.float32) * forehead_fade(size)).astype(np.uint8)


def cover_mask(M128, M512, size=CROP):
    """Where the swap network's 128 crop lands inside the aligned face crop (soft ellipse)."""
    A = (_to3x3(M512) @ np.linalg.inv(_to3x3(M128)))[:2].astype(np.float32)
    return cv2.warpAffine(soft_ellipse_128(), A, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)


class HQUnavailable(RuntimeError):
    """HQ cannot run (missing model, missing package...). The message is shown in the UI."""


def _short(p) -> str:
    """"models/inswapper_128.onnx" reads better in the UI than a full path."""
    try:
        return str(Path(p).relative_to(MODELS.parent))
    except ValueError:
        return "/".join(Path(p).parts[-2:])   # outside models/: "folder/file" is clear enough


def swap_model_path() -> Path | None:
    """The swap model to use: the first candidate that exists (fp16 preferred)."""
    return next((p for p in SWAP_CANDIDATES if p.is_file()), None)


def missing_files() -> list[str]:
    """Model files the HQ backend needs that are not on this computer (relative paths)."""
    missing = [] if swap_model_path() else [" or ".join(_short(p) for p in SWAP_CANDIDATES)]
    return missing + [_short(BUFFALO_DIR / f) for f in BUFFALO_FILES if not (BUFFALO_DIR / f).is_file()]


def pick_providers(available) -> list[str]:
    """CoreML (Apple Neural Engine / GPU) first if present, then CPU. Never anything else."""
    chosen = [p for p in ALLOWED_PROVIDERS if p in available]
    return chosen or ["CPUExecutionProvider"]


def coreml_mlprogram(providers) -> list:
    """Same providers, but CoreML compiles to its newer "MLProgram" format with a disk cache.

    Needed for the fp16 swap model: in CoreML's default format it ran in ~330 ms here, in
    MLProgram format ~44 ms (fp32: ~72 ms either way). Measured on this MacBook Air.
    """
    out = []
    for name in providers:
        if name == "CoreMLExecutionProvider":
            COREML_CACHE.mkdir(parents=True, exist_ok=True)
            out.append((name, {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
                               "ModelCacheDirectory": str(COREML_CACHE)}))
        else:
            out.append(name)
    return out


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


class TransformFilter:
    """One-Euro smoothing of a similarity transform's PARAMETERS (not of the points).

    A similarity transform = where the crop's centre is, how much it is turned, how big.
    Smoothing those four numbers (rather than five noisy points) keeps the crop from
    jumping or wobbling, while a fast head movement still passes with little lag.
    Idea adapted from DeepFaceLab (GPL-3.0), get_averaged_transform_mat, which averages a
    crop's centre, diagonal directions and size over neighbouring frames; we use a causal
    One-Euro filter instead, because a live demo cannot look at future frames.
    """

    # min_cutoff 0.5 Hz, beta 4: jitter of the crop corners falls to ~30 % of the raw value,
    # lag at 100 px/s is ~1.5 px (measured). Lag does not move the face on screen (the crop
    # and the paste-back use the same transform); it only shifts what the network sees.
    def __init__(self, min_cutoff=0.5, beta=4.0):
        self._f = OneEuro(min_cutoff=min_cutoff, beta=beta)
        self._angle = None
        self._unit = None

    def reset(self):
        self._f.reset()
        self._angle = None
        self._unit = None

    def __call__(self, M, t, size):
        """M: frame -> crop (2x3) whose crop is size x size px. Returns the smoothed M."""
        a, b = float(M[0, 0]), float(M[1, 0])
        scale = float(np.hypot(a, b))
        angle = float(np.arctan2(b, a))
        if self._angle is not None:                 # unwrap: 179 deg -> -179 deg is a small step
            angle = self._angle + (angle - self._angle + np.pi) % (2 * np.pi) - np.pi
        centre = cv2.invertAffineTransform(M) @ np.array([size / 2, size / 2, 1.0])   # in frame px
        if self._unit is None:                       # fixed while tracking: half the first crop, in
            self._unit = size / 2 / scale            # frame px (so all four numbers are ~1 in size)
        unit = self._unit
        x = np.array([[centre[0] / unit], [centre[1] / unit], [angle], [np.log(scale)]], np.float64)
        y = self._f(x, t)[:, 0]
        self._angle = float(y[2])
        scale, angle = float(np.exp(y[3])), float(y[2])
        cx, cy = y[0] * unit, y[1] * unit
        c, s = scale * np.cos(angle), scale * np.sin(angle)
        tx = size / 2 - (c * cx - s * cy)
        ty = size / 2 - (s * cx + c * cy)
        return np.array([[c, -s, tx], [s, c, ty]], np.float32)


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
        self.model_name = swap_model_path().name
        self.swapper = get_model(str(swap_model_path()), providers=coreml_mlprogram(self.providers))
        self._latent = None                  # reference identity, in the swap model's format
        self._M128_filter = TransformFilter()       # steadier crops = steadier network input
        self._Mc_filter = TransformFilter()
        self._warp = None                            # MeshWarp, made on first use
        # The swap network in a background thread; job = aligned 128x128 crop of the live face.
        self._net = LatestOnlyWorker(self._run_net, name="face-swap")
        self._lost_at = None                 # when the face disappeared (for the grace period)
        self._last_eyes = None               # (eye centre, eye distance) on the previous frame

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
        self._net.reset()                    # faces made with the previous identity: drop them
        self._prev_face = None
        self._held, self._alpha = None, 0.0  # fade the new identity in
        return True

    def clear_source(self):
        """Forget the identity fingerprint (biometric data: memory only, dropped on request)."""
        self._latent = None
        self._net.reset()                    # swapped faces of the old visitor: drop them
        self._prev_face = None               # last swapped face crop: belongs to the old visitor
        self._held, self._alpha = None, 0.0  # their last face position, too
        self._colour_ema = None
        self._lut_ema = None
        self._kps_offset = None
        self._M128_filter.reset()
        self._Mc_filter.reset()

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
        det = None
        self._kp_calls = getattr(self, "_kp_calls", 0) + 1
        if mp_pts is None or self._kp_calls % DETECT_EVERY == 1:
            bboxes, kpss = self.analysis.det_model.detect(frame, max_num=1)
            det = kpss[0].astype(np.float32) if bboxes.shape[0] and kpss is not None else None
            # confidence of a face the detector FOUND; None if it found none (MediaPipe still tracks)
            self._det_score = float(bboxes[0, 4]) if bboxes.shape[0] and bboxes.shape[1] > 4 else None
        if mp_pts is not None:
            pose = (getattr(self, "debug", None) or {}).get("pose")
            frontal = pose is None or (abs(pose.yaw) < FRONTAL_DEG and abs(pose.pitch) < FRONTAL_DEG)
            # Learn the MediaPipe -> InsightFace correction only from near-frontal frames:
            # it is measured in eye distances, and eye distance shrinks when the head turns.
            kps = self._fuse_keypoints(det if frontal else None, mediapipe_keypoints(mp_pts))
        elif det is not None:
            kps = det
        else:
            self._M128_filter.reset()
            self._Mc_filter.reset()
            return None
        return kps

    def _fuse_keypoints(self, det, mp):
        """Steady AND correctly placed key points.

        MediaPipe's points are already smoothed (One-Euro) so they do not jitter, but its
        "eye centre" and "nose tip" sit a little differently from what inswapper was
        trained with. InsightFace's own points are placed right but jitter by a pixel or
        two per frame, and that jitter makes the whole face wobble.
        So: use MediaPipe's points + a slowly averaged correction towards InsightFace's.
        The correction is stored in units of eye distance, so it survives moving nearer
        to or further from the camera.
        """
        iod = float(np.linalg.norm(mp[1] - mp[0])) + 1e-6          # eye distance in pixels
        if det is not None:
            off = (det - mp) / iod
            prev = getattr(self, "_kps_offset", None)
            self._kps_offset = off if prev is None else 0.9 * prev + 0.1 * off
        off = getattr(self, "_kps_offset", None)
        return mp if off is None else (mp + off * iod).astype(np.float32)

    @property
    def swap_ms(self) -> float:
        """Average time of one swap-network run (shown as a hint in the UI)."""
        return self._net.ms

    def _run_net(self, job):
        """Background thread: the swap network itself (128x128 crop in -> 128x128 face out).

        job = (crop, landmarks in that crop or None); the landmarks travel with the result
        so the face can be moved to where the landmarks are by the time it is pasted.
        """
        crop128, crop_pts = job if isinstance(job, tuple) else (job, None)
        latent = self._latent
        if latent is None:
            raise RuntimeError("no reference identity")     # worker drops the job
        blob = cv2.dnn.blobFromImage(crop128, 1.0 / 255.0, (128, 128), (0, 0, 0), swapRB=True)
        names = self.swapper.input_names
        pred = self.swapper.session.run(self.swapper.output_names,
                                        {names[0]: blob, names[1]: latent})[0]
        fake = np.clip(255 * pred[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)[:, :, ::-1]
        return fake, crop_pts

    def _catch_up(self, fake, then_pts, now_pts):
        """Move a face made from an earlier frame to where the landmarks are now (meshwarp.py).
        Fixes the ~4 px slide of the async swap during a head turn (measured)."""
        if then_pts is None or now_pts is None:
            return fake
        if float(np.abs(now_pts - then_pts).max()) < 0.3:     # nothing moved: skip the work
            return fake
        if self._warp is None:
            frontal = project_face(0, 0, 0)
            M0 = similarity_transform(mediapipe_keypoints(frontal), _TEMPLATE_128)
            self._warp = MeshWarp(cv2.transform(frontal[WARP_POINTS][None], M0)[0], 128)
        return self._warp.warp(fake, then_pts, now_pts)

    def _is_new_target(self, kps) -> bool:
        """Did the face jump so far / change size so much since last frame that it is
        probably a different person? Then the last swapped face must not be pasted on them.
        Adapted from Deep-Live-Cam (AsyncLiveSwapper._is_new_target)."""
        centre = kps[:2].mean(axis=0)
        dist = float(np.linalg.norm(kps[0] - kps[1]))
        prev, self._last_eyes = self._last_eyes, (centre, dist)
        if prev is None or prev[1] <= 0 or dist <= 0:
            return False
        scale = dist / prev[1]
        return (float(np.linalg.norm(centre - prev[0])) > MAX_TARGET_JUMP * prev[1]
                or not 1 / MAX_TARGET_SCALE <= scale <= MAX_TARGET_SCALE)

    def render(self, frame, mp_pts=None, strength=1.0, enhancer=None, enh_blend=0.8, quality=None):
        """Swap the face in `frame`. Returns (output, swapped_this_frame: bool).

        enhancer: an AsyncEnhancer (or None for no enhancement); enh_blend 0..1 = how much
        of its detail to add (the UI's 0-100 slider).
        """
        if quality in QUALITIES:
            self.quality = quality
        if self._latent is None:
            return frame, False
        t_start = time.perf_counter()
        pose = estimate_pose(mp_pts, frame.shape) if mp_pts is not None else None
        self.debug = {"pose": pose}
        kps = self._keypoints(frame, mp_pts)
        now = time.monotonic()
        use_enh = enhancer is not None and enh_blend > 0
        size = CROP if use_enh else FAST_CROP

        if kps is None:
            # Face lost. Keep the last swapped face for a moment, so a face that is only
            # missed for a frame or two comes back already swapped; after that, drop it.
            self._last_eyes = None
            if self._lost_at is None:
                self._lost_at = now
            elif now - self._lost_at > FACE_LOSS_GRACE:
                self._net.reset()
            # Tracking dropped for 1-3 frames: hold the last good alignment while fading out,
            # instead of the face vanishing in one frame.
            held = getattr(self, "_held", None)
            self._held_frames = getattr(self, "_held_frames", 0) + 1
            if held is None or self._held_frames > HOLD_FRAMES or held["size"] != size:
                self._alpha = 0.0
                return frame, False
            M128, Mc, mp_pts = held["M128"], held["Mc"], held["pts"]
            self._alpha = round(max(0.0, getattr(self, "_alpha", 0.0) - FADE_STEP), 4)
            submit = False
        else:
            self._lost_at = None
            self._held_frames = 0
            if self._is_new_target(kps):
                self._net.reset()
                self._prev_face = None
                self._alpha = 0.0                      # a new face fades in, it never pops in
            # frame -> inswapper's 128 crop, and frame -> aligned face crop; each smoothed over time
            M128 = self._M128_filter(similarity_transform(kps, _TEMPLATE_128), now, 128)
            Mc = self._Mc_filter(similarity_transform(kps, FFHQ_512 * (size / CROP)), now, size)
            self._held = {"M128": M128, "Mc": Mc, "pts": mp_pts, "size": size}
            ok = self._pose_ok(pose)
            step = FADE_STEP if ok else -FADE_STEP
            self._alpha = round(float(np.clip(getattr(self, "_alpha", 0.0) + step, 0.0, 1.0)), 4)
            submit = ok                                # a turned-away face makes a broken swap:
                                                       # keep pasting the last good one while fading
        self.debug.update(M=Mc * (CROP / size), kps=kps, alpha=self._alpha)
        if self._alpha <= 0.0:
            return frame, False
        # Hand this frame's face to the swap thread and use the newest face it has finished.
        # Because the 128 crop is always lined up the same way (eyes, nose, mouth at fixed
        # spots), a face swapped one frame ago still fits the head where it is NOW.
        now_pts = (cv2.transform(mp_pts[WARP_POINTS][None].astype(np.float32), M128)[0]
                   if mp_pts is not None else None)
        if submit:
            self._net.submit((cv2.warpAffine(frame, M128, (128, 128), borderValue=0.0), now_pts))
        result = self._net.latest(wait=FIRST_RESULT_WAIT if submit else 0.0)
        if result is None:                    # model still busy with its very first face
            return frame, False
        out = result[1]
        fake, then_pts = out if isinstance(out, tuple) else (out, None)
        fake = self._catch_up(fake, then_pts, now_pts)
        face, live, mask = self._lift(frame, fake, M128, Mc, mp_pts, size)
        if self.crude:
            use_enh = False                   # crude: no enhancer, no smoothing over time
        else:
            face = self._temporal_smooth(face)
        # Below ~10 fps, add the enhancer's detail only on every 2nd frame (the frames in
        # between still get the swap, colour match and blend; the detail is ~ unchanged).
        self._frame_no = getattr(self, "_frame_no", 0) + 1
        slow = getattr(self, "frame_ms", 0.0) > 1000.0 / SLOW_FPS
        if use_enh and (not slow or self._frame_no % 2 == 0):
            face = self._add_enhancer_detail(face, enhancer, enh_blend)
        out = self._paste(frame, face, mask, Mc, strength * self._alpha)
        ms = (time.perf_counter() - t_start) * 1000
        self.frame_ms = ms if getattr(self, "frame_ms", 0.0) == 0 else 0.9 * self.frame_ms + 0.1 * ms
        self.debug["slow"] = slow
        return out, True

    @property
    def crude(self) -> bool:
        return getattr(self, "quality", "high") == "crude"

    def _pose_ok(self, pose) -> bool:
        """Is the head turned little enough (and the detector sure enough) for a good swap?
        Hysteresis: once faded out, the head must come back 5 degrees further before the
        swap fades back in, so it does not flicker on and off right at the limit."""
        margin = 0.0 if getattr(self, "_alpha", 0.0) > 0 else POSE_HYSTERESIS
        if pose is not None and (abs(pose.yaw) > YAW_LIMIT - margin or abs(pose.pitch) > PITCH_LIMIT - margin):
            return False
        score = getattr(self, "_det_score", None)
        return score is None or score >= MIN_DET_SCORE

    # -- step A: everything in one aligned 512 x 512 crop ------------------------------
    def _lift(self, frame, fake128, M128, M512, mp_pts, size=CROP):
        """Return (swapped face, live face, face mask), all in the aligned face crop.

        The 128 px swap result is scaled up into the 512 crop (A = 512-crop <- frame <-
        128-crop). Outside the area the swap covers, the crop shows the live frame.
        """
        k = size / CROP                       # kernel sizes below are tuned for 512 px
        A = (_to3x3(M512) @ np.linalg.inv(_to3x3(M128)))[:2].astype(np.float32)
        live = cv2.warpAffine(frame, M512, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        up = cv2.warpAffine(fake128, A, (size, size), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
        # Where the swap network's output may be used: its 128 crop, as a soft ellipse
        # (cached, already feathered, so it only needs warping: no per-frame blur).
        cover = cv2.warpAffine(soft_ellipse_128(), A, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
        c = (cover.astype(np.float32) / 255.0)[..., None]
        face = (up * c + live * (1 - c)).astype(np.uint8)
        mask = face_mask(mp_pts, M512, cover, size, (getattr(self, "debug", None) or {}).get("pose"))
        if self.crude:
            # crude fake: a hard cut-out edge and the network's own colours, nothing else
            mask = cv2.GaussianBlur(np.where(mask > 128, 255, 0).astype(np.uint8), (0, 0), 1.0)
            return face, live, mask
        face = self._match_colour(face, live, mask)
        if mp_pts is not None:
            mm = mouth_mask_512(mp_pts, M512, size)[..., None]
            if mm.max() > 0:      # real teeth/tongue inside the swapped lips
                face = (face * (1 - mm) + live * mm).astype(np.uint8)
        return face, live, mask

    # -- step A2: skin tone + light direction ---------------------------------------------
    def _match_colour(self, face, live, mask):
        """Make the swapped face's skin tone and lighting match the live face.

        1. LAB mean/spread (Reinhard et al. 2001) inside the face, so skin tone and contrast
           match the real camera image. The statistics are averaged over recent frames,
           so the colour does not pulse when the mask changes a little.
        2. Low-frequency lighting match (engine.match_lighting): light from the left
           stays light from the left.
        """
        size = face.shape[0]
        q = max(32, size // 4)                # statistics from a 1/4-size copy: same numbers, 16x cheaper
        core = cv2.resize(mask, (q, q), interpolation=cv2.INTER_AREA) > 200
        if core.sum() < 30:
            return face
        if COLOUR_MODE == "hist":
            # Histogram variant; the look-up table is averaged over frames like the statistics
            # below, so the colour does not pulse.
            lut = hist_match_lab(face, live, core, q)
            prev = getattr(self, "_lut_ema", None)
            self._lut_ema = lut if prev is None or prev.shape != lut.shape else 0.7 * prev + 0.3 * lut
            face = apply_lut_lab(face, self._lut_ema)
            return match_lighting(face, live, mask, fw=270.0 * size / CROP, strength=0.5)
        mf, sf = lab_stats(cv2.resize(face, (q, q), interpolation=cv2.INTER_AREA), core)
        ml, sl = lab_stats(cv2.resize(live, (q, q), interpolation=cv2.INTER_AREA), core)
        cur = np.stack([mf, sf, ml, sl])
        prev = getattr(self, "_colour_ema", None)
        self._colour_ema = cur if prev is None else 0.7 * prev + 0.3 * cur
        mf, sf, ml, sl = self._colour_ema
        gain = np.clip(sl / sf, 0.8, 1.25)
        lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab = (lab - mf) * gain + ml
        face = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        return match_lighting(face, live, mask, fw=270.0 * size / CROP, strength=0.5)

    # -- step A3: less flicker ---------------------------------------------------------------
    def _temporal_smooth(self, face):
        """Average with the previous frame's face where nothing moved.

        The swap network redraws skin texture from scratch every frame, so fine detail
        "boils" slightly even when you hold still. In the aligned crop the face does not
        move, so we can average this frame with the last one, but ONLY where they look
        alike; a moving mouth or blink is left alone (no ghosting).
        """
        prev = getattr(self, "_prev_face", None)
        self._prev_face = face
        if prev is None or prev.shape != face.shape:
            return face
        g1 = cv2.GaussianBlur(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
        g0 = cv2.GaussianBlur(cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
        same = np.clip(1.0 - np.abs(g1 - g0) / TEMPORAL_CHANGE_LIMIT, 0, 1)
        k = (TEMPORAL_KEEP * cv2.GaussianBlur(same, (0, 0), 3))[..., None]
        out = (face * (1 - k) + prev * k).astype(np.uint8)
        self._prev_face = out                 # recursive: steadier over several frames
        return out

    # -- step B: enhancer detail ----------------------------------------------------------
    def _add_enhancer_detail(self, face, enhancer, blend):
        """Add the latest enhancer detail where the face has not changed since it was enhanced.

        detail = enhanced - its input. Where today's face differs from that input (mouth
        moved, blink), the old detail would draw ghost teeth/eyelids, so it fades out there.
        """
        now = time.monotonic()
        # Wait ~1.5x the enhancer's own run time between jobs (at least ENHANCE_MIN_INTERVAL):
        # GFPGAN (~130 ms) refreshes ~5x a second, CodeFormer (~240 ms) ~3x.
        interval = max(ENHANCE_MIN_INTERVAL, 1.5 * float(getattr(enhancer, "ms", 0.0) or 0.0) / 1000)
        if now - getattr(self, "_last_submit", 0.0) >= interval:
            enhancer.submit(face)             # worker takes the newest face when it is free
            self._last_submit = now
        res = enhancer.latest()
        if res is None or res[0].shape != face.shape:
            return face
        inp, enhanced, _ = res
        f = face.astype(np.float32)
        detail = enhanced.astype(np.float32) - inp.astype(np.float32)
        g_now = cv2.GaussianBlur(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)
        g_then = cv2.GaussianBlur(cv2.cvtColor(inp, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)
        change = cv2.GaussianBlur(np.abs(g_now - g_then), (0, 0), 6)
        keep = np.clip(1.0 - change / DETAIL_CHANGE_LIMIT, 0, 1)[..., None]
        return np.clip(f + float(blend) * keep * detail, 0, 255).astype(np.uint8)

    # -- step C: back into the video frame ------------------------------------------------
    def _paste(self, frame, face, mask, M512, strength):
        """Inverse-warp the face crop back into the frame through the feathered mask.

        The crop is usually ~3x bigger than the face on screen. Shrinking it with a proper
        area filter BEFORE warping avoids aliasing, which would otherwise shimmer.
        """
        h, w = frame.shape[:2]
        scale = float(np.sqrt(abs(np.linalg.det(M512[:, :2]))))     # crop px per frame px
        M = M512.copy()
        crop = face.shape[0]
        if scale > 1.3:
            size = max(16, int(round(crop / scale)))
            k = size / crop
            face = cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
            M = (M * k).astype(np.float32)
        IM = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(face, IM, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = cv2.warpAffine(mask, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        if hasattr(self, "debug"):
            self.debug["mask_frame"] = m             # for the debug overlay and the diagnosis tool
        a = m.astype(np.float32) / 255.0 * float(np.clip(strength, 0, 1))
        if self.crude:                                # plain alpha paste, no grain, no multi-band seam
            out = (frame * (1 - a[..., None]) + back * a[..., None]).astype(np.uint8)
            return out if np.count_nonzero(m) >= 50 else frame
        back = match_grain(back, frame, m)            # upscaled faces are too clean
        ys, xs = np.nonzero(m)
        if len(xs) < 50:
            return frame
        # Blend only the box around the face (fast), padded and rounded to a multiple
        # of 16 so the pyramid's halving steps divide evenly.
        pad = 16
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(w, xs.max() + pad), min(h, ys.max() + pad)
        x1 = min(w, x0 + ((x1 - x0 + 15) // 16) * 16); y1 = min(h, y0 + ((y1 - y0 + 15) // 16) * 16)
        out = frame.copy()
        roi = pyramid_blend(frame[y0:y1, x0:x1].astype(np.float32), back[y0:y1, x0:x1].astype(np.float32),
                            a[y0:y1, x0:x1])
        out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
        return out


class HQManager:
    """Loads HQSwapper in the background (it takes several seconds) and reports its state.

    States: "off" (never asked for), "loading", "ready", "unavailable" (with a reason).
    While it loads, frames keep using the Fast swap so the video never freezes.
    """

    def __init__(self, factory=HQSwapper, enh_factory=None):
        self._factory = factory
        self._lock = threading.Lock()
        self.state, self.reason, self.swapper = "off", None, None
        self._source_ref = None              # which Reference the identity was computed from
        self.source_error = None             # e.g. "no face found in the reference photo"
        self._enh_factory = enh_factory
        self.enh_kind = None                 # which enhancer the UI asked for last
        self._enh = {}                       # kind -> {"state", "reason", "enhancer"}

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

    # The UI picks GFPGAN or CodeFormer; each loads once, on first use, in the background.
    @property
    def enh_state(self):
        return self._enh.get(self.enh_kind, {}).get("state", "off")

    @property
    def enh_reason(self):
        return self._enh.get(self.enh_kind, {}).get("reason")

    @property
    def enhancer(self):
        return self._enh.get(self.enh_kind, {}).get("enhancer")

    def ensure_enhancer(self, kind=None):
        """Start loading enhancer `kind` (once). Missing model -> clear message, no crash."""
        kind = kind if kind in ENHANCER_KINDS else DEFAULT_ENHANCER
        with self._lock:
            self.enh_kind = kind
            if kind in self._enh:
                return
            if self._enh_factory is None and find_enhancer(kind) is None:
                self._enh[kind] = {"state": "unavailable", "reason": enhancer_missing_message(kind)}
                return
            self._enh[kind] = {"state": "loading", "reason": None}
        threading.Thread(target=self._load_enhancer, args=(kind,), daemon=True).start()

    def _load_enhancer(self, kind):
        try:
            make = self._enh_factory or (lambda: AsyncEnhancer(FaceEnhancer(kind=kind)))
            enh = make()
            with self._lock:
                self._enh[kind] = {"state": "ready", "reason": None, "enhancer": enh}
        except Exception as e:
            reason = str(e) if isinstance(e, EnhancerUnavailable) else f"Enhancer failed to load: {e}"
            with self._lock:
                self._enh[kind] = {"state": "unavailable", "reason": reason}

    def _all_enhancers(self):
        return [v["enhancer"] for v in self._enh.values() if v.get("enhancer") is not None]

    def status(self) -> dict:
        enh = self.enhancer
        return {"state": self.state, "reason": self.reason,
                "providers": getattr(self.swapper, "providers", None),
                "model": getattr(self.swapper, "model_name", None),
                "swap_ms": round(float(getattr(self.swapper, "swap_ms", 0.0) or 0.0)),
                "enhancer": {"kind": self.enh_kind, "state": self.enh_state, "reason": self.enh_reason,
                             "model": getattr(getattr(enh, "enhancer", None), "name", None),
                             "ms": round(getattr(enh, "ms", 0.0))}}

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
            for e in self._all_enhancers():
                e.reset()
            ok = sw.set_source(reference.image)
            self.source_error = None if ok else "HQ could not find a face in the reference photo"
        return sw.has_source

    def forget(self):
        """Drop the identity fingerprint (Remove reference / Next visitor)."""
        if self.swapper is not None:
            self.swapper.clear_source()
        for e in self._all_enhancers():
            e.reset()                        # their last face crop belongs to the old visitor
        self._source_ref = None
        self.source_error = None
