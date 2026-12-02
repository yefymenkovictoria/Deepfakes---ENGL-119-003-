"""Deepfake engine: expression forge, face swap, realism post-processing.

Author: Victoria Yefymenko

Classical computer-vision pipeline (no neural generator), so it runs live on a laptop CPU:

  landmarks -> displace points (expression/shape) -> piecewise-affine warp of the
  triangulated mesh -> colour match -> feathered mask -> Poisson (seamless) blend
  -> grain/sharpness match.

Report link: the fakes here are deliberately "good enough to fool a glance, imperfect
under analysis". The detection literature (Ciftci et al.; Carlini & Farid) measures how
safeguards fare against fakes like these, so every stage below is a knob we can later
turn to test a safeguard (e.g. blend strength, grain, warp amount).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TRIANGLES = np.load(Path(__file__).resolve().parent / "triangles.npy")

# MediaPipe 468-point mesh landmark groups
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
MOUTH_L, MOUTH_R = 61, 291
LIP_UP, LIP_DN = 13, 14
BROW_L = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
BROW_R = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
EYE_L = [33, 160, 158, 133, 153, 144]
EYE_R = [362, 385, 387, 263, 373, 380]
CHIN, CHEEK_L, CHEEK_R = 152, 234, 454
JAW_L = [172, 136, 150, 149, 176, 148]
JAW_R = [397, 365, 379, 378, 400, 377]
NOSE_TIP, NOSE_L, NOSE_R = 1, 129, 358


@dataclass
class Params:
    """User-facing controls (all roughly -1..1; 0 = unchanged)."""
    mode: str = "forge"          # "forge" | "swap"
    smile: float = 0.0
    brow: float = 0.0
    eyes: float = 0.0
    jaw: float = 0.0             # + slimmer jaw, - heavier jaw
    nose: float = 0.0            # + narrower nose
    lips: float = 0.0            # + fuller lips
    smooth: float = 0.35         # skin smoothing 0..1
    swap_strength: float = 1.0   # 0..1 blend of reference identity (swap mode)
    extras: dict = field(default_factory=dict)


# ---------------------------------------------------------------- geometry helpers
def face_frame(p):
    """Roll-aware axes and scale so effects stay correct when the head tilts."""
    x = p[CHEEK_R] - p[CHEEK_L]
    width = float(np.linalg.norm(x)) + 1e-6
    x = x / width
    y = np.array([-x[1], x[0]], dtype=np.float32)  # perpendicular, pointing down the face
    if np.dot(y, p[CHIN] - p[NOSE_TIP]) < 0:
        y = -y
    return x, y, width


def _push(pts, centers, vec, sigma):
    """Gaussian-weighted displacement: points near `centers` move by `vec`."""
    out = np.zeros_like(pts)
    for c in centers:
        d2 = np.sum((pts - c) ** 2, axis=1)
        out += np.exp(-d2 / (2 * sigma * sigma))[:, None] * vec
    return out


def edit_landmarks(p: np.ndarray, prm: Params) -> np.ndarray:
    """Return a displaced copy of landmarks implementing the requested expression/shape."""
    x, y, w = face_frame(p)
    d = np.zeros_like(p)
    s = 0.10 * w
    if prm.smile:
        for corner, side in ((MOUTH_L, -1), (MOUTH_R, 1)):
            d += _push(p, [p[corner]], prm.smile * (0.045 * w * side * x - 0.05 * w * y), s)
        # cheeks rise a little: the "Duchenne" tell that makes a smile look genuine
        d += _push(p, [p[CHEEK_L] + 0.12 * w * x + 0.18 * w * y, p[CHEEK_R] - 0.12 * w * x + 0.18 * w * y],
                   -prm.smile * 0.02 * w * y, 0.12 * w)
    if prm.brow:
        d += _push(p, p[BROW_L + BROW_R], -prm.brow * 0.035 * w * y, 0.08 * w)
    if prm.eyes:
        for ids in (EYE_L, EYE_R):
            c = p[ids].mean(0)
            for q in p[ids]:
                d += _push(p, [q], prm.eyes * 0.25 * (q - c), 0.03 * w)
    if prm.jaw:
        d += _push(p, p[JAW_L], prm.jaw * 0.03 * w * x, 0.10 * w)
        d += _push(p, p[JAW_R], -prm.jaw * 0.03 * w * x, 0.10 * w)
    if prm.nose:
        d += _push(p, [p[NOSE_L]], prm.nose * 0.015 * w * x, 0.05 * w)
        d += _push(p, [p[NOSE_R]], -prm.nose * 0.015 * w * x, 0.05 * w)
    if prm.lips:
        d += _push(p, [p[LIP_UP]], -prm.lips * 0.012 * w * y, 0.05 * w)
        d += _push(p, [p[LIP_DN]], prm.lips * 0.012 * w * y, 0.05 * w)
    return p + d


def piecewise_affine_warp(src_img, src_pts, dst_pts, out_shape, tris=TRIANGLES):
    """Warp src_img so src_pts land on dst_pts, triangle by triangle.

    Only triangles whose destination is inside the frame are processed, and each is
    warped inside its own tight bounding box -- this keeps it fast enough for live video.
    """
    h, w = out_shape[:2]
    out = np.zeros((h, w, 3), np.uint8)
    cover = np.zeros((h, w), np.uint8)
    for t in tris:
        s = src_pts[t].astype(np.float32)
        d = dst_pts[t].astype(np.float32)
        x, y, bw, bh = cv2.boundingRect(d)
        if bw < 1 or bh < 1 or x >= w or y >= h or x + bw <= 0 or y + bh <= 0:
            continue
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + bw, w), min(y + bh, h)
        if x1 <= x0 or y1 <= y0:
            continue
        m = cv2.getAffineTransform(s, d - np.array([x0, y0], np.float32))
        patch = cv2.warpAffine(src_img, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        tri_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round(d - np.array([x0, y0], np.float32)).astype(np.int32), 255)
        roi = out[y0:y1, x0:x1]
        roi[tri_mask > 0] = patch[tri_mask > 0]
        cover[y0:y1, x0:x1][tri_mask > 0] = 255
    return out, cover


def oval_mask(pts, shape, feather=0.04, erode=0.0):
    """Soft mask over the face oval; feather is a fraction of face width."""
    h, w = shape[:2]
    hull = cv2.convexHull(np.round(pts[FACE_OVAL]).astype(np.int32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    fw = np.linalg.norm(pts[CHEEK_R] - pts[CHEEK_L])
    if erode:
        k = max(1, int(erode * fw))
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    k = max(3, int(feather * fw) | 1)
    return cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0)


def color_transfer(src, ref, mask):
    """Match src's colour statistics to ref inside mask (Reinhard-style, in LAB)."""
    m = mask > 128
    if m.sum() < 50:
        return src
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        sm, ss = s[..., c][m].mean(), s[..., c][m].std() + 1e-6
        rm, rs = r[..., c][m].mean(), r[..., c][m].std() + 1e-6
        # limit the std gain so we do not amplify noise or create a posterised look
        gain = np.clip(rs / ss, 0.7, 1.4)
        s[..., c] = (s[..., c] - sm) * gain + rm
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def smooth_skin(img, mask, amount):
    """Edge-preserving skin smoothing limited to the face (hides warp texture seams)."""
    if amount <= 0.01:
        return img
    b = cv2.bilateralFilter(img, 7, 28 + 40 * amount, 5 + 5 * amount)
    a = (mask.astype(np.float32) / 255.0 * amount)[..., None]
    return np.clip(img * (1 - a) + b * a, 0, 255).astype(np.uint8)


def match_grain(face, target, mask):
    """Add the target frame's sensor noise level to the synthetic face.

    Real webcam frames carry noise; a perfectly clean patch is a classic detection tell.
    """
    m = mask > 128
    if m.sum() < 50:
        return face
    def hf(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 1.2)
    sig_t = hf(target)[m].std()
    sig_f = hf(face)[m].std()
    extra = np.sqrt(max(sig_t ** 2 - sig_f ** 2, 0.0))
    if extra < 0.3:
        return face
    noise = np.random.normal(0, extra, face.shape[:2]).astype(np.float32)[..., None]
    return np.clip(face.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def blend(base, fake, mask, seamless=True):
    """Composite `fake` onto `base` through a soft mask (Poisson clone when possible)."""
    hard = (mask > 200).astype(np.uint8) * 255
    ys, xs = np.nonzero(hard)
    if seamless and len(xs) > 100:
        center = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
        try:
            cloned = cv2.seamlessClone(fake, base, hard, center, cv2.NORMAL_CLONE)
            a = (mask.astype(np.float32) / 255.0)[..., None]
            return np.clip(base * (1 - a) + cloned * a, 0, 255).astype(np.uint8)
        except cv2.error:
            pass
    a = (mask.astype(np.float32) / 255.0)[..., None]
    return np.clip(base * (1 - a) + fake * a, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- main engine
class Reference:
    """A consenting person's face used for swap mode. Held in memory only."""

    def __init__(self, image, pts):
        self.image, self.pts = image, pts


class DeepfakeEngine:
    def __init__(self):
        self.reference: Reference | None = None

    def set_reference(self, ref: Reference | None):
        self.reference = ref

    def render(self, frame, pts, prm: Params):
        """Return the deepfaked frame for one video frame + its landmarks."""
        if pts is None:
            return frame
        if prm.mode == "swap" and self.reference is not None:
            return self._swap(frame, pts, prm)
        return self._forge(frame, pts, prm)

    # -- expression forge: warp the user's own face -------------------------------
    def _forge(self, frame, pts, prm):
        target = edit_landmarks(pts, prm)
        warped, cover = piecewise_affine_warp(frame, pts, target, frame.shape)
        mask = oval_mask(target, frame.shape, feather=0.05, erode=0.01)
        mask = cv2.bitwise_and(mask, cv2.GaussianBlur(cover, (5, 5), 0))
        fake = smooth_skin(warped, mask, prm.smooth)
        fake = match_grain(fake, frame, mask)
        # the warp may have moved the silhouette; clone from the warped face, not a paste
        return blend(frame, fake, mask, seamless=False)

    # -- face swap: reference identity driven by the live face ---------------------
    def _swap(self, frame, pts, prm):
        ref = self.reference
        target = edit_landmarks(pts, prm)
        warped, cover = piecewise_affine_warp(ref.image, ref.pts, target, frame.shape)
        mask = oval_mask(target, frame.shape, feather=0.05, erode=0.04)
        mask = cv2.bitwise_and(mask, cv2.GaussianBlur(cover, (5, 5), 0))
        warped = color_transfer(warped, frame, mask)
        warped = smooth_skin(warped, mask, prm.smooth)
        warped = match_grain(warped, frame, mask)
        strength = float(np.clip(prm.swap_strength, 0, 1))
        m = (mask.astype(np.float32) * strength).astype(np.uint8)
        return blend(frame, warped, m, seamless=True)
