# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deepfake engine: expression forge, face swap, realism post-processing.

Author: Victoria Yefymenko -- ENGL 119 Section 003

WHAT THIS FILE DOES
-------------------
It turns one webcam frame + the 468 face landmarks MediaPipe found in it into a
*synthetic* frame. It is a classical computer-vision pipeline (no neural network
generates pixels), so it runs live on a laptop CPU:

  landmarks -> move some points (smile, brows, ...) -> cut the face into ~900 small
  triangles and stretch each triangle to its new shape (a "piecewise-affine warp")
  -> match colour + lighting -> soft mask -> Poisson ("seamless") blend
  -> match the camera's grain/sharpness so the fake patch does not look too clean.

WHY IT MATTERS FOR THE REPORT
-----------------------------
The fakes are deliberately "good enough to fool a glance, imperfect under analysis".
That is the kind of fake the report's four safeguards have to catch, and the
detection papers we cite (Ciftci et al.; Carlini & Farid) measure exactly this.
Every realism step below is a knob that makes the fake harder to spot, which is
why a single safeguard is not enough.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- the face mesh
# MediaPipe's standard triangulation of its 468 landmarks (854 triangles).
# It has three HOLES: the two eye openings and the inside of the mouth.
TRIANGLES = np.load(Path(__file__).resolve().parent / "triangles.npy")

# Landmark index groups (MediaPipe numbering). "_L" = left side of the image
# when the camera is not mirrored; the edits are symmetric so mirroring is harmless.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]                                   # ordered loop round the face
MOUTH_L, MOUTH_R = 61, 291                                       # mouth corners
LIP_UP, LIP_DN = 13, 14                                          # inner lip centres
LIP_TOP = 0                                                      # top of upper lip (cupid's bow)
LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84,
              181, 91, 146]
BROW_L = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
BROW_R = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
EYE_L = [33, 160, 158, 133, 153, 144]                            # 6-point summary (kept for reuse)
EYE_R = [362, 385, 387, 263, 373, 380]
# Full 16-point eyelid contours: corner -> lower lid -> other corner -> upper lid.
EYE_L_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R_RING = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LOWER_LID_L = [7, 163, 144, 145, 153, 154, 155]
LOWER_LID_R = [249, 390, 373, 374, 380, 381, 382]
CHIN, CHEEK_L, CHEEK_R = 152, 234, 454
JAW_L = [172, 136, 150, 149, 176, 148]
JAW_R = [397, 365, 379, 378, 400, 377]
NOSE_TIP, NOSE_L, NOSE_R = 1, 129, 358

# The two corners of each hole, used to triangulate it neatly (see _fill_holes).
_HOLE_CORNERS = [(33, 133), (362, 263), (78, 308)]               # left eye, right eye, inner mouth


def _fill_holes(tris):
    """Return extra triangles that cover the eye and mouth holes.

    WHY: if the eyes/mouth are holes, they never get warped. Enlarge the eyes and the
    eyelids move but the iris stays the same size ("ghost lid"); smile and the lips move
    but the teeth stay put. Filling the holes lets the whole eye / mouth move together.

    HOW: the edges that belong to only ONE triangle are boundary edges. Those not on
    the outer face oval form three closed loops (the holes). Each loop is split at its
    two corners into an upper and a lower chain, and the chains are "zipped" together
    with triangles, like lacing a shoe. This gives well-shaped triangles (a simple fan
    from one corner would give long thin slivers that warp badly).
    """
    count = defaultdict(int)
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            count[(min(u, v), max(u, v))] += 1
    oval = set(FACE_OVAL)
    nbrs = defaultdict(list)
    for (u, v), k in count.items():
        if k == 1 and u not in oval and v not in oval:
            nbrs[u].append(v)
            nbrs[v].append(u)
    extra = []
    for a, b in _HOLE_CORNERS:
        if a not in nbrs or b not in nbrs:
            continue
        # walk round the loop starting at corner a
        loop, prev, cur = [a], None, a
        while True:
            nxt = [n for n in nbrs[cur] if n != prev]
            if not nxt or nxt[0] == a:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
        if b not in loop:
            continue
        ib = loop.index(b)
        c1 = loop[:ib + 1]                       # a ... b going one way round
        c2 = [a] + loop[ib:][::-1]               # a ... b going the other way round
        i = j = 0
        while i < len(c1) - 1 or j < len(c2) - 1:
            # advance along whichever chain is "behind" (by fraction of its length)
            fi = (i + 1) / (len(c1) - 1) if i < len(c1) - 1 else 2.0
            fj = (j + 1) / (len(c2) - 1) if j < len(c2) - 1 else 2.0
            if fi <= fj:
                extra.append((c1[i], c2[j], c1[i + 1]))
                i += 1
            else:
                extra.append((c1[i], c2[j], c2[j + 1]))
                j += 1
    # drop zero-size triangles (e.g. both chains share the corner point)
    extra = [t for t in extra if len(set(t)) == 3]
    return np.array(extra, np.int32).reshape(-1, 3)


HOLE_TRIANGLES = _fill_holes(TRIANGLES)
TRIANGLES_FILLED = np.concatenate([TRIANGLES, HOLE_TRIANGLES])   # whole face, no holes

# A ring of 36 extra points OUTSIDE the face oval, numbered 468..503. They never move.
# Triangles between the oval and this ring let the background around the face stretch
# too (like the "liquify" tool in photo editors): slim the jaw and the background fills
# in, instead of the old jawline showing outside the new one.
_N = len(FACE_OVAL)
RING_SCALE = 1.30
ANNULUS = np.array(
    [t for k in range(_N) for t in (
        (FACE_OVAL[k], FACE_OVAL[(k + 1) % _N], 468 + k),
        (FACE_OVAL[(k + 1) % _N], 468 + (k + 1) % _N, 468 + k))],
    np.int32)


@dataclass
class Params:
    """User-facing controls (all roughly -1..1; 0 = unchanged)."""
    mode: str = "forge"          # "forge" (edit your own face) | "swap" (someone else's face)
    smile: float = 0.0
    brow: float = 0.0
    eyes: float = 0.0
    jaw: float = 0.0             # + slimmer jaw, - heavier jaw
    nose: float = 0.0            # + narrower nose
    lips: float = 0.0            # + fuller lips
    smooth: float = 0.35         # skin smoothing 0..1
    swap_strength: float = 1.0   # 0..1 blend of reference identity (swap mode)
    extras: dict = field(default_factory=dict)

    def has_edits(self) -> bool:
        return any(abs(v) > 1e-3 for v in (self.smile, self.brow, self.eyes,
                                            self.jaw, self.nose, self.lips))


# ---------------------------------------------------------------- geometry helpers
def face_frame(p):
    """The face's own axes (x = across, y = down the face) and its width in pixels.

    WHY: "move the mouth corners up" must mean up *the face*, not up the screen,
    otherwise every effect breaks as soon as the head tilts. All edit sizes are a
    fraction of face width, so they look the same near or far from the camera.
    """
    x = p[CHEEK_R] - p[CHEEK_L]
    width = float(np.linalg.norm(x)) + 1e-6
    x = x / width
    y = np.array([-x[1], x[0]], dtype=np.float32)     # perpendicular to x
    if np.dot(y, p[CHIN] - p[NOSE_TIP]) < 0:           # make sure y points towards the chin
        y = -y
    return x, y, width


def _push(pts, centers, vec, sigma):
    """Move points near `centers` by `vec`, fading smoothly with distance (a Gaussian).

    With several centres we take the STRONGEST influence, not the sum, so a group of
    10 brow points moves by `vec` as one unit (summing would move it ~5x further than
    the slider says and tear the skin).
    """
    w = np.zeros(len(pts), np.float32)
    for c in centers:
        d2 = np.sum((pts - c) ** 2, axis=1)
        w = np.maximum(w, np.exp(-d2 / (2 * sigma * sigma)))
    return w[:, None] * np.asarray(vec, np.float32)


def _bulge(pts, center, radius, amount):
    """Magnifying-glass effect: scale points around `center`, fading to 0 at `radius`.

    Used for eye size. Moving whole regions smoothly (instead of single landmarks)
    keeps the eyelid outline a clean curve rather than a wavy one.
    """
    v = pts - center
    r = np.linalg.norm(v, axis=1) / radius
    f = np.clip(1 - r * r, 0, 1) ** 2                  # 1 in the middle, 0 at the edge
    return amount * v * f[:, None]


def edit_landmarks(p: np.ndarray, prm: Params) -> np.ndarray:
    """Return a moved copy of the 468 landmarks implementing the requested edits."""
    x, y, w = face_frame(p)
    d = np.zeros_like(p)
    if prm.smile:
        k = prm.smile
        # mouth corners go out and up (down for a frown)
        for corner, side in ((MOUTH_L, -1), (MOUTH_R, 1)):
            d += _push(p, [p[corner]], k * (0.035 * w * side * x - 0.045 * w * y), 0.07 * w)
        # the upper lip lifts a little, showing a bit more teeth
        d += _push(p, [p[LIP_TOP]], -k * 0.008 * w * y, 0.05 * w)
        # cheeks rise
        apples = [p[CHEEK_L] + 0.15 * w * x + 0.15 * w * y, p[CHEEK_R] - 0.15 * w * x + 0.15 * w * y]
        d += _push(p, apples, -k * 0.025 * w * y, 0.09 * w)
        if k > 0:
            # "Duchenne" smile: the lower eyelids rise and the eyes narrow slightly.
            # A smile WITHOUT this looks fake to people (a known human tell).
            d += _push(p, p[LOWER_LID_L + LOWER_LID_R], -k * 0.010 * w * y, 0.025 * w)
    if prm.brow:
        d += _push(p, p[BROW_L + BROW_R], -prm.brow * 0.040 * w * y, 0.06 * w)
    if prm.eyes:
        for ring in (EYE_L_RING, EYE_R_RING):
            c = p[ring].mean(0)
            eye_w = float(np.linalg.norm(p[ring[0]] - p[ring[8]]))    # corner to corner
            d += _bulge(p, c, 1.0 * eye_w, prm.eyes * 0.35)
    if prm.jaw:
        d += _push(p, p[JAW_L], prm.jaw * 0.045 * w * x, 0.08 * w)
        d += _push(p, p[JAW_R], -prm.jaw * 0.045 * w * x, 0.08 * w)
    if prm.nose:
        d += _push(p, [p[NOSE_L]], prm.nose * 0.015 * w * x, 0.05 * w)
        d += _push(p, [p[NOSE_R]], -prm.nose * 0.015 * w * x, 0.05 * w)
    if prm.lips:
        d += _push(p, [p[LIP_UP], p[LIP_TOP]], -prm.lips * 0.010 * w * y, 0.04 * w)
        d += _push(p, [p[LIP_DN], p[17]], prm.lips * 0.010 * w * y, 0.04 * w)
    return p + d


def outer_ring(p):
    """36 points 30% outside the face oval (the fixed outer edge of the 'liquify' zone)."""
    oval = p[FACE_OVAL]
    c = oval.mean(0)
    return (c + RING_SCALE * (oval - c)).astype(np.float32)


def _area2(t):
    """Twice the signed area of a triangle (sign = clockwise or anticlockwise)."""
    return (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[1, 1] - t[0, 1]) * (t[2, 0] - t[0, 0])


def piecewise_affine_warp(src_img, src_pts, dst_pts, out_shape, tris=TRIANGLES, cull=True):
    """Warp src_img so src_pts land on dst_pts, one triangle at a time.

    Each triangle gets its own affine (stretch/rotate/shift) transform. Only the tight
    box around each triangle is computed, which keeps this fast enough for live video.

    cull=True skips triangles that are flipped or squashed flat. When the head turns,
    triangles on the far cheek fold over (they are facing away from the camera); drawing
    them would smear the reference face over the nose. Skipping them = "back-face culling",
    the same trick 3-D games use.

    Returns the warped image and a 'cover' mask (255 where a triangle was drawn).
    """
    h, w = out_shape[:2]
    out = np.zeros((h, w, 3), np.uint8)
    cover = np.zeros((h, w), np.uint8)
    for t in tris:
        s = src_pts[t].astype(np.float32)
        d = dst_pts[t].astype(np.float32)
        if cull:
            a_s, a_d = _area2(s), _area2(d)
            if abs(a_s) < 0.5 or abs(a_d) < 0.5 or (a_s > 0) != (a_d > 0):
                continue
        x, y, bw, bh = cv2.boundingRect(d)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + bw, w), min(y + bh, h)
        if x1 <= x0 or y1 <= y0:
            continue                                     # triangle is off-screen
        m = cv2.getAffineTransform(s, d - np.array([x0, y0], np.float32))
        patch = cv2.warpAffine(src_img, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        tri_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round(d - np.array([x0, y0], np.float32)).astype(np.int32), 255)
        sel = tri_mask > 0
        out[y0:y1, x0:x1][sel] = patch[sel]
        cover[y0:y1, x0:x1][sel] = 255
    return out, cover


def _soft_poly_mask(points, shape, fw, erode=0.0, feather=0.04):
    """Filled convex shape -> optional shrink -> blurred edge (sizes = fractions of face width)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(points).astype(np.int32)), 255)
    if erode:
        k = max(1, int(erode * fw))
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    k = max(3, int(feather * fw) | 1)
    return cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0)


def oval_mask(pts, shape, feather=0.04, erode=0.0):
    """Soft mask over the face oval; feather/erode are fractions of face width."""
    fw = float(np.linalg.norm(pts[CHEEK_R] - pts[CHEEK_L]))
    return _soft_poly_mask(pts[FACE_OVAL], shape, fw, erode, feather)


def feature_mask(pts, shape):
    """Soft mask over eyes, brows and lips: the places skin smoothing must NOT blur.

    Real skin-smoothing filters keep eyes and lips sharp; a blurry iris or lip line is
    one of the first things people notice in a cheap fake.
    """
    h, w = shape[:2]
    fw = float(np.linalg.norm(pts[CHEEK_R] - pts[CHEEK_L]))
    m = np.zeros((h, w), np.uint8)
    for group in (EYE_L_RING, EYE_R_RING, LIPS_OUTER, BROW_L, BROW_R):
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts[group]).astype(np.int32)), 255)
    k = max(1, int(0.03 * fw))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return cv2.GaussianBlur(m, (0, 0), max(1.0, 0.02 * fw))


# ---------------------------------------------------------------- appearance matching
def color_transfer(src, ref, mask):
    """Match src's skin tone to ref inside mask (Reinhard et al. 2001, in LAB colour space).

    LAB separates brightness (L) from colour (A, B), so we can shift skin tone without
    making the image look washed out. We match the mean and spread of each channel.
    """
    m = mask > 128
    if m.sum() < 50:
        return src
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        sm, ss = s[..., c][m].mean(), s[..., c][m].std() + 1e-6
        rm, rs = r[..., c][m].mean(), r[..., c][m].std() + 1e-6
        # limit the contrast change so we do not amplify noise or posterise the skin
        gain = np.clip(rs / ss, 0.7, 1.4)
        s[..., c] = (s[..., c] - sm) * gain + rm
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def match_lighting(src, ref, mask, fw, strength=0.6):
    """Give the swapped face the same light direction as the live scene.

    Colour transfer only fixes the AVERAGE tone. If the room light comes from the left,
    the live face is brighter on the left, but the reference photo may be lit evenly,
    and that mismatch looks pasted-on. We take the very blurry brightness of both faces
    (shading only, no detail), and add the difference. Blurring only inside the mask
    ("normalised convolution") stops the background leaking into the face.
    """
    m = (mask > 128).astype(np.float32)
    if m.sum() < 50:
        return src
    h, w = src.shape[:2]
    # Shading is very smooth, so we can work at 1/4 size: 16x fewer pixels, same result.
    small = (max(1, w // 4), max(1, h // 4))
    ms = cv2.resize(m, small, interpolation=cv2.INTER_AREA)
    sigma = max(1.0, 0.15 * fw / 4)
    def low(img):
        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        Ls = cv2.resize(L, small, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(Ls * ms, (0, 0), sigma) / (cv2.GaussianBlur(ms, (0, 0), sigma) + 1e-3)
    diff = cv2.resize(low(ref) - low(src), (w, h), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] += strength * diff * m
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def smooth_skin(img, mask, amount, keep=None):
    """Edge-preserving skin smoothing inside `mask`, never over `keep` (eyes/brows/lips).

    It hides the faint triangle seams left by the warp. A bilateral filter blurs flat
    skin but stops at strong edges, so the jawline and nose stay sharp.
    """
    if amount <= 0.01:
        return img
    b = cv2.bilateralFilter(img, 7, 28 + 40 * amount, 5 + 5 * amount)
    a = mask.astype(np.float32) / 255.0 * amount
    if keep is not None:
        a *= 1.0 - keep.astype(np.float32) / 255.0
    a = a[..., None]
    return np.clip(img * (1 - a) + b * a, 0, 255).astype(np.uint8)


def match_grain(face, target, mask):
    """Make the fake face exactly as noisy and as sharp as the real camera frame.

    Real webcam frames carry sensor noise. A perfectly clean (or extra-sharp) patch is
    a classic detection tell, so: if the fake is too sharp we soften it a little, and
    if it is too clean we add the missing noise.
    """
    m = mask > 128
    if m.sum() < 50:
        return face
    def hf(im):                       # high-frequency part = detail + noise
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 1.2)
    sig_t = hf(target)[m].std()
    sig_f = hf(face)[m].std()
    if sig_f > 1.15 * sig_t and sig_t > 0:          # too sharp (e.g. a high-res reference photo)
        face = cv2.GaussianBlur(face, (0, 0), min(1.5, 0.6 * (sig_f / sig_t - 1)))
        sig_f = hf(face)[m].std()
    extra = np.sqrt(max(sig_t ** 2 - sig_f ** 2, 0.0))
    if extra < 0.3:
        return face
    noise = np.random.normal(0, extra, face.shape[:2]).astype(np.float32)[..., None]
    return np.clip(face.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def blend(base, fake, mask, seamless=True, alpha_scale=1.0):
    """Paste `fake` onto `base` through a soft mask.

    seamless=True uses Poisson blending (Perez et al. 2003, OpenCV seamlessClone): it
    keeps the fake's *detail* but takes its *brightness at the border* from the real
    frame, so there is no visible edge. alpha_scale (0..1) then fades the result in,
    which is how the "identity strength" slider works without switching blend method.
    """
    a = (mask.astype(np.float32) / 255.0 * float(np.clip(alpha_scale, 0, 1)))[..., None]
    hard = (mask > 200).astype(np.uint8) * 255
    ys, xs = np.nonzero(hard)
    src = fake
    if seamless and len(xs) > 100:
        center = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
        try:
            src = cv2.seamlessClone(fake, base, hard, center, cv2.NORMAL_CLONE)
        except cv2.error:
            src = fake                       # e.g. face touching the frame edge: plain blend
    return np.clip(base * (1 - a) + src * a, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- main engine
class Reference:
    """A consenting person's face used for swap mode. Held in memory only, never saved."""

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

    # -- shared: warp the live face (with the liquify ring) -----------------------
    def _reshape_live(self, frame, pts, target):
        """Warp the live frame so `pts` move to `target`, background ring included."""
        ring = outer_ring(pts)                                   # fixed: same in src and dst
        src = np.concatenate([pts, ring])
        dst = np.concatenate([target, ring])
        tris = np.concatenate([TRIANGLES_FILLED, ANNULUS])
        warped, cover = piecewise_affine_warp(frame, src, dst, frame.shape, tris)
        fw = float(np.linalg.norm(pts[CHEEK_R] - pts[CHEEK_L]))
        # fade out towards the fixed ring (where the warp is the identity anyway)
        mask = _soft_poly_mask(ring, frame.shape, fw, erode=0.06, feather=0.06)
        mask = cv2.bitwise_and(mask, cover)
        return blend(frame, warped, mask, seamless=False)

    # -- expression forge: warp the user's own face -------------------------------
    def _forge(self, frame, pts, prm):
        target = edit_landmarks(pts, prm)
        out = self._reshape_live(frame, pts, target) if prm.has_edits() else frame
        face = oval_mask(target, frame.shape, feather=0.05, erode=0.01)
        fake = smooth_skin(out, face, prm.smooth, keep=feature_mask(target, frame.shape))
        fake = match_grain(fake, frame, face)
        return blend(out, fake, face, seamless=False)

    # -- face swap: reference identity driven by the live face ---------------------
    def _swap(self, frame, pts, prm):
        ref = self.reference
        target = edit_landmarks(pts, prm)
        # Base = the live frame, reshaped too if any forge slider is set, so the live
        # eyes/mouth interior line up with the moved lids/lips.
        base = self._reshape_live(frame, pts, target) if prm.has_edits() else frame
        # Warp the reference face with the HOLED mesh: the eyes and mouth interior stay
        # live, so blinks, gaze, teeth and tongue are real. A still photo's closed mouth
        # stretched open looks far worse than real teeth inside the swapped lips.
        warped, cover = piecewise_affine_warp(ref.image, ref.pts, target, frame.shape, TRIANGLES)
        hole = cover == 0
        warped[hole] = base[hole]               # no black pixels for the soft edges to pick up
        fw = float(np.linalg.norm(target[CHEEK_R] - target[CHEEK_L]))
        mask = oval_mask(target, frame.shape, feather=0.05, erode=0.04)
        mask = cv2.bitwise_and(mask, cv2.GaussianBlur(cover, (5, 5), 0))
        warped = color_transfer(warped, base, mask)
        warped = match_lighting(warped, base, mask, fw)
        warped = smooth_skin(warped, mask, prm.smooth, keep=feature_mask(target, frame.shape))
        warped = match_grain(warped, base, mask)
        return blend(base, warped, mask, seamless=True, alpha_scale=prm.swap_strength)
