# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Simple image modifications that anyone could apply to a deepfake before re-posting it.

Author: Victoria Yefymenko -- ENGL 119 Section 003

Each attack takes (image, face_box) and returns (image, face_box): the box is moved along
with geometric edits (resize, crop), so the detector still looks at the face.
`apply(img, box, settings)` runs several in a fixed order. All in memory; nothing is saved.

The "lowest-bit edit" mirrors Carlini & Farid (2020): change each face pixel by at most
1/255 (flip its lowest bit in a fine checkerboard). Invisible, yet it targets exactly what a
detector measures.
"""
from __future__ import annotations

import cv2
import numpy as np

# Default strength of each attack when it is switched on (the page can change them).
DEFAULTS = {
    "jpeg": 40,          # JPEG quality (lower = more compression)
    "resize": 0.5,       # scale down, then back up
    "blur": 1.2,         # Gaussian blur sigma (px)
    "noise": 4.0,        # Gaussian noise std (brightness levels)
    "gamma": 1.15,       # brightness curve
    "colour": 6.0,       # shift of the blue/red balance (levels)
    "crop": 0.08,        # cut this share off each edge (8 %: measured to break a 10-bit hash match)
    "reencode": 3,       # JPEG re-save this many times (quality 85), like re-posting
    "lsb": 1,            # lowest-bit edit (Carlini & Farid style)
}

ORDER = ["crop", "resize", "blur", "gamma", "colour", "noise", "lsb", "jpeg", "reencode"]

LABELS = {
    "jpeg": "JPEG compression", "resize": "resize down and up", "blur": "slight blur",
    "noise": "a little noise", "gamma": "brightness (gamma) change", "colour": "small colour shift",
    "crop": "small crop", "reencode": "re-saved several times", "lsb": "lowest-bit edit",
}


def jpeg(img, box, q):
    q = int(np.clip(q, 5, 100))
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR), box


def resize(img, box, s):
    """Scale down by s and back up to the original size (detail is lost, size is not)."""
    s = float(np.clip(s, 0.2, 1.0))
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), box


def blur(img, box, sigma):
    return (cv2.GaussianBlur(img, (0, 0), float(sigma)) if sigma > 0 else img), box


def noise(img, box, std):
    rng = np.random.default_rng(0)                        # fixed seed: same result every run
    n = rng.normal(0, float(std), img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8), box


def gamma(img, box, g):
    lut = np.clip(255 * (np.arange(256) / 255) ** (1 / float(g)), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut), box


def colour(img, box, shift):
    out = img.astype(np.float32)
    out[..., 0] += shift                                   # a touch more blue ...
    out[..., 2] -= shift                                   # ... and less red
    return np.clip(out, 0, 255).astype(np.uint8), box


def crop(img, box, frac):
    """Cut `frac` off every edge (then the image is simply smaller, as on a re-post)."""
    h, w = img.shape[:2]
    dx, dy = int(round(w * frac)), int(round(h * frac))
    if dx == 0 and dy == 0:
        return img, box
    out = img[dy:h - dy, dx:w - dx].copy()
    x0, y0, x1, y1 = box
    return out, (x0 - dx, y0 - dy, x1 - dx, y1 - dy)


def reencode(img, box, n):
    for _ in range(int(np.clip(n, 1, 20))):
        img, box = jpeg(img, box, 85)
    return img, box


def lsb(img, box, on=1):
    """Flip the lowest bit of the face's pixels in a checkerboard: each changes by 1/255."""
    if not on:
        return img, box
    out = img.copy()
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pattern = ((xx + yy) % 2).astype(np.uint8)[..., None]
    out[y0:y1, x0:x1] ^= pattern                           # XOR with 1 = flip the lowest bit
    return out, box


FUNCS = {"jpeg": jpeg, "resize": resize, "blur": blur, "noise": noise, "gamma": gamma,
         "colour": colour, "crop": crop, "reencode": reencode, "lsb": lsb}


def apply(img, box, settings: dict):
    """Apply every attack named in `settings` ({name: strength}) in ORDER. Unknown names
    are ignored; strengths are clamped inside each attack."""
    for name in ORDER:
        if name in settings and settings[name] not in (None, False):
            img, box = FUNCS[name](img, box, settings[name])
    return img, box


# The Lab's single "attack budget" slider (0 = no attack, 1 = the strongest edit here).
# Each attack's strength grows with the budget; all of them stay ordinary, everyday edits.
BUDGET = {
    "jpeg": lambda b: 95 - 80 * b,          # quality 95 -> 15
    "resize": lambda b: 1 - 0.7 * b,        # 100 % -> 30 % and back
    "crop": lambda b: 0.15 * b,             # 0 -> 15 % off each edge
    "blur": lambda b: 2.5 * b,              # sigma 0 -> 2.5 px
    "noise": lambda b: 15 * b,              # 0 -> 15 brightness levels
    "gamma": lambda b: 1 + 0.5 * b,         # 1.0 -> 1.5
    "colour": lambda b: 20 * b,             # 0 -> 20 levels of colour cast
    "lsb": lambda b: 1,                     # on/off: it is always at most 1/255
    "reencode": lambda b: round(1 + 9 * b), # 1 -> 10 re-saves
}


def budget_settings(budget: float, enabled) -> dict:
    """{attack: strength} for the chosen attacks at this budget (0..1). Budget 0 = no attack."""
    b = float(np.clip(budget, 0.0, 1.0))
    if b <= 0:
        return {}
    return {n: BUDGET[n](b) for n in ORDER if n in set(enabled or ())}


def describe(settings: dict) -> str:
    names = [LABELS[n] for n in ORDER if n in settings and settings[n] not in (None, False)]
    return ", ".join(names) if names else "no attack"
