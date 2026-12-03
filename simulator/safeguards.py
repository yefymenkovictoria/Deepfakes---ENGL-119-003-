# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The report's four safeguards, as small, readable demo versions.

Author: Victoria Yefymenko -- ENGL 119 Section 003

The point of the demo: each safeguard works on a clean fake, and fails after simple
modifications (see attacks.py). Everything computed here is DEMO-MEASURED on this laptop;
the published figures below are what the literature reports, shown as cited labels only.

  detection   DemoDetector      "likely synthetic" score from sharpness / noise / flicker
  watermark   Watermark         invisible DWT-DCT mark (32 bits) embedded in every output frame
  hash        PerceptualHash    pHash + dHash against a blocklist of the clean fake frames
  literacy    (lab.py)          a quiz built from this session's own real and synthetic frames

Each safeguard plugs into the same interface: inspect(original, fake, **context) -> dict
with at least 'score' (float), 'works' (bool: did the safeguard catch the fake?) and 'detail'.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

# Published figures: cited labels only, NEVER mixed with demo-measured numbers.
PUBLISHED = {
    "detection": "Carlini & Farid (2020): detector AUC 0.95 -> 0.22 under a black-box attack, "
                 "and 0.0005 after flipping the lowest bit of each pixel.",
    "watermark": "Saberi et al. (2024): subtle watermarks AUROC 0.54-0.64 under attack; StegaStamp 0.97 "
                 "and TreeRing 0.98 until broken at 12/255 and 2/255 perturbations.",
    "hash": "Jain et al. (2022): over 99.9% of images evade perceptual hashing; false positives "
            "14.7-73.0% at the largest thresholds.",
    "literacy": "Kobis et al. (2021): untrained people judge deepfakes authentic despite warnings. "
                "Huang & Hu (2025): technique-specific training improved accuracy, for about one week.",
}


class Safeguard(ABC):
    name = "unnamed"

    @abstractmethod
    def inspect(self, original, fake, **context) -> dict:
        """Return {'score': float, 'works': bool, 'detail': str, ...} for one frame."""


def _box(box, shape, pad=0.0):
    """Clamp a face box (x0, y0, x1, y1), optionally grown by `pad` of its size."""
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return (int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(w, x1 + px)), int(min(h, y1 + py)))


def face_box(pts, shape):
    """Face box from the 468 landmarks (or the middle of the frame if there is no face)."""
    h, w = shape[:2]
    if pts is None:
        return (w // 4, h // 6, 3 * w // 4, 5 * h // 6)
    x0, y0 = np.min(pts, 0)
    x1, y1 = np.max(pts, 0)
    return _box((x0, y0, x1, y1), shape)


# ================================================================== a. detection
class DemoDetector(Safeguard):
    """A deliberately simple "demo detector" (NOT a production deepfake detector).

    It measures three things a face swap tends to change:
      1. sharpness of the face vs the area around it (log ratio of Laplacian variance):
         a swapped/enhanced face is usually smoother or sharper than the real scene;
      2. sensor noise inside the face vs at its edge (where the fake is blended in);
      3. (live only) flicker: how much fine detail in the face changes frame to frame,
         compared with the background.
    It is calibrated LIVE on this camera's REAL frames (running mean and spread of each
    feature), and reports how unusual the frame under test is: score = 1 / (1 + e^-(d - 2)),
    with d the distance from "real" in standard deviations. Fixed threshold 0.5.
    """
    name = "detection"
    THRESHOLD = 0.5

    def __init__(self, threshold=THRESHOLD):
        self.threshold = threshold                  # the Lab's defender slider moves this
        self.n = 0
        self.mean = np.zeros(3)
        self.var = np.full(3, 0.04)                 # sensible prior until calibrated

    @staticmethod
    def features(img, box, prev=None, prev_box=None):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        x0, y0, x1, y1 = _box(box, g.shape)
        X0, Y0, X1, Y1 = _box(box, g.shape, pad=0.35)
        lap = cv2.Laplacian(g, cv2.CV_32F)
        ring = np.zeros(g.shape, bool)
        ring[Y0:Y1, X0:X1] = True
        ring[y0:y1, x0:x1] = False
        face = lap[y0:y1, x0:x1]
        f1 = np.log((face.var() + 1e-3) / (lap[ring].var() + 1e-3)) if ring.any() and face.size else 0.0
        noise = np.abs(g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32))
        bw = max(2, (x1 - x0) // 8)
        inner = noise[y0 + bw:y1 - bw, x0 + bw:x1 - bw]
        band = noise[y0:y1, x0:x1].copy()
        band[bw:-bw, bw:-bw] = np.nan
        f2 = np.log((inner.mean() + 1e-3) / (np.nanmean(band) + 1e-3)) if inner.size else 0.0
        f3 = 0.0
        if prev is not None and prev.shape == img.shape:
            hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 2)
            gp = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
            d = np.abs(hp(g) - hp(gp))
            bg = d.copy()
            bg[Y0:Y1, X0:X1] = np.nan
            f3 = np.log((d[y0:y1, x0:x1].mean() + 1e-3) / (np.nanmean(bg) + 1e-3)) if np.isfinite(bg).any() else 0.0
        return np.array([f1, f2, f3], np.float64)

    def calibrate(self, real_img, box, prev=None):
        """Learn what REAL frames from this camera look like (running mean / variance)."""
        f = self.features(real_img, box, prev)
        self.n += 1
        a = max(1.0 / self.n, 0.05)
        d = f - self.mean
        self.mean = self.mean + a * d
        self.var = (1 - a) * self.var + a * d * d if self.n > 1 else self.var

    def score(self, img, box=None, prev=None) -> float:
        """How unusual this frame looks compared with the real frames seen so far (0..1)."""
        box = box or face_box(None, img.shape)
        f = self.features(img, box, prev)
        use = [0, 1, 2] if prev is not None else [0, 1]
        z = (f[use] - self.mean[use]) / np.sqrt(self.var[use] + 1e-4)
        d = float(np.sqrt(np.mean(z ** 2)) * np.sqrt(len(use) / 2))
        return float(1 / (1 + np.exp(-(d - 2.0))))

    def inspect(self, original, fake, box=None, prev=None, **context) -> dict:
        score = self.score(fake, box, prev)
        works = score >= self.threshold
        return {"score": round(score, 3), "works": works,
                "detail": f"likely synthetic {100 * score:.0f}% ({'flagged' if works else 'not flagged'})"}


# ================================================================== b. watermark
PAYLOAD_TEXT = "ENGL"                                           # 4 letters = 32 bits
PAYLOAD = np.unpackbits(np.frombuffer(PAYLOAD_TEXT.encode(), np.uint8)).astype(np.uint8)


def _dct_matrix(n=8):
    k = np.arange(n)
    D = np.sqrt(2 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    D[0] /= np.sqrt(2)
    return D.astype(np.float32)


_D = _dct_matrix()


def _haar(y):
    """One level of the Haar wavelet transform (the "DWT" in DWT-DCT): four half-size bands."""
    a, b, c, d = y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2]
    return (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2


def _ihaar(ll, lh, hl, hh):
    y = np.empty((ll.shape[0] * 2, ll.shape[1] * 2), np.float32)
    y[0::2, 0::2] = (ll + lh + hl + hh) / 2
    y[0::2, 1::2] = (ll - lh + hl - hh) / 2
    y[1::2, 0::2] = (ll + lh - hl - hh) / 2
    y[1::2, 1::2] = (ll - lh - hl + hh) / 2
    return y


class Watermark(Safeguard):
    """Invisible DWT-DCT watermark: the 32 bits of "ENGL", repeated all over the frame.

    Embed: brightness -> Haar wavelet -> the low-frequency band, cut into 8x8 blocks -> DCT of
    each block -> two mid-frequency coefficients nudged onto a grid (quantisation index
    modulation): even grid steps mean bit 0, odd-and-a-half mean bit 1. Changes are under
    ~1 brightness level per pixel: invisible.
    Recover: same steps, read which grid each coefficient is closest to, majority vote per
    bit over all blocks. Bit accuracy 1.0 = perfect; 0.5 = coin toss (the mark is gone).
    Geometric edits (crop) shift the 8x8 grid, which is why watermarks break so easily.
    """
    name = "watermark"
    STEP = 28.0                       # grid size: bigger = more robust, but more visible
    COEFFS = ((2, 3), (3, 2))         # mid-frequency: survives JPEG better than fine detail
    RECOVERED_AT = 0.9                # >= 90 % of the 32 bits right counts as "recovered"

    STEPS = (8.0, 60.0)               # the Lab's strength slider runs between these

    def __init__(self, step=STEP):
        self.step = float(step)

    def _blocks(self, ll):
        h, w = (ll.shape[0] // 8) * 8, (ll.shape[1] // 8) * 8
        B = ll[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
        return B, h, w

    def embed(self, img, step=None):
        step = float(step or self.step)
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y = ycc[..., 0]
        H, W = (y.shape[0] // 2) * 2, (y.shape[1] // 2) * 2
        ll, lh, hl, hh = _haar(y[:H, :W])
        B, h, w = self._blocks(ll)
        C = _D @ B @ _D.T
        bits = PAYLOAD[np.arange(len(C)) % len(PAYLOAD)]
        offset = np.where(bits == 1, step / 2, 0.0)
        for (i, j) in self.COEFFS:
            c = C[:, i, j]
            C[:, i, j] = np.round((c - offset) / step) * step + offset
        B2 = _D.T @ C @ _D
        ll[:h, :w] = B2.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
        y[:H, :W] = _ihaar(ll, lh, hl, hh)
        ycc[..., 0] = y
        return cv2.cvtColor(np.clip(np.round(ycc), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)

    def read(self, img, expected_shape=None, step=None):
        """Recovered 32 bits and the bit accuracy. A resized image is first scaled back to
        the size the mark was embedded at (an extractor would know the standard size)."""
        step = float(step or self.step)
        if expected_shape is not None and img.shape[:2] != tuple(expected_shape[:2]):
            img = cv2.resize(img, (expected_shape[1], expected_shape[0]), interpolation=cv2.INTER_LINEAR)
        y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)[..., 0]
        H, W = (y.shape[0] // 2) * 2, (y.shape[1] // 2) * 2
        ll = _haar(y[:H, :W])[0]
        B, _, _ = self._blocks(ll)
        if len(B) == 0:
            return np.zeros(32, np.uint8), 0.5
        C = _D @ B @ _D.T
        votes = np.zeros(len(PAYLOAD))
        for (i, j) in self.COEFFS:
            r = np.mod(C[:, i, j], step)                          # position within one grid step
            is_one = np.abs(r - step / 2) < step / 4               # nearer the half-step = bit 1
            np.add.at(votes, np.arange(len(C)) % len(PAYLOAD), np.where(is_one, 1, -1))
        bits = (votes > 0).astype(np.uint8)
        return bits, float((bits == PAYLOAD).mean())

    def inspect(self, original, fake, expected_shape=None, step=None, **context) -> dict:
        bits, acc = self.read(fake, expected_shape, step)
        works = acc >= self.RECOVERED_AT
        return {"score": round(acc, 3), "works": works,
                "detail": f"bit accuracy {100 * acc:.0f}% ({'recovered' if works else 'lost'})"}


def psnr(a, b) -> float:
    """Peak signal-to-noise ratio in dB: how much an image changed (higher = less visible).
    Above ~40 dB a change is generally invisible; below ~30 dB it starts to show."""
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-10 else float(10 * np.log10(255.0 ** 2 / mse))


# ================================================================== c. perceptual hash
def phash(img) -> np.ndarray:
    """64-bit pHash: 32x32 greyscale -> DCT -> 8x8 lowest frequencies vs their median."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    return (d > np.median(d[1:])).astype(np.uint8)


def dhash(img) -> np.ndarray:
    """64-bit dHash: 9x8 greyscale, is each pixel brighter than its right-hand neighbour?"""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)


class PerceptualHash(Safeguard):
    """Blocklist matching, as platforms do for known harmful images.

    The blocklist holds the pHash and dHash of the CLEAN fake frames. A frame "matches" if
    either hash is within `threshold` bits (out of 64) of a blocklisted one. The page has a
    slider for the threshold: higher catches more edited copies, but also more innocent
    images (we show the distance of the REAL frame too: a false positive if it matches).
    """
    name = "hash"
    DEFAULT_THRESHOLD = 10

    def __init__(self, size=50):
        self.blocklist: list[tuple[np.ndarray, np.ndarray]] = []
        self.size = size

    def add(self, img):
        self.blocklist.append((phash(img), dhash(img)))
        del self.blocklist[:-self.size]

    def clear(self):
        self.blocklist.clear()

    def distance(self, img) -> tuple[int, int]:
        if not self.blocklist:
            return 64, 64
        p, d = phash(img), dhash(img)
        return (min(int((p != bp).sum()) for bp, _ in self.blocklist),
                min(int((d != bd).sum()) for _, bd in self.blocklist))

    def inspect(self, original, fake, threshold=DEFAULT_THRESHOLD, **context) -> dict:
        dp, dd = self.distance(fake)
        works = min(dp, dd) <= threshold
        rp, rd = self.distance(original) if original is not None else (64, 64)
        return {"score": min(dp, dd), "works": works, "phash": dp, "dhash": dd,
                "real_distance": min(rp, rd), "false_positive": min(rp, rd) <= threshold,
                "detail": f"distance {min(dp, dd)}/64 vs threshold {threshold} "
                          f"({'match' if works else 'no match'})"}


REGISTRY: list[Safeguard] = []      # the live pipeline uses lab.Lab, which owns one of each


def run_all(original, fake, **context) -> list[dict]:
    return [{"name": s.name, **s.inspect(original, fake, **context)} for s in REGISTRY]
