# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Safeguard Lab: live safeguard checks, defender settings, the attack budget curve,
the attack panel, the summary grid and the human-literacy quiz.

Author: Victoria Yefymenko -- ENGL 119 Section 003

Everything lives in memory for the current (consenting) session only, and reset() forgets
it all; the server calls reset() when the visitor presses Stop. Every number produced here
is DEMO-MEASURED on this laptop and is labelled that way on the page; published figures
(safeguards.PUBLISHED) are shown separately, as cited labels.

Speed: the watermark is embedded in EVERY output frame (~1 ms), but the safeguards are
checked only on every LIVE_EVERY-th frame, and a check is skipped (never waited for) while
the curve or the attack panel is busy, so the live video keeps its frame rate.

Defender settings (from the page's sliders):
  det_threshold   demo detector threshold (0..1): lower = catches more fakes, flags more real frames
  hash_threshold  Hamming distance (0..32 of 64 bits) that still counts as a blocklist match
  wm_step         watermark strength (QIM step): stronger survives more, but changes the image more
"""
from __future__ import annotations

import base64
import random
import threading
from collections import deque

import cv2
import numpy as np

from . import attacks
from .safeguards import PUBLISHED, DemoDetector, PerceptualHash, Watermark, face_box, psnr

LIVE_EVERY = 5            # run the live safeguard checks on every 5th frame
QUIZ_EVERY = 20           # keep a real + synthetic face crop every 20th frame for the quiz
QUIZ_BANK = 12            # at most this many of each (memory only)
QUIZ_SIZE = 6             # items per quiz
POOL = 60                 # recent scores kept for the false-positive / missed-fake rates
PAIRS = 4                 # recent clean (real, fake) frame pairs used for the budget curve
BUDGETS = [round(0.1 * i, 1) for i in range(11)]   # the curve's x axis: 0.0, 0.1 ... 1.0

SAFEGUARD_NAMES = {"detection": "Detection (demo detector)", "watermark": "Watermark (DWT-DCT)",
                   "hash": "Perceptual hash (pHash/dHash)", "literacy": "Human literacy (quiz)"}
QUALITIES = ("crude", "standard", "high")


def _jpeg_b64(img, q=85) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()


def _clip(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if v != v else min(max(v, lo), hi)


class Lab:
    def __init__(self, badge=None):
        self._badge = badge or (lambda img: img)
        # RLock: grid() and curve() hold it around several checks, so all of them use the
        # SAME frames (attack() takes it again inside; an RLock allows that).
        self._lock = threading.RLock()
        self.config = {"det_threshold": DemoDetector.THRESHOLD,
                       "hash_threshold": PerceptualHash.DEFAULT_THRESHOLD,
                       "wm_step": Watermark.STEP}
        self.reset()

    # ------------------------------------------------------------ session
    def reset(self):
        """Forget everything from this visitor (frames, hashes, calibration, quiz, pools)
        and put the defender settings back to their defaults."""
        with self._lock:
            self.config = {"det_threshold": DemoDetector.THRESHOLD,
                           "hash_threshold": PerceptualHash.DEFAULT_THRESHOLD,
                           "wm_step": Watermark.STEP}
            self.detector = DemoDetector(self.config["det_threshold"])
            self.watermark = Watermark(self.config["wm_step"])
            self.hash = PerceptualHash()
            self.last = None                  # latest clean pair for the attack panel
            self.pairs = deque(maxlen=PAIRS)  # recent clean pairs for the curve
            self.live = {}
            self._prev_real = self._prev_fake = None
            self.frame_no = 0
            self.quality = "high"
            self.psnr = None                  # quality cost of the watermark (dB)
            self._clear_pools()
            self.quiz_bank = {"real": [], "synthetic": []}
            self.quiz = {}                    # id -> truth, for the current quiz only
            self.quiz_results = None

    def _clear_pools(self):
        self.pools = {"det_real": deque(maxlen=POOL), "det_fake": deque(maxlen=POOL),
                      "hash_real": deque(maxlen=POOL), "hash_innocent": deque(maxlen=POOL),
                      "hash_edited": deque(maxlen=POOL)}
        self._edit_no = 0

    def set_config(self, cfg: dict) -> dict:
        """Defender sliders. Unknown keys are ignored; values are clamped."""
        with self._lock:
            c = self.config
            c["det_threshold"] = round(_clip(cfg.get("det_threshold", c["det_threshold"]), 0.05, 0.95, 0.5), 3)
            c["hash_threshold"] = int(_clip(cfg.get("hash_threshold", c["hash_threshold"]), 0, 32, 10))
            c["wm_step"] = round(_clip(cfg.get("wm_step", c["wm_step"]), *Watermark.STEPS, Watermark.STEP), 1)
            self.detector.threshold = c["det_threshold"]
            self.watermark.step = c["wm_step"]
            return dict(c)

    def mark(self, img):
        """Embed the invisible watermark into an output frame (called for every frame).
        Every LIVE_EVERY-th frame also measures what the mark costs in image quality (PSNR)."""
        out = self.watermark.embed(img)
        if (self.frame_no + 1) % LIVE_EVERY == 0:
            self.psnr = round(psnr(img, out), 1)
        return out

    def on_frame(self, original, sent_jpeg: bytes, pts, swapped: bool, quality: str = "high"):
        """Called once per output frame, after the watermark and badge, with the JPEG
        actually sent to the browser."""
        self.frame_no += 1
        if not swapped or pts is None:
            return
        n = self.frame_no
        if n % LIVE_EVERY and n % QUIZ_EVERY:
            return
        # If the curve or the attack panel is busy (it holds the lock for a moment), skip
        # this check instead of waiting: the live video must never stall for the safeguards.
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._on_frame_locked(original, sent_jpeg, pts, n, quality)
        finally:
            self._lock.release()

    def _on_frame_locked(self, original, sent_jpeg, pts, n, quality):
        if quality in QUALITIES and quality != self.quality:
            self.quality = quality            # a different fake: its old scores no longer apply
            self.pairs.clear()
            self._clear_pools()
        fake = cv2.imdecode(np.frombuffer(sent_jpeg, np.uint8), cv2.IMREAD_COLOR)
        box = face_box(pts, original.shape)
        self.last = {"original": original.copy(), "fake": fake, "box": box, "step": self.watermark.step}
        if n % QUIZ_EVERY == 0:
            self._keep_for_quiz(original, fake, box)
        if n % LIVE_EVERY:
            return
        # Detector: score the REAL frame first (before it joins the calibration), then the fake.
        self.pools["det_real"].append(self.detector.score(original, box, self._prev_real))
        self.detector.calibrate(original, box, self._prev_real)
        self.live = self._check(original, fake, box, prev=self._prev_fake)
        self.pools["det_fake"].append(self.live["detection"]["score"])
        # Hash, three kinds of picture:
        #  - the visitor's own real frame: almost the same picture as the fake, so it matches
        #    too (a blocklisted fake also blocks the original photo it was made from);
        #  - "innocent" stand-ins for other people's photos: the real frame mirrored and
        #    upside-down (to a hash, a different picture). They must NOT match;
        #  - one edited copy of the fake (a re-upload), cycling through the attacks and
        #    budgets. It SHOULD match.
        self.pools["hash_real"].append(self.live["hash"]["real_distance"])
        for flip in (1, 0):
            self.pools["hash_innocent"].append(min(self.hash.distance(cv2.flip(original, flip))))
        name = attacks.ORDER[self._edit_no % len(attacks.ORDER)]
        budget = 0.2 + 0.2 * ((self._edit_no // len(attacks.ORDER)) % 4)
        self._edit_no += 1
        edited, _ = attacks.apply(fake, box, attacks.budget_settings(budget, [name]))
        self.hash.add(fake)                    # the clean fake goes on the blocklist
        self.pools["hash_edited"].append(min(self.hash.distance(edited)))
        self.pairs.append(dict(self.last))
        self._prev_real, self._prev_fake = original.copy(), fake

    def _check(self, original, fake, box, prev=None, threshold=None, expected_shape=None, step=None):
        t = self.config["hash_threshold"] if threshold is None else threshold
        return {
            "detection": self.detector.inspect(original, fake, box=box, prev=prev),
            "watermark": self.watermark.inspect(original, fake, expected_shape=expected_shape, step=step),
            "hash": self.hash.inspect(original, fake, threshold=t),
        }

    def live_status(self) -> dict:
        with self._lock:
            return {"ready": bool(self.live), "frame": self.frame_no, "results": self.live,
                    "calibrated_on": self.detector.n, "quiz_bank": len(self.quiz_bank["real"]),
                    "quality": self.quality, "config": dict(self.config), "psnr": self.psnr,
                    "pools": {k: [round(float(v), 3) for v in d] for k, d in self.pools.items()},
                    "quiz": self.quiz_results, "published": PUBLISHED}

    # ------------------------------------------------------------ attack budget curve
    def curve(self, enabled) -> dict:
        """Raw demo-measured values for each budget (0..1) on the recent clean frames:
        detector score, watermark bit accuracy and hash distance. The page applies the
        thresholds and the layer switches itself, so the sliders respond instantly."""
        with self._lock:
            pairs = list(self.pairs)
            if not pairs:
                return {"error": "No deepfake frames yet: start the camera and load a reference photo."}
            rows = []
            for b in BUDGETS:
                settings = attacks.budget_settings(b, enabled)
                det, wm, hd = [], [], []
                for p in pairs:
                    hit, box = attacks.apply(p["fake"], p["box"], settings)
                    det.append(self.detector.score(hit, box, None))
                    wm.append(self.watermark.read(hit, p["fake"].shape, p["step"])[1])
                    hd.append(min(self.hash.distance(hit)))
                rows.append({"budget": b, "det": [round(v, 3) for v in det], "wm": [round(v, 3) for v in wm],
                             "hash": [int(v) for v in hd]})
            return {"quality": self.quality, "enabled": [n for n in attacks.ORDER if n in set(enabled or ())],
                    "frames": len(pairs), "rows": rows, "published": PUBLISHED}

    # ------------------------------------------------------------ attack panel
    def attack(self, settings: dict, threshold: int | None = None) -> dict:
        """Apply the chosen attacks to the latest clean fake and re-run every safeguard."""
        with self._lock:
            threshold = self.config["hash_threshold"] if threshold is None else threshold
            if self.last is None:
                return {"error": "No deepfake frame yet: start the camera and load a reference photo."}
            orig, fake, box, step = self.last["original"], self.last["fake"], self.last["box"], self.last["step"]
            clean = self._check(orig, fake, box, threshold=threshold, step=step)
            hit, hit_box = attacks.apply(fake, box, settings)
            after = self._check(None if hit.shape != orig.shape else orig, hit, hit_box,
                                threshold=threshold, expected_shape=fake.shape, step=step)
            if hit.shape != orig.shape:      # real-frame false-positive check needs the same framing
                after["hash"]["real_distance"] = clean["hash"]["real_distance"]
                after["hash"]["false_positive"] = clean["hash"]["false_positive"]
        what = attacks.describe(settings)
        lines = []
        for k in ("detection", "watermark", "hash"):
            name = SAFEGUARD_NAMES[k].split(" (")[0]
            if clean[k]["works"] and not after[k]["works"]:
                lines.append(f"{name}: caught the clean fake, lost it after {what}.")
            elif clean[k]["works"]:
                lines.append(f"{name}: still catches it after {what}.")
            else:
                lines.append(f"{name}: did not catch even the clean fake.")
        if clean["hash"]["false_positive"]:
            lines.append("Hash: the REAL frame also matches the blocklist at this threshold (a false positive).")
        # The preview is re-badged, so even a cropped copy shown on the page says SYNTHETIC.
        return {"attack": what, "clean": clean, "attacked": after, "lines": lines,
                "image": _jpeg_b64(self._badge(hit.copy())), "published": PUBLISHED}

    def grid(self, threshold: int | None = None, strengths: dict | None = None) -> dict:
        """Each attack on its own: does each safeguard still work? `strengths` are the values
        set on the page ({name: value}); any attack not given uses its default strength."""
        strengths = strengths or {}
        cols = [("none", {})] + [(n, {n: strengths.get(n, attacks.DEFAULTS[n])}) for n in attacks.ORDER]
        rows = {k: [] for k in ("detection", "watermark", "hash")}
        with self._lock:
            for name, settings in cols:
                r = self.attack(settings, threshold)
                if "error" in r:
                    return r
                for k in rows:
                    rows[k].append({"attack": name, "works": bool(r["attacked"][k]["works"]),
                                    "detail": r["attacked"][k]["detail"]})
            quiz = self.quiz_results
        survivors = [SAFEGUARD_NAMES[k].split(" (")[0] for k, v in rows.items() if all(c["works"] for c in v)]
        broken = {k: [c["attack"] for c in v if not c["works"]] for k, v in rows.items()}
        if survivors:
            takeaway = (f"Demo-measured: {', '.join(survivors)} survived every single edit here, but no "
                        "safeguard is enough alone; combine layers.")
        else:
            takeaway = "Demo-measured: every technical safeguard failed under at least one simple edit; no single layer is enough."
        return {"columns": [c[0] for c in cols], "labels": {c[0]: attacks.LABELS.get(c[0], "no attack") for c in cols},
                "rows": rows, "broken": broken, "quiz": quiz, "takeaway": takeaway, "published": PUBLISHED}

    # ------------------------------------------------------------ human literacy quiz
    def _keep_for_quiz(self, original, fake, box):
        h, w = original.shape[:2]
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        X0, Y0 = int(max(0, x0 - 0.25 * bw)), int(max(0, y0 - 0.25 * bh))
        X1, Y1 = int(min(w, x1 + 0.25 * bw)), int(min(h, y1 + 0.15 * bh))
        if Y1 > h - 44 and X0 < 260:          # would show part of the SYNTHETIC badge: skip
            return
        if X1 - X0 < 40 or Y1 - Y0 < 40:
            return
        for kind, img in (("real", original), ("synthetic", fake)):
            crop = cv2.resize(img[Y0:Y1, X0:X1], (200, int(200 * (Y1 - Y0) / (X1 - X0))),
                              interpolation=cv2.INTER_AREA)
            bank = self.quiz_bank[kind]
            bank.append(crop)
            del bank[:-QUIZ_BANK]

    def new_quiz(self) -> dict:
        with self._lock:
            reals, fakes = self.quiz_bank["real"], self.quiz_bank["synthetic"]
            if len(reals) < 3 or len(fakes) < 3:
                return {"error": "Not enough frames yet: keep the swap running for about 15 seconds."}
            # take real and synthetic crops from DIFFERENT moments, so no pair can be compared
            idx = random.sample(range(min(len(reals), len(fakes))), min(QUIZ_SIZE, len(reals), len(fakes)))
            items, self.quiz = [], {}
            for i, k in enumerate(idx):
                kind = "real" if i % 2 == 0 else "synthetic"
                qid = f"q{random.randrange(10**9)}"
                self.quiz[qid] = kind
                items.append({"id": qid, "image": _jpeg_b64(self.quiz_bank[kind][k])})
            random.shuffle(items)
            return {"items": items}

    def score_quiz(self, answers: dict) -> dict:
        """answers: {id: {"guess": "real"|"synthetic", "confidence": 50..100}}."""
        with self._lock:
            rows = []
            for qid, truth in self.quiz.items():
                a = answers.get(qid) or {}
                guess = a.get("guess")
                conf = _clip(a.get("confidence", 50), 50.0, 100.0, 50.0)
                rows.append({"id": qid, "truth": truth, "guess": guess, "correct": guess == truth,
                             "confidence": conf})
            if not rows:
                return {"error": "No quiz in progress."}
            acc = 100.0 * sum(r["correct"] for r in rows) / len(rows)
            conf = sum(r["confidence"] for r in rows) / len(rows)
            self.quiz_results = {"accuracy": round(acc), "confidence": round(conf),
                                 "gap": round(conf - acc), "n": len(rows)}
            self.quiz = {}
            return {"rows": rows, **self.quiz_results, "published": PUBLISHED["literacy"]}
