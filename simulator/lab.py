# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "safeguards lab": live safeguard checks, the attack panel, the summary grid, the quiz.

Author: Victoria Yefymenko -- ENGL 119 Section 003

Everything lives in memory for the current (consenting) session only, and reset() forgets
it all; the server calls reset() when the visitor presses Stop. Every number produced here
is DEMO-MEASURED on this laptop and is labelled that way on the page; published figures
(safeguards.PUBLISHED) are shown separately, as cited labels.

Speed: the watermark is embedded in EVERY output frame (~1 ms), but the safeguards are
checked only on every LIVE_EVERY-th frame, so the live video keeps its frame rate.
"""
from __future__ import annotations

import base64
import random
import threading

import cv2
import numpy as np

from . import attacks
from .safeguards import PUBLISHED, DemoDetector, PerceptualHash, Watermark, face_box

LIVE_EVERY = 5            # run the live safeguard checks on every 5th frame
QUIZ_EVERY = 20           # keep a real + synthetic face crop every 20th frame for the quiz
QUIZ_BANK = 12            # at most this many of each (memory only)
QUIZ_SIZE = 6             # items per quiz

SAFEGUARD_NAMES = {"detection": "Detection (demo detector)", "watermark": "Watermark (DWT-DCT)",
                   "hash": "Perceptual hash (pHash/dHash)", "literacy": "Human literacy (quiz)"}


def _jpeg_b64(img, q=85) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()


class Lab:
    def __init__(self, badge=None):
        self._badge = badge or (lambda img: img)
        # RLock: grid() holds it around several attack() calls, so every column of the
        # grid uses the SAME frame (attack() takes it again inside; an RLock allows that).
        self._lock = threading.RLock()
        self.reset()

    # ------------------------------------------------------------ session
    def reset(self):
        """Forget everything from this visitor (frames, hashes, calibration, quiz)."""
        with getattr(self, "_lock", threading.RLock()):
            self.detector = DemoDetector()
            self.watermark = Watermark()
            self.hash = PerceptualHash()
            self.last = None                  # latest clean pair for the attack panel
            self.live = {}
            self._prev_real = self._prev_fake = None
            self.frame_no = 0
            self.quiz_bank = {"real": [], "synthetic": []}
            self.quiz = {}                    # id -> truth, for the current quiz only
            self.quiz_results = None

    def mark(self, img):
        """Embed the invisible watermark into an output frame (called for every frame)."""
        return self.watermark.embed(img)

    def on_frame(self, original, sent_jpeg: bytes, pts, swapped: bool):
        """Called once per output frame, after the watermark and badge, with the JPEG
        actually sent to the browser."""
        self.frame_no += 1
        if not swapped or pts is None:
            return
        n = self.frame_no
        if n % LIVE_EVERY and n % QUIZ_EVERY:
            return
        # If the attack panel or the grid is busy (it holds the lock for ~0.1 s), skip this
        # check instead of waiting: the live video must never stall for the safeguards.
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._on_frame_locked(original, sent_jpeg, pts, n)
        finally:
            self._lock.release()

    def _on_frame_locked(self, original, sent_jpeg, pts, n):
        fake = cv2.imdecode(np.frombuffer(sent_jpeg, np.uint8), cv2.IMREAD_COLOR)
        box = face_box(pts, original.shape)
        self.last = {"original": original.copy(), "fake": fake, "box": box}
        if n % QUIZ_EVERY == 0:
            self._keep_for_quiz(original, fake, box)
        if n % LIVE_EVERY == 0:
            self.detector.calibrate(original, box, self._prev_real)
            self.live = self._check(original, fake, box, prev=self._prev_fake,
                                    threshold=PerceptualHash.DEFAULT_THRESHOLD)
            self.hash.add(fake)                # the clean fake goes on the blocklist
            self._prev_real, self._prev_fake = original.copy(), fake

    def _check(self, original, fake, box, prev=None, threshold=PerceptualHash.DEFAULT_THRESHOLD,
               expected_shape=None):
        return {
            "detection": self.detector.inspect(original, fake, box=box, prev=prev),
            "watermark": self.watermark.inspect(original, fake, expected_shape=expected_shape),
            "hash": self.hash.inspect(original, fake, threshold=threshold),
        }

    def live_status(self) -> dict:
        with self._lock:
            return {"ready": bool(self.live), "frame": self.frame_no, "results": self.live,
                    "calibrated_on": self.detector.n, "quiz_bank": len(self.quiz_bank["real"]),
                    "published": PUBLISHED}

    # ------------------------------------------------------------ attack panel
    def attack(self, settings: dict, threshold: int = PerceptualHash.DEFAULT_THRESHOLD) -> dict:
        """Apply the chosen attacks to the latest clean fake and re-run every safeguard."""
        with self._lock:
            if self.last is None:
                return {"error": "No deepfake frame yet: start the camera and load a reference photo."}
            orig, fake, box = self.last["original"], self.last["fake"], self.last["box"]
            clean = self._check(orig, fake, box, threshold=threshold)
            hit, hit_box = attacks.apply(fake, box, settings)
            after = self._check(None if hit.shape != orig.shape else orig, hit, hit_box,
                                threshold=threshold, expected_shape=fake.shape)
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

    def grid(self, threshold: int = PerceptualHash.DEFAULT_THRESHOLD, strengths: dict | None = None) -> dict:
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
                return {"error": "Not enough frames yet: keep the swap running for ~15 seconds."}
            # take real and synthetic crops from DIFFERENT moments, so no pair can be compared
            idx = random.sample(range(min(len(reals), len(fakes))), min(QUIZ_SIZE, len(reals), len(fakes)))
            items, self.quiz = [], {}
            for i, k in enumerate(idx):
                kind = "real" if i % 2 == 0 else "synthetic"
                img = self.quiz_bank[kind][k].copy()
                cv2.putText(img, "QUIZ", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                qid = f"q{random.randrange(10**9)}"
                self.quiz[qid] = kind
                items.append({"id": qid, "image": _jpeg_b64(img)})
            random.shuffle(items)
            return {"items": items}

    def score_quiz(self, answers: dict) -> dict:
        """answers: {id: {"guess": "real"|"synthetic", "confidence": 50..100}}."""
        with self._lock:
            rows = []
            for qid, truth in self.quiz.items():
                a = answers.get(qid) or {}
                guess = a.get("guess")
                try:
                    conf = float(a.get("confidence", 50))
                except (TypeError, ValueError):
                    conf = 50.0
                conf = min(max(conf, 50.0), 100.0)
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
