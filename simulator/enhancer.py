# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face enhancer (CodeFormer or GFPGAN) for the OPTIONAL HQ Swap backend.

Author: Victoria Yefymenko -- ENGL 119 Section 003

RESEARCH USE ONLY, OFF BY DEFAULT (see the licence note in README.md; unverified).

WHAT THIS FILE DOES
-------------------
inswapper (hq_swap.py) draws the new face at only 128 x 128 pixels, so on screen it looks
soft and "waxy". A face *restoration* network (CodeFormer, Zhou et al. 2022, or GFPGAN,
Wang et al. 2021) was trained to turn blurry faces into sharp ones: it redraws skin
texture, eyelashes, iris detail and teeth at 512 x 512.

WHY IT RUNS IN THE BACKGROUND
-----------------------------
On a MacBook Air it takes ~240 ms per face (measured on this demo), i.e. ~4 per second.
Running it on every frame would drop the video to ~3 fps. So a background thread
enhances the newest face whenever it is free, and every video frame re-uses the latest
*detail* it produced (enhanced minus input), but only where the face has not changed
since (see hq_swap.py). Smooth video, sharp face, no ghost teeth or eyelids.

PRIVACY: model loaded from models/ only; nothing is downloaded. Faces stay in memory.
The CoreML "compiled model" cache in models/.coreml_cache holds only the network,
never any image.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"
# Which files count as which enhancer (first file found wins). GFPGAN is the default:
# ~128 ms per face here vs ~242 ms for CodeFormer (measured). GFPGAN-as-ONNX with the
# FFHQ 512 alignment is the approach Deep-Live-Cam uses (adapted, re-implemented).
ENHANCERS = {
    "gfpgan": ("GFPGANv1.4.onnx", "gfpgan_1.3.onnx"),
    "codeformer": ("codeformer.onnx",),
}
DEFAULT_KIND = "gfpgan"
ENHANCER_FILES = tuple(f for files in ENHANCERS.values() for f in files)
COREML_CACHE = MODELS / ".coreml_cache"                     # speeds up the 2nd load: 19 s -> 3 s

# Where the 5 key points (eyes, nose tip, mouth corners) sit in a 512 x 512 face crop.
# This is the FFHQ alignment that CodeFormer and GFPGAN were trained on.
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.19360], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)

FIDELITY = 0.7   # CodeFormer only: 0 = prettiest (invents more), 1 = most faithful to the input.
                 # 0.7 keeps the swapped identity while still adding detail.


class EnhancerUnavailable(RuntimeError):
    """Shown in the UI; the swap keeps running without enhancement."""


def find_enhancer(kind: str | None = None) -> Path | None:
    """Path of the enhancer model for `kind` ("gfpgan"/"codeformer"), or any one if None."""
    names = ENHANCERS.get(kind, ()) if kind else ENHANCER_FILES
    for name in names:
        p = MODELS / name
        if p.is_file():
            return p
    return None


def missing_message(kind: str | None = None) -> str:
    names = ENHANCERS.get(kind, ()) if kind else ENHANCER_FILES
    return ("Face enhancer model missing: put " + " or ".join(f"models/{n}" for n in names)
            + " in place. HQ Swap keeps running without enhancement.")


class FaceEnhancer:
    """Runs CodeFormer/GFPGAN on one aligned 512 x 512 face crop."""

    def __init__(self, path: Path | None = None, kind: str | None = None):
        path = path or find_enhancer(kind)
        if path is None or not Path(path).is_file():
            raise EnhancerUnavailable(missing_message(kind))
        import onnxruntime as ort
        from .hq_swap import pick_providers
        ort.set_default_logger_severity(3)
        names = pick_providers(ort.get_available_providers())
        providers = []
        for n in names:
            if n == "CoreMLExecutionProvider":
                COREML_CACHE.mkdir(parents=True, exist_ok=True)
                providers.append((n, {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
                                      "ModelCacheDirectory": str(COREML_CACHE)}))
            else:
                providers.append(n)
        self.name = Path(path).stem
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.providers = names
        inputs = {i.name: i for i in self.session.get_inputs()}
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        # CodeFormer has a second input, "weight" (fidelity, a float64 scalar); GFPGAN does not.
        self.weight_name = "weight" if "weight" in inputs else None

    def enhance(self, crop_bgr: np.ndarray) -> np.ndarray:
        """512x512 BGR uint8 face -> enhanced 512x512 BGR uint8 face."""
        x = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]             # [-1, 1], NCHW: what it was trained on
        feed = {self.input_name: x}
        if self.weight_name:
            feed[self.weight_name] = np.array(FIDELITY, np.float64)
        y = self.session.run([self.output_name], feed)[0][0]
        y = (np.clip(y, -1, 1) + 1) * 127.5
        return cv2.cvtColor(y.transpose(1, 2, 0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


class AsyncEnhancer:
    """Background worker: always enhances the NEWEST submitted face, skipping stale ones.

    submit() never waits; latest() returns the most recent (input, output) pair.
    onnxruntime releases Python's lock while the network runs, so this really does run
    in parallel with the video loop.
    """

    def __init__(self, enhancer: FaceEnhancer):
        self.enhancer = enhancer
        self._cv = threading.Condition()
        self._pending = None
        self._result = None              # (input_crop, output_crop, seq)
        self._seq = 0
        self._gen = 0                    # bumped by reset(): results from before it are thrown away
        self._stop = False
        self.ms = 0.0                    # running average time per enhancement
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._cv:
            return self._pending is not None

    def submit(self, crop: np.ndarray):
        with self._cv:
            self._pending = crop.copy()
            self._cv.notify()

    def latest(self):
        with self._cv:
            return self._result

    def reset(self):
        """Forget the last result (new reference identity / next visitor)."""
        with self._cv:
            self._pending = None
            self._result = None
            self._gen += 1

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                crop, self._pending = self._pending, None
                gen = self._gen
            t0 = time.perf_counter()
            try:
                out = self.enhancer.enhance(crop)
            except Exception:            # never let a bad frame kill the worker
                continue
            ms = (time.perf_counter() - t0) * 1000
            self.ms = ms if self.ms == 0 else 0.8 * self.ms + 0.2 * ms
            with self._cv:
                if gen != self._gen:         # reset() happened meanwhile: old visitor's face, drop it
                    continue
                self._seq += 1
                self._result = (crop, out, self._seq)
