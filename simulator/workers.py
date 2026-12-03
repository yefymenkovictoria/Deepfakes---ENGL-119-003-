# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A background worker that only ever works on the NEWEST job.

Author: Victoria Yefymenko -- ENGL 119 Section 003

Used twice in the HQ Swap:
  * the face-swap network (hq_swap.py), so the video never waits for the model;
  * the face enhancer (enhancer.py), which is slower still.

Idea adapted from Deep-Live-Cam's AsyncLiveSwapper (AGPL-3.0, github.com/hacksider/Deep-Live-Cam):
a one-slot "latest job" queue plus a generation counter, so a result computed for an
old visitor or an old reference photo is thrown away instead of shown. Re-implemented here.

Why threads help even in Python: onnxruntime lets go of Python's global lock while the
network runs, so the model really does run at the same time as the video loop.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable


class LatestOnlyWorker:
    """Runs fn(job) in a background thread on the most recently submitted job.

    submit() never waits: a newer job simply replaces one still waiting.
    latest() returns (job, output, seq) for the newest finished job, or None.
    reset() forgets everything; a job already running when reset() is called is discarded.
    """

    def __init__(self, fn: Callable[[Any], Any], name: str = "worker"):
        self.fn = fn
        self._cv = threading.Condition()
        self._pending = None
        self._result = None              # (job, output, seq)
        self._seq = 0                    # counts finished jobs, so callers can spot a fresh one
        self._gen = 0                    # bumped by reset(): results from before it are thrown away
        self._stop = False
        self.ms = 0.0                    # running average time per job
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._cv:
            return self._pending is not None

    def submit(self, job):
        with self._cv:
            self._pending = job.copy() if hasattr(job, "copy") else job
            self._cv.notify_all()

    def latest(self, wait: float = 0.0):
        """Newest result. With wait > 0, wait up to that many seconds if there is none yet."""
        with self._cv:
            if self._result is None and wait > 0:
                self._cv.wait_for(lambda: self._result is not None or self._stop, timeout=wait)
            return self._result

    def reset(self):
        """Forget the last result and any waiting job (new reference / next visitor)."""
        with self._cv:
            self._pending = None
            self._result = None
            self._gen += 1

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job, self._pending = self._pending, None
                gen = self._gen
            t0 = time.perf_counter()
            try:
                out = self.fn(job)
            except Exception:            # never let one bad frame kill the worker
                continue
            ms = (time.perf_counter() - t0) * 1000
            self.ms = ms if self.ms == 0 else 0.8 * self.ms + 0.2 * ms
            with self._cv:
                if gen != self._gen:     # reset() happened meanwhile: stale, drop it
                    continue
                self._seq += 1
                self._result = (job, out, self._seq)
                self._cv.notify_all()
