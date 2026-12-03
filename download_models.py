# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Download the MediaPipe face-landmark model (one time, ~4 MB).

Author: Victoria Yefymenko -- ENGL 119 Section 003

Run this before the poster fair so the booth laptop never needs the internet:
    python download_models.py
(`python app.py` also calls the same function automatically on first run.)
"""
import sys

from simulator.landmarks import MODEL_PATH, ensure_model


if __name__ == "__main__":
    ok = ensure_model()
    if ok:
        print("Model ready:", MODEL_PATH, MODEL_PATH.stat().st_size, "bytes")
    sys.exit(0 if ok else 1)
