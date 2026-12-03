# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Debug overlay for the HQ swap (off by default; open the page with ?debug=1).

Author: Victoria Yefymenko -- ENGL 119 Section 003

Draws, on top of the output frame:
  * the 468 MediaPipe landmarks (small green dots) and the 5 alignment key points (red);
  * the swap mask's edge (yellow = 50 % opacity line, cyan = where it starts);
  * head pose (yaw / pitch / roll), and the swap opacity when it is fading out.
The burned-in SYNTHETIC badge is drawn afterwards by the server, so it stays on top.
"""
from __future__ import annotations

import cv2
import numpy as np


def draw_debug(img: np.ndarray, pts, info: dict | None) -> np.ndarray:
    out = img.copy()
    info = info or {}
    m = info.get("mask_frame")
    if m is not None:
        for level, colour in ((128, (0, 255, 255)), (20, (255, 255, 0))):
            cs, _ = cv2.findContours((m > level).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, colour, 1, cv2.LINE_AA)
    if pts is not None:
        for x, y in np.round(pts).astype(int):
            cv2.circle(out, (int(x), int(y)), 1, (0, 255, 0), -1)
    kps = info.get("kps")
    if kps is not None:
        for x, y in np.round(kps).astype(int):
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), 1, cv2.LINE_AA)
    lines = []
    pose = info.get("pose")
    lines.append("no face" if pose is None else
                 f"yaw {pose.yaw:+5.1f}  pitch {pose.pitch:+5.1f}  roll {pose.roll:+5.1f}")
    if info.get("alpha") is not None:
        lines.append(f"swap opacity {100 * info['alpha']:.0f}%")
    if info.get("note"):
        lines.append(str(info["note"]))
    for i, t in enumerate(lines):
        y = out.shape[0] - 12 - 20 * (len(lines) - 1 - i)
        cv2.putText(out, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
