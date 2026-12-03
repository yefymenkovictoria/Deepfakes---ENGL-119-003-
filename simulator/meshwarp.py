# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fast piecewise-affine warp of a small image by a sparse set of landmarks.

Author: Victoria Yefymenko -- ENGL 119 Section 003

Used to "catch up" a swapped face that was computed for an earlier frame. The swap network
runs in the background (see workers.py), so the face we paste was made from the frame
before. A similarity transform lines up eyes and mouth, but cannot undo a 3D head turn:
during a brisk turn the old face's nose sat ~4 px away from the real nose (measured with
tools/headturn_report.py). Here we move every part of the old face to where the matching
landmarks are NOW.

How (one cv2.remap, no Python loop over pixels):
  1. a fixed triangle mesh over ~70 landmarks + the crop's border (border points never move);
  2. per output pixel, which triangle it is in (an index image, drawn with fillConvexPoly);
  3. per triangle, the affine map from new position back to old position;
  4. cv2.remap samples the old face at those positions.
"""
from __future__ import annotations

import cv2
import numpy as np

from .engine import FACE_OVAL

# Landmarks that carry the face's shape: outline, brows, eyes, nose, lips (MediaPipe numbers).
WARP_POINTS = list(dict.fromkeys(
    FACE_OVAL
    + [70, 105, 107, 336, 334, 300]                     # brows
    + [33, 159, 133, 145, 362, 386, 263, 374]           # eye corners and lids
    + [168, 6, 197, 1, 98, 327]                         # nose bridge, tip, wings
    + [61, 0, 291, 17, 40, 270, 91, 321, 13, 14]        # lips (outer + inner middle)
))


class MeshWarp:
    def __init__(self, layout_pts: np.ndarray, size: int):
        """layout_pts: the WARP_POINTS of a typical frontal face, in this crop's pixels.
        Used once, to choose the triangles (Delaunay); positions are given per call."""
        self.size = size
        self.anchors = self._border(size)
        pts = np.vstack([layout_pts, self.anchors]).astype(np.float32)
        sub = cv2.Subdiv2D((-size, -size, 3 * size, 3 * size))
        for p in pts:
            sub.insert((float(p[0]), float(p[1])))
        tris = []
        for t in sub.getTriangleList().reshape(-1, 3, 2):
            idx = [int(np.argmin(np.linalg.norm(pts - v, axis=1))) for v in t]
            if len(set(idx)) == 3 and all(np.linalg.norm(pts[i] - v) < 1e-3 for i, v in zip(idx, t)):
                tris.append(idx)
        self.tris = np.array(tris, np.int32)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self._x, self._y = xx, yy

    @staticmethod
    def _border(size):
        e = float(size - 1)
        m = e / 2
        return np.float32([[0, 0], [m, 0], [e, 0], [e, m], [e, e], [m, e], [0, e], [0, m]])

    def warp(self, img: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
        """Move the content at src_pts (where it was) to dst_pts (where it is now)."""
        src = np.vstack([src_pts, self.anchors]).astype(np.float32)
        dst = np.vstack([dst_pts, self.anchors]).astype(np.float32)
        index = np.zeros((self.size, self.size), np.uint16)
        A = np.zeros((len(self.tris) + 1, 2, 3), np.float32)
        A[0] = [[1, 0, 0], [0, 1, 0]]                       # index 0 = outside every triangle: no move
        for k, (a, b, c) in enumerate(self.tris, start=1):
            d = dst[[a, b, c]]
            if abs((d[1, 0] - d[0, 0]) * (d[2, 1] - d[0, 1]) - (d[1, 1] - d[0, 1]) * (d[2, 0] - d[0, 0])) < 1e-3:
                continue                                     # squashed flat (extreme turn): skip
            A[k] = cv2.getAffineTransform(d, src[[a, b, c]])
            cv2.fillConvexPoly(index, np.round(d).astype(np.int32), k)
        M = A[index]                                         # (size, size, 2, 3)
        map_x = M[..., 0, 0] * self._x + M[..., 0, 1] * self._y + M[..., 0, 2]
        map_y = M[..., 1, 0] * self._x + M[..., 1, 1] * self._y + M[..., 1, 2]
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
