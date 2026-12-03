# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic face-mesh landmarks for testing without the MediaPipe model.

Author: Victoria Yefymenko

A Tutte embedding of the real 468-point triangulation (boundary pinned on an ellipse)
gives a valid, fold-free planar mesh. Positions do not match real facial anatomy, but
the warp/blend maths can be exercised end to end on any image.
"""
import cv2
import numpy as np
from simulator.engine import TRIANGLES


def sample_frame(w=512, h=512, seed=0):
    """A deterministic, photo-like test image (so tests need no downloads or extra packages).

    Smooth colour gradients + soft shapes + mild noise: enough texture for the warp,
    blend and (later) safeguard maths to behave the way they do on a real webcam frame.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([90 + 80 * xx / w, 70 + 90 * yy / h, 140 + 60 * np.sin(xx / 37.0)], -1)
    cv2.ellipse(img, (w // 2, h // 2), (w // 5, h // 4), 0, 0, 360, (120, 150, 200), -1)   # skin-ish oval
    cv2.circle(img, (w // 2 - 45, h // 2 - 30), 14, (40, 40, 40), -1)                      # "eyes"
    cv2.circle(img, (w // 2 + 45, h // 2 - 30), 14, (40, 40, 40), -1)
    cv2.ellipse(img, (w // 2, h // 2 + 60), (50, 14), 0, 0, 360, (60, 60, 150), -1)        # "mouth"
    img = cv2.GaussianBlur(img, (0, 0), 2.0) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def tutte_mesh(center=(256, 256), radii=(110, 140)):
    n = 468
    edges = {}
    for a, b, c in TRIANGLES:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (min(u, v), max(u, v))
            edges[k] = edges.get(k, 0) + 1
    from simulator.engine import FACE_OVAL
    boundary = set(FACE_OVAL)          # outer silhouette pinned; eye/mouth holes stay free
    adj = [set() for _ in range(n)]
    for (u, v) in edges:
        adj[u].add(v); adj[v].add(u)
    used = sorted(i for i in range(n) if adj[i])
    inner = [i for i in used if i not in boundary]
    order = list(FACE_OVAL)
    P = np.zeros((n, 2))
    for k, i in enumerate(order):
        ang = 2 * np.pi * k / len(order)
        P[i] = (np.cos(ang), np.sin(ang))
    idx = {v: k for k, v in enumerate(inner)}
    A = np.zeros((len(inner), len(inner))); B = np.zeros((len(inner), 2))
    for i in inner:
        A[idx[i], idx[i]] = len(adj[i])
        for j in adj[i]:
            if j in idx: A[idx[i], idx[j]] -= 1
            else: B[idx[i]] += P[j]
    sol = np.linalg.solve(A, B)
    for i in inner: P[i] = sol[idx[i]]
    P = P * np.array(radii) + np.array(center)
    return P.astype(np.float32)
