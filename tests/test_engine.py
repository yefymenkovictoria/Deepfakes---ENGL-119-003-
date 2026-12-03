# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests of the warp/blend maths (no webcam or MediaPipe model needed).

Author: Victoria Yefymenko -- ENGL 119 Section 003
Run:  python -m pytest -q tests

The face here is a synthetic mesh (tests/synthetic.py), so these tests check the
maths, not how realistic the fake looks; realism is checked by eye on the webcam.
"""
from collections import Counter

import numpy as np
import cv2

from simulator.engine import (DeepfakeEngine, Params, Reference, edit_landmarks,
                              piecewise_affine_warp, oval_mask, face_frame, match_lighting,
                              TRIANGLES, TRIANGLES_FILLED, HOLE_TRIANGLES, FACE_OVAL,
                              BROW_L, EYE_L_RING, MOUTH_L)
from tests.synthetic import tutte_mesh, sample_frame


def _frame():
    return sample_frame()


def test_identity_warp_is_near_lossless():
    f = _frame(); p = tutte_mesh()
    out, cover = piecewise_affine_warp(f, p, p, f.shape)
    m = cover > 0
    assert m.mean() > 0.15
    assert np.abs(out[m].astype(int) - f[m].astype(int)).mean() < 2.0


def test_hole_filling_makes_a_watertight_face():
    # Without filling, eyes and mouth are holes: they would not move with the edits.
    assert len(HOLE_TRIANGLES) > 20
    edges = Counter()
    for a, b, c in TRIANGLES_FILLED:
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(min(u, v), max(u, v))] += 1
    open_verts = {x for e, k in edges.items() if k == 1 for x in e}
    assert open_verts <= set(FACE_OVAL)           # the only open edge left is the outline


def test_back_facing_triangles_are_culled():
    # A triangle whose corners flip order (it turned away from the camera) is skipped.
    f = _frame()
    src = np.array([[100, 100], [200, 100], [150, 200]], np.float32)
    flipped = src[:, ::-1].copy()                 # swap x/y -> mirror image -> reversed winding
    tri = np.array([[0, 1, 2]])
    _, cover = piecewise_affine_warp(f, src, flipped, f.shape, tri, cull=True)
    assert cover.max() == 0
    _, cover = piecewise_affine_warp(f, src, src, f.shape, tri, cull=True)
    assert cover.max() == 255


def test_zero_params_leave_landmarks_unchanged():
    p = tutte_mesh()
    assert np.allclose(edit_landmarks(p, Params()), p)


def test_smile_moves_mouth_corners_up():
    p = tutte_mesh()
    q = edit_landmarks(p, Params(smile=1.0))
    _, y, _ = face_frame(p)
    assert np.dot(q[MOUTH_L] - p[MOUTH_L], y) < -1.0          # moved "up the face"


def test_edit_size_matches_the_slider():
    # Group edits must move by the intended amount, not N times it (old bug: summed pushes).
    p = tutte_mesh(); _, _, w = face_frame(p)
    q = edit_landmarks(p, Params(brow=1.0))
    moved = np.linalg.norm(q[BROW_L] - p[BROW_L], axis=1).max()
    assert 0.03 * w < moved <= 0.041 * w


def test_eye_size_moves_the_whole_lid_smoothly():
    p = tutte_mesh()
    q = edit_landmarks(p, Params(eyes=1.0))
    c = p[EYE_L_RING].mean(0)
    r_before = np.linalg.norm(p[EYE_L_RING] - c, axis=1)
    r_after = np.linalg.norm(q[EYE_L_RING] - q[EYE_L_RING].mean(0), axis=1)
    assert np.all(r_after > r_before)                        # every lid point moves out


def test_forge_changes_only_near_face():
    f = _frame(); p = tutte_mesh()
    out = DeepfakeEngine().render(f, p, Params(smile=1, brow=1, eyes=1, jaw=1))
    assert out.shape == f.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - f.astype(int)).max() > 0
    corner = np.abs(out[:40, :40].astype(int) - f[:40, :40].astype(int)).max()
    assert corner == 0


def test_swap_runs_and_respects_strength():
    f = _frame(); p = tutte_mesh()
    ref_img = np.roll(f, 80, axis=1); eng = DeepfakeEngine()
    eng.set_reference(Reference(ref_img, p))
    full = eng.render(f, p, Params(mode="swap", swap_strength=1.0))
    half = eng.render(f, p, Params(mode="swap", swap_strength=0.5))
    none = eng.render(f, p, Params(mode="swap", swap_strength=0.0))
    d = lambda a: np.abs(a.astype(int) - f.astype(int)).mean()
    assert d(none) < 0.5
    assert d(full) > 0.5
    assert 0.2 * d(full) < d(half) < 0.8 * d(full)           # fades smoothly, no sudden jump


def test_swap_keeps_live_eyes_and_mouth_interior():
    # The inside of the eyes/mouth must come from the live frame (real blinks and teeth).
    f = _frame(); p = tutte_mesh()
    eng = DeepfakeEngine(); eng.set_reference(Reference(255 - f, p))   # very different "face"
    out = eng.render(f, p, Params(mode="swap", smooth=0))
    hole = np.zeros(f.shape[:2], np.uint8)
    pts = np.round(p).astype(np.int32)
    for t in HOLE_TRIANGLES:
        cv2.fillConvexPoly(hole, pts[t], 255)
    inner = cv2.erode(hole, np.ones((5, 5), np.uint8)) > 0
    if inner.sum() > 20:
        assert np.abs(out[inner].astype(int) - f[inner].astype(int)).mean() < 12


def test_lighting_match_moves_shading_towards_target():
    f = _frame(); p = tutte_mesh(); m = oval_mask(p, f.shape)
    bright_left = f.astype(np.float32).copy()
    bright_left[:, : f.shape[1] // 2] += 40
    target = np.clip(bright_left, 0, 255).astype(np.uint8)
    out = match_lighting(f, target, m, fw=220.0, strength=1.0)
    inside = m > 128
    left = inside.copy(); left[:, f.shape[1] // 2:] = False
    right = inside.copy(); right[:, : f.shape[1] // 2] = False
    gain = lambda img: img[left].mean() - img[right].mean()
    assert gain(out) > gain(f) + 5


def test_no_face_returns_frame_untouched():
    f = _frame()
    assert DeepfakeEngine().render(f, None, Params()) is f
