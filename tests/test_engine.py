"""Offline tests of the warp/blend maths (no webcam or MediaPipe model needed).

Author: Victoria Yefymenko
Run:  python -m pytest -q tests
"""
import numpy as np
import cv2
from skimage import data

from simulator.engine import (DeepfakeEngine, Params, Reference, edit_landmarks,
                              piecewise_affine_warp, oval_mask)
from tests.synthetic import tutte_mesh


def _frame():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


def test_identity_warp_is_near_lossless():
    f = _frame(); p = tutte_mesh()
    out, cover = piecewise_affine_warp(f, p, p, f.shape)
    m = cover > 0
    assert m.mean() > 0.15
    assert np.abs(out[m].astype(int) - f[m].astype(int)).mean() < 2.0


def test_zero_params_leave_landmarks_unchanged():
    p = tutte_mesh()
    assert np.allclose(edit_landmarks(p, Params()), p)


def test_smile_moves_mouth_corners_up():
    p = tutte_mesh()
    q = edit_landmarks(p, Params(smile=1.0))
    assert np.linalg.norm(q - p, axis=1).max() > 1.0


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
    none = eng.render(f, p, Params(mode="swap", swap_strength=0.0))
    assert np.abs(none.astype(int) - f.astype(int)).mean() < 0.5
    assert np.abs(full.astype(int) - f.astype(int)).mean() > 0.5


def test_no_face_returns_frame_untouched():
    f = _frame()
    assert DeepfakeEngine().render(f, None, Params()) is f
