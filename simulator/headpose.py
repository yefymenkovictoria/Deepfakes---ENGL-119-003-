# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Head pose (yaw / pitch / roll) from MediaPipe's 468 face landmarks.

Author: Victoria Yefymenko -- ENGL 119 Section 003

Why: when a visitor turns their head, a face swap built for a frontal face starts to
break (mask past the cheek, sliding, seams). To handle that we first need to KNOW how far
the head is turned.

How: MediaPipe ships an average 3D face ("canonical face model", 468 points in cm) inside
the face_landmarker.task file we already have. We read it from there (no download), then
ask OpenCV's solvePnP: "which rotation of this 3D face best explains the 2D points we see?"

Technique adapted from DeepFaceLab (GPL-3.0, github.com/iperov/DeepFaceLab):
facelib/LandmarksProcessor.estimate_pitch_yaw_roll, which runs solvePnP of a 3D mean face
against 2D landmarks. Re-implemented here for MediaPipe's 468-point mesh.

Sign conventions (image as the camera sees it):
  yaw   > 0  the face turns towards the image's RIGHT side
  pitch > 0  the face tilts UP (chin forward)
  roll  > 0  the face tilts clockwise on screen
All angles in degrees.
"""
from __future__ import annotations

import functools
import zipfile
from dataclasses import dataclass

import cv2
import numpy as np

from .landmarks import MODEL_PATH

# Points that hardly move with expressions (eye corners, nose bridge, nose, brow roots,
# forehead, cheekbones, chin): good anchors for estimating the rigid head rotation.
RIGID = [33, 133, 362, 263,            # eye corners
         168, 6, 197, 195, 5, 4, 1,    # nose bridge down to the tip
         55, 285, 10, 151, 9,          # brow roots, forehead
         234, 454, 93, 323,            # cheek / temple edges
         152, 61, 291]                 # chin, mouth corners


class PoseModelMissing(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def canonical_face() -> np.ndarray:
    """MediaPipe's average 3D face, (468, 3) in cm, OpenCV camera axes (x right, y down,
    z away from the camera). Read from face_landmarker.task: nothing is downloaded."""
    if not MODEL_PATH.exists():
        raise PoseModelMissing(f"{MODEL_PATH} not found: run python download_models.py")
    raw = zipfile.ZipFile(MODEL_PATH).read("geometry_pipeline_metadata_landmarks.binarypb")
    mesh = _first_message(raw)
    floats = [np.frombuffer(v, "<f4")[0] for f, wt, v in _fields(mesh) if f == 3 and wt == 5]
    v = np.array(floats, np.float32).reshape(-1, 5)[:, :3]      # x, y, z (+ u, v texture, unused)
    if v.shape[0] != 468:
        raise PoseModelMissing("unexpected face model layout in face_landmarker.task")
    # The file uses y up and z towards the viewer; OpenCV cameras use y down, z forward.
    return np.stack([v[:, 0], -v[:, 1], -v[:, 2]], axis=1)


# -- a tiny protobuf reader: just enough to pull the vertex list out of the metadata file --
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 128:
            return r, i


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        else:
            return
        yield f, wt, v


def _first_message(raw):
    for f, wt, v in _fields(raw):
        if f == 1 and wt == 2:
            return v
    raise PoseModelMissing("face model not found in face_landmarker.task")


# -- pose ------------------------------------------------------------------------------------
@dataclass
class Pose:
    yaw: float
    pitch: float
    roll: float

    def as_tuple(self):
        return self.yaw, self.pitch, self.roll


def camera_matrix(w: int, h: int) -> np.ndarray:
    """A typical laptop webcam (~60 degree field of view); exact values matter little."""
    f = float(max(w, h))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def _euler(R) -> Pose:
    """Rotation matrix -> (yaw, pitch, roll) in degrees, with the signs described above."""
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return Pose(float(-yaw), float(-pitch), float(roll))


def rotation(yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    """The inverse of _euler: a rotation matrix for the given angles (degrees)."""
    y, p, r = np.radians([-yaw, -pitch, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def estimate_pose(pts: np.ndarray, frame_shape) -> Pose | None:
    """Head pose from 468 landmarks (pixels). None if solvePnP fails."""
    h, w = frame_shape[:2]
    obj = canonical_face()[RIGID].astype(np.float64)
    img = np.asarray(pts, np.float64)[RIGID]
    ok, rvec, _ = cv2.solvePnP(obj, img, camera_matrix(w, h), np.zeros(4), flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    # one refinement step from the EPnP start (more accurate, still well under 1 ms)
    ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix(w, h), np.zeros(4), rvec,
                                  np.array([[0.0], [0.0], [50.0]]), True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    return _euler(cv2.Rodrigues(rvec)[0])


def project_face(yaw=0.0, pitch=0.0, roll=0.0, frame_shape=(480, 640), centre=None,
                 face_height_px=220.0) -> np.ndarray:
    """468 landmarks of the average face at an exact pose: synthetic test/diagnosis input.

    No real person's face is involved; this is MediaPipe's averaged 3D model, projected.
    """
    h, w = frame_shape[:2]
    cx, cy = centre if centre is not None else (w / 2, h / 2)
    K = camera_matrix(w, h)
    model = canonical_face()
    dist = K[0, 0] * 17.7 / face_height_px            # canonical face is ~17.7 cm tall
    P = model @ rotation(yaw, pitch, roll).T + np.array([0, 0, dist])
    uv = (P[:, :2] / P[:, 2:3]) * K[0, 0] + np.array([cx, cy])
    return uv.astype(np.float32)


def visible_face_mask(pts3d_cam_unused=None, *, yaw=0.0, pitch=0.0, roll=0.0, frame_shape=(480, 640),
                      centre=None, face_height_px=220.0, tris=None) -> np.ndarray:
    """Pixels of the synthetic face that really face the camera (ground truth for diagnosis).

    Triangles whose corners appear in reversed order on screen face away and are left out.
    """
    from .engine import TRIANGLES_FILLED
    tris = TRIANGLES_FILLED if tris is None else tris
    p = project_face(yaw, pitch, roll, frame_shape, centre, face_height_px)
    m = np.zeros(frame_shape[:2], np.uint8)
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ref = np.sign(np.median(area[np.abs(area) > 1e-3]))   # winding of the frontal-facing majority
    front = project_face(0, 0, 0, frame_shape, centre, face_height_px)
    fa, fb, fc = front[tris[:, 0]], front[tris[:, 1]], front[tris[:, 2]]
    farea = (fb[:, 0] - fa[:, 0]) * (fc[:, 1] - fa[:, 1]) - (fb[:, 1] - fa[:, 1]) * (fc[:, 0] - fa[:, 0])
    for k in np.where(np.sign(area) == np.sign(farea))[0]:   # same winding as when frontal = visible
        cv2.fillConvexPoly(m, np.round(p[tris[k]]).astype(np.int32), 255)
    return m
