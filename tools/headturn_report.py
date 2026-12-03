# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Head-turn diagnosis for the HQ face swap: where (which angle, which stage) does it break?

Author: Victoria Yefymenko -- ENGL 119 Section 003

Two modes:

  python tools/headturn_report.py --synthetic [--out report.md]
      Geometry only, no neural network, no real face: MediaPipe's average 3D face is
      turned to exact angles and projected. Because we know exactly which pixels belong
      to the face, we can measure how far the swap MASK leaks past the face edge, and how
      far the aligned face crop SLIDES between frames during a turn.

  python tools/headturn_report.py CLIP --reference REF.jpg [--out report.md]
      Runs the real HQ pipeline (MediaPipe + InsightFace + inswapper) on a recorded clip
      (video file or a folder of frames) of a CONSENTING ADULT, with a reference photo of
      a consenting adult. Nothing is written except the text report: no frames, no video.
      The report groups frames by head yaw and lists, per group: tracking success, how
      much the face transform jumps, mask size, seam colour error and flicker.

Nothing here downloads anything.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import hq_swap as H                           # noqa: E402
from simulator.enhancer import FFHQ_512                      # noqa: E402
from simulator.headpose import estimate_pose, project_face, visible_face_mask   # noqa: E402

FRAME = (480, 640)
FPS = 25.0
TURN_SPEED = 120.0          # degrees per second: a brisk but normal head turn


# ---------------------------------------------------------------- synthetic geometry
def legacy_hull_mask(mp_pts, M512, cover, size=H.CROP, pose=None):
    """The mask BEFORE head-turn step 3 (convex hull of the face outline), for comparison."""
    from simulator.engine import FACE_OVAL
    k = size / H.CROP
    oval = cv2.transform(mp_pts[FACE_OVAL][None].astype(np.float32), M512)[0]
    mask = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(oval).astype(np.int32)), 255)
    e = max(3, int(15 * k) | 1)
    mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((e, e), np.uint8)), (0, 0), 10 * k)
    return (cv2.min(mask, cover).astype(np.float32) * H.forehead_fade(size)).astype(np.uint8)


def far_side_error(pts, frac=0.04):
    """Simulate MediaPipe's typical mistake on a turned head: the far side's outline points
    land a little OUTSIDE the real cheek edge (by `frac` of the face width)."""
    from simulator.engine import FACE_OVAL
    q = pts.copy()
    nose_x = pts[1, 0]
    width = float(pts[:, 0].max() - pts[:, 0].min())
    pose = estimate_pose(pts, FRAME)
    if pose is None or abs(pose.yaw) < 5:
        return q
    far = [i for i in FACE_OVAL if (pts[i, 0] - nose_x) * np.sign(pose.yaw) < 0]
    q[far, 0] -= np.sign(pose.yaw) * frac * width
    return q


def _mask_in_frame(pts, size=H.CROP, mask_fn=None, mask_pts=None):
    """Run a mask function for landmarks `pts`; return the mask in frame pixels (0..1).
    mask_pts: landmarks the MASK is built from (to simulate landmark errors)."""
    mask_fn = mask_fn or H.face_mask
    kps = H.mediapipe_keypoints(pts)
    M128 = H.similarity_transform(kps, H._TEMPLATE_128)
    Mc = H.similarity_transform(kps, FFHQ_512 * (size / H.CROP))
    src = pts if mask_pts is None else mask_pts
    m = mask_fn(src, Mc, H.cover_mask(M128, Mc, size), size, estimate_pose(src, FRAME))
    back = cv2.warpAffine(m, cv2.invertAffineTransform(Mc), FRAME[::-1], flags=cv2.INTER_LINEAR)
    return back.astype(np.float32) / 255.0, Mc


def mask_comparison() -> str:
    """Old (convex hull) vs new (visible triangles + pose trim) mask, exact and noisy landmarks."""
    rows = ["## mask: before vs after head-turn step 3", "",
            "Leak = share of the mask's weight that falls OFF the visible face (lower is better). "
            "'Far-side error' moves the far side's outline points 4% of the face width outwards.", "",
            "| yaw | leak before | leak after | leak before, far-side error | leak after, far-side error "
            "| face covered before | face covered after |", "|---|---|---|---|---|---|---|"]
    for yaw in range(0, 85, 10):
        pts = project_face(yaw, frame_shape=FRAME)
        vis = visible_face_mask(yaw=yaw, frame_shape=FRAME) > 0
        bad = far_side_error(pts)
        vals = []
        for fn, mp in ((legacy_hull_mask, None), (H.face_mask, None), (legacy_hull_mask, bad), (H.face_mask, bad)):
            a, _ = _mask_in_frame(pts, mask_fn=fn, mask_pts=mp)
            vals.append((float(a[~vis].sum() / max(a.sum(), 1e-6)), float((a[vis] > 0.5).mean())))
        rows.append(f"| {yaw} | {100*vals[0][0]:.1f}% | {100*vals[1][0]:.1f}% | {100*vals[2][0]:.1f}% | "
                    f"{100*vals[3][0]:.1f}% | {100*vals[0][1]:.0f}% | {100*vals[1][1]:.0f}% |")
    return "\n".join(rows) + "\n"


def render_textured(yaw=0.0, pitch=0.0, roll=0.0):
    """The average face with a colour pattern fixed to its surface (synthetic, no real person)."""
    from simulator.engine import TRIANGLES_FILLED
    from simulator.headpose import canonical_face, rotation
    V = canonical_face()
    p = project_face(yaw, pitch, roll, frame_shape=FRAME)
    img = np.full(FRAME + (3,), 40, np.uint8)
    depth = (V @ rotation(yaw, pitch, roll).T)[TRIANGLES_FILLED].mean(1)[:, 2]
    for k in np.argsort(-depth):                             # far triangles first, near ones on top
        t = TRIANGLES_FILLED[k]
        c = V[t].mean(0)
        col = (int(128 + 120 * np.sin(c[0] * 1.3)), int(128 + 120 * np.sin(c[1] * 1.1)),
               int(128 + 100 * np.cos(c[0] * 0.7 + c[1] * 0.9)))
        cv2.fillConvexPoly(img, np.round(p[t]).astype(np.int32), col)
    return img, p


def catch_up_mismatch(yaw, step):
    """Mean colour mismatch in the 128 crop between a one-frame-old face and the face now,
    without and with the catch-up warp (blurred slightly: we care about face-scale shifts)."""
    from simulator.meshwarp import WARP_POINTS
    sw = H.HQSwapper.__new__(H.HQSwapper)
    sw._warp = None
    (fa, pa), (fb, pb) = render_textured(yaw), render_textured(yaw + step)
    Ma = H.similarity_transform(H.mediapipe_keypoints(pa), H._TEMPLATE_128)
    Mb = H.similarity_transform(H.mediapipe_keypoints(pb), H._TEMPLATE_128)
    ca, cb = cv2.warpAffine(fa, Ma, (128, 128)), cv2.warpAffine(fb, Mb, (128, 128))
    sa = cv2.transform(pa[WARP_POINTS][None], Ma)[0]
    sb = cv2.transform(pb[WARP_POINTS][None], Mb)[0]
    fixed = sw._catch_up(ca, sa, sb)
    inside = cv2.erode((cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY) != 40).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    g = lambda x: cv2.GaussianBlur(x, (0, 0), 2.0).astype(np.float32)
    d = lambda x: float(np.abs(g(x) - g(cb))[inside].mean())
    return d(ca), d(fixed)


def _crop_point(Mc, p):
    return cv2.transform(np.float32(p)[None, None], Mc)[0, 0]


def synthetic_rows(axis="yaw", angles=range(0, 85, 5), mask_fn=None):
    mask_fn = mask_fn or _mask_in_frame
    rows = []
    step = TURN_SPEED / FPS
    for a in angles:
        kw = {axis: float(a)}
        pts = project_face(frame_shape=FRAME, **kw)
        alpha, Mc = mask_fn(pts)
        vis = visible_face_mask(frame_shape=FRAME, **kw) > 0
        shown = alpha > 0.1
        leak = float(alpha[~vis].sum() / max(alpha.sum(), 1e-6))          # mask weight off the face
        far = 0.0
        if axis == "yaw" and a > 0:
            # how far past the visible face edge the mask reaches (px), on the far (turned-away) side
            cols_vis = np.where(vis.any(0))[0]
            cols_mask = np.where(shown.any(0))[0]
            far = float(max(0, cols_vis.min() - cols_mask.min())) if a > 0 else 0.0
        cover = float((alpha[vis] > 0.5).mean())
        # Slide: one frame later (async swap = 1 frame old face) the nose tip sits elsewhere
        # in the aligned crop; a similarity transform cannot undo a 3D turn.
        kw2 = {axis: float(a) + step}
        p2 = project_face(frame_shape=FRAME, **kw2)
        _, Mc2 = mask_fn(p2)
        scale = float(np.sqrt(abs(np.linalg.det(Mc[:, :2]))))               # crop px per frame px
        slide = float(np.linalg.norm(_crop_point(Mc2, p2[1]) - _crop_point(Mc, pts[1]))) / scale
        est = estimate_pose(pts, FRAME)
        before, after = catch_up_mismatch(a, step) if axis == "yaw" else (float("nan"), float("nan"))
        rows.append(dict(angle=a, leak=leak, far_px=far, cover=cover, slide_px=slide,
                         est=getattr(est, axis), mis_before=before, mis_after=after))
    return rows


def synthetic_report(mask_fn=None) -> str:
    out = ["# Head-turn diagnosis (synthetic geometry)", "",
           "Average 3D face (MediaPipe canonical model) turned to exact angles; face ~220 px tall "
           f"in a {FRAME[1]}x{FRAME[0]} frame. Slide = how far the nose tip moves in the aligned crop "
           f"in one frame at {TURN_SPEED:.0f} deg/s, {FPS:.0f} fps (the async swap pastes a face "
           "that is one frame old).", ""]
    for axis, angles in (("yaw", range(0, 85, 5)), ("pitch", range(-40, 45, 10)), ("roll", range(0, 50, 10))):
        out += [f"## {axis}", "", "| angle | pose estimate | mask off the face | far-side overshoot (px) "
                "| visible face covered | slide per frame (px) | old-face mismatch | after catch-up |",
                "|---|---|---|---|---|---|---|---|"]
        for r in synthetic_rows(axis, angles, mask_fn):
            mis = lambda v: "-" if v != v else f"{v:.1f}"
            out.append(f"| {r['angle']:+d} | {r['est']:+.1f} | {100*r['leak']:.1f}% | {r['far_px']:.0f} | "
                       f"{100*r['cover']:.0f}% | {r['slide_px']:.1f} | {mis(r['mis_before'])} | {mis(r['mis_after'])} |")
        out.append("")
    out.append(mask_comparison())
    return "\n".join(out)


# ---------------------------------------------------------------- real clip
def _frames(src: Path):
    if src.is_dir():
        for p in sorted(src.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                yield cv2.imread(str(p))
    else:
        cap = cv2.VideoCapture(str(src))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f


def clip_report(src: Path, ref: Path, mirror=True, enhance=False) -> str:
    from simulator.landmarks import FaceTracker
    tracker, sw = FaceTracker(), H.HQSwapper()
    ref_img = cv2.imread(str(ref))
    if ref_img is None or not sw.set_source(ref_img):
        return "No face found in the reference photo."
    enh = None
    if enhance:
        from simulator.enhancer import AsyncEnhancer, FaceEnhancer
        enh = AsyncEnhancer(FaceEnhancer())
    bins = {}
    prev = None
    t_total, n = 0.0, 0
    for i, f in enumerate(_frames(src)):
        if f is None:
            continue
        if f.shape[1] > 640:
            f = cv2.resize(f, (640, int(f.shape[0] * 640 / f.shape[1])), interpolation=cv2.INTER_AREA)
        if mirror:
            f = cv2.flip(f, 1)                              # the browser sends mirrored frames
        t0 = time.perf_counter()
        pts = tracker.track(f, i / FPS)
        out, swapped = sw.render(f, pts, 1.0, enhancer=enh)
        t_total += time.perf_counter() - t0
        n += 1
        dbg = getattr(sw, "debug", {}) or {}
        pose = estimate_pose(pts, f.shape) if pts is not None else None
        key = "no face" if pose is None else f"{int(min(abs(pose.yaw), 89) // 10) * 10}-{int(min(abs(pose.yaw), 89) // 10) * 10 + 10}"
        b = bins.setdefault(key, dict(n=0, swapped=0, jump=[], seam=[], flicker=[], alpha=[]))
        b["n"] += 1
        b["swapped"] += bool(swapped)
        M = dbg.get("M")
        if M is not None and prev is not None and prev.get("M") is not None and pts is not None:
            # transform jump: where the crop corners land now vs last frame, minus the face's own motion
            c = np.float32([[0, 0], [M.shape[1] and 512, 0], [512, 512], [0, 512]])
            a1 = cv2.transform(c[None], cv2.invertAffineTransform(prev["M"]))[0]
            a2 = cv2.transform(c[None], cv2.invertAffineTransform(M))[0]
            head = float(np.linalg.norm(pts[1] - prev["nose"]))
            b["jump"].append(max(0.0, float(np.abs(a2 - a1).mean()) - head))
        if dbg.get("alpha") is not None:
            b["alpha"].append(float(dbg["alpha"]))
        m = dbg.get("mask_frame")
        if swapped and m is not None:
            ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 20) & (cv2.erode(m, np.ones((9, 9), np.uint8)) < 235)
            if ring.sum() > 50:
                lo = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)[ring]
                li = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)[ring]
                b["seam"].append(float(np.abs(lo - li).mean()))
            if prev is not None and prev.get("out") is not None:
                inside = m > 128
                d_out = np.abs(out.astype(np.float32) - prev["out"])[inside].mean()
                d_in = np.abs(f.astype(np.float32) - prev["frame"])[inside].mean()
                b["flicker"].append(float(d_out - d_in))      # change the swap ADDS beyond real motion
        prev = dict(M=M, nose=None if pts is None else pts[1].copy(), out=out.astype(np.float32),
                    frame=f.astype(np.float32))
    if enh is not None:
        enh.close()
    order = sorted(bins, key=lambda k: (k == "no face", int(k.split("-")[0]) if k[0].isdigit() else 0))
    mean = lambda v: f"{np.mean(v):.1f}" if v else "-"
    rows = ["# Head-turn diagnosis (recorded clip)", "",
            f"Frames: {n}, average {1000 * t_total / max(n, 1):.0f} ms per frame on this computer "
            "(tracking + swap, no browser).", "",
            "| abs(yaw) deg | frames | swapped | transform jump (px) | swap alpha | seam colour error (LAB) | added flicker |",
            "|---|---|---|---|---|---|---|"]
    for k in order:
        b = bins[k]
        rows.append(f"| {k} | {b['n']} | {100 * b['swapped'] / b['n']:.0f}% | {mean(b['jump'])} | "
                    f"{mean(b['alpha'])} | {mean(b['seam'])} | {mean(b['flicker'])} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", nargs="?", type=Path, help="video file or folder of frames (consenting adult)")
    ap.add_argument("--reference", type=Path, help="reference photo (consenting adult)")
    ap.add_argument("--synthetic", action="store_true", help="geometry-only sweep, no clip needed")
    ap.add_argument("--no-mirror", action="store_true", help="the clip is already mirrored")
    ap.add_argument("--enhance", action="store_true", help="also run the GFPGAN enhancer")
    ap.add_argument("--colour", choices=["reinhard", "hist"], default="reinhard",
                    help="colour transfer to test (compare the seam colour error of both)")
    ap.add_argument("--out", type=Path, help="write the report here (markdown) instead of printing")
    a = ap.parse_args()
    H.COLOUR_MODE = a.colour
    if a.synthetic:
        text = synthetic_report()
    elif a.clip and a.reference:
        text = clip_report(a.clip, a.reference, mirror=not a.no_mirror, enhance=a.enhance)
    else:
        ap.error("give --synthetic, or a CLIP and --reference")
    if a.out:
        a.out.write_text(text + "\n")
        print("report written to", a.out)
    else:
        print(text)


if __name__ == "__main__":
    main()
