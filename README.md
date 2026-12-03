# Who Owns Your Face? Live Deepfake Simulator

**Author: Victoria Yefymenko** (University of Waterloo, Computer Science) · ENGL 119, Section 003 · Dr. Jessica Van De Kemp

Companion demo for the group report *"Who Owns Your Face? Advocating for Safety Against Deepfakes"*
(with Monica Bian, Elina Zak, Shreeya Vadlamannati and Liz Saal Lopes de Almeida).
It scans a consenting user's face through the webcam and generates a **synthetic** version live, so an
audience can see how little it takes to fake a face. The next phases add the report's four safeguards
(detection, watermarking, perceptual-hash matching, human literacy) and attack them live.

## What it does

| Mode | What happens |
|---|---|
| **Expression Forge** | Tracks 468 face landmarks, moves them (smile, brows, eyes, jaw, nose, lips) and warps your own face to match. |
| **Face Swap** | Warps a consenting person's reference photo onto your live face (skin-tone + lighting match, Poisson blend). Your own eyes and mouth interior stay live, so blinks and teeth are real. |

Realism steps: One-Euro landmark smoothing (no shimmer), piecewise-affine mesh warp with the eye and mouth
holes filled, a "liquify" ring so the background stretches with the jaw, back-face culling when the head
turns, LAB colour matching, low-frequency lighting matching, Poisson blending, skin smoothing that keeps
eyes/brows/lips sharp, and sensor-grain/sharpness matching.
It is a classical computer-vision fake (no neural generator), so it runs live on a laptop CPU
(about 25 ms per frame at 480 px on an Apple-silicon MacBook Air).
That is deliberate: it is a "good enough at a glance" fake, which is the kind the report's safeguards must handle.

## Run it (from this repo)

Needs **Python 3.12 or newer** and a webcam (3.12-3.14 if you also want the optional HQ Swap).
Tested on Python 3.13.18 and 3.15.2, macOS 26 (Apple silicon), MediaPipe 1.2.3.
On a Mac, the pinned OpenCV wheel needs macOS 15 or newer.

```bash
git clone https://github.com/yefymenkovictoria/Deepfakes---ENGL-119-003-.git
cd Deepfakes---ENGL-119-003-
git checkout live-deepfake-simulator      # until it is merged into main

python3.13 -m venv .venv                 # any Python 3.12-3.14 (brew install python@3.13)
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python download_models.py                 # one time, ~4 MB; do this BEFORE the fair (no wifi needed after)
python app.py
```

Open **http://127.0.0.1:5000**, tick the consent box, allow the camera.
Use the browser (Chrome/Safari) for the camera: the browser asks for camera permission, not Python.
In VS Code: open the folder, open the terminal (Ctrl/Cmd + `), and run the commands above.

Between visitors press **Next visitor (forget everything)**: it stops the camera, drops the reference photo
from memory, revokes the consent token and shows the consent screen again.

Run the tests (no camera or model needed): `pip install -r requirements-dev.txt && python -m pytest -q tests`

## HQ Swap (optional, research use only, off by default)

A second Face Swap backend that uses a **neural** face-swap model, InsightFace's `inswapper_128`,
to show how much more convincing a free, downloadable model is than our classical fake.
Switch it on in the Face Swap panel: **Backend: Fast (classical) / HQ (InsightFace)**. The panel shows
the measured fps for each backend. If anything is missing, the page says what and keeps using Fast.

> **Licence note (unverified, please check):** as far as we know, `inswapper_128` and the `buffalo_l`
> models are released by InsightFace for **non-commercial research use only**, and CodeFormer's weights
> are also under a non-commercial licence (GFPGAN's terms differ again). We have **not verified**
> the exact terms ourselves; check each project's current licence before using them anywhere else.
> This project uses them only for a non-commercial university class demo, with consenting adults.

**Setup (one time, Python 3.12-3.14: onnxruntime has no 3.15 build yet):**

```bash
source .venv/bin/activate
pip install -r requirements-hq.txt
pip install --no-deps insightface==2.1    # --no-deps: avoids a second, clashing copy of OpenCV
```

Model files (gitignored, never committed, never downloaded by the app):

| File | What it is | How we got it |
|---|---|---|
| `models/inswapper_128.onnx` | the face-swap network (554 MB) | downloaded separately by the team |
| `models/buffalo_l/det_10g.onnx` | face detector | from `buffalo_l.zip`, InsightFace's official release (`github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip`) |
| `models/buffalo_l/w600k_r50.onnx` | ArcFace identity model | same zip (only these two of its five files are needed) |
| `models/codeformer.onnx` *or* `models/gfpgan_1.3.onnx` | face enhancer (optional, 377 MB) | downloaded separately by the team; if neither is present the page says so and HQ runs without it |

The enhancer's compiled CoreML model is cached in `models/.coreml_cache/` (network weights only, never
images; gitignored). First enhancer load ~20 s, later loads ~3 s.

**How it works:**

1. Reference photo -> face detector -> ArcFace identity "fingerprint" (once per photo, memory only).
2. Each frame: 5 key points (MediaPipe's smoothed points + a slowly averaged correction from InsightFace's
   detector, which runs every 5th frame) -> line up a 128x128 crop -> inswapper redraws it with the reference identity.
3. The result is lifted into an aligned face crop (512 px with the enhancer, 256 px without), then:
   colour + lighting matched to the live face (LAB mean/std, time-smoothed), averaged with the previous frame
   wherever nothing moved (less flicker), and the user's **real mouth interior** is put back when the mouth is
   open (inswapper's 128 px teeth smear when talking).
4. **Enhancer (optional):** CodeFormer/GFPGAN redraws the 512 crop with sharper skin, eyes and teeth. It takes
   ~240 ms, so it runs on a background thread ~3 times a second; each frame adds its latest detail only where
   the face has not changed since (no ghost teeth or eyelids). UI: on/off + blend 0-100.
5. Paste-back: area-filtered shrink (no shimmer), inverse warp, Laplacian-pyramid blend (no hard edge at the
   jaw), fade-out over the upper forehead (real hairline stays), camera-grain match, SYNTHETIC badge.
It runs through onnxruntime on **CoreML** (Apple Neural Engine/GPU) with CPU fallback; the cloud "Azure"
provider that onnxruntime also ships is never allowed.

**Speed (measured on this demo, MacBook Air, Apple silicon, server-side, on the synthetic test face):**
one swap ~73-80 ms on CoreML (~290 ms on CPU); CodeFormer ~240 ms per face (~1.3 s on CPU).
The backend swaps **every 2nd frame** when needed and re-uses the last swapped face, re-aligned to the
current head position, in between. Result: **~16-18 fps with the enhancer off, ~12.5-14 fps with it on**.
HTTP + JPEG add ~2 ms; the browser adds a few ms more, so expect roughly 12-14 / 10-12 fps on screen.
These are demo measurements, not benchmarks. The first switch to HQ loads the models in ~5-10 s; the video stays on Fast meanwhile.

**Realism checklist for the booth** (also on screen, under the HQ controls): soft even front light; face about a
third of the frame height; a sharp, front-facing, evenly lit reference photo of a consenting adult with mouth
closed and nothing over the face; similar face shape/skin tone works best; enhancer blend 60-80.

**What still gives it away (honest limits):** it is NOT indistinguishable from real. Hairline and ears stay the
live person's; teeth edges can show a seam when laughing; head turns past ~30 degrees and hands in front of the face
break it; expressions update ~9 times a second when swapping every 2nd frame; the enhanced detail lags
~0.3 s on still areas; lighting from strong side light is only partly matched.

Same rules as the rest of the demo: consent token required, SYNTHETIC badge burned in, server on
127.0.0.1 only, reference photo and identity fingerprint kept in memory only and dropped by
Remove reference / Next visitor. To smoke-test the real model: `HQ_TESTS=1 python -m pytest -q tests`.

## Ethics and privacy (built in)

- Consent gate in the page **and** enforced by the server: no token without an explicit "18+ and I agree",
  and no frame or photo is processed without a token. Adults who agree only; no minors, public figures or intimate content.
- Video is processed locally and never stored; the server listens on `127.0.0.1` only. The only network
  request the project ever makes is the one-time download of Google's public landmark model.
- Every output frame is stamped **SYNTHETIC - ENGL 119 DEMO** on the server; the page has no switch to remove it.
- Confirm with Dr. Van De Kemp whether the live booth needs any approval before the Dec 8 poster fair.

## Layout

```
app.py                 entry point
download_models.py     fetches the MediaPipe face-landmark model (one time)
simulator/
  landmarks.py         face tracking + One-Euro smoothing + model download
  engine.py            expression forge, face swap, blending
  app.py               Flask server (consent, frames, reference photo, next visitor)
  hq_swap.py           OPTIONAL neural "HQ Swap" backend (InsightFace inswapper_128)
  enhancer.py          OPTIONAL face enhancer for HQ (CodeFormer/GFPGAN, background thread)
  safeguards.py        hook points for the four safeguards (Stage 1)
  static/              browser UI
tests/                 offline tests with synthetic landmarks
```

## Changelog

**Stage 0: get it working on real hardware**
- Runs on Python 3.12+ (MediaPipe 1.2.3); dependencies pinned; fixed the model download on macOS (SSL certificates).
- Realism: filled the eye/mouth holes in the mesh (no more "ghost" lids, teeth or dark rings), smooth eye-size bulge,
  Duchenne smile (lower lids rise), edits now move by the amount the slider says, liquify ring (no double jawline),
  back-face culling for head turns, lighting match and live mouth interior in Face Swap, crisp eyes/lips under
  smoothing, sharpness matching, identity-strength slider no longer switches blend method halfway.
- Safety: server-side consent check, "Next visitor" reset, slider values clamped on the server.

**HQ realism pass**
- Face enhancer (CodeFormer/GFPGAN, background thread), colour/lighting match, multi-band seam blend,
  forehead fade, live mouth interior, steadier key points, temporal smoothing, 256/512 adaptive crop,
  sparse detection, throttled enhancer, booth realism checklist. 46 tests.

**HQ Swap (optional backend)**
- InsightFace `inswapper_128` behind a Fast/HQ switch, CoreML acceleration, adaptive every-2nd-frame swapping,
  MediaPipe-based mask and key-point fallback, clear fallback to Fast when models or packages are missing.
- Project venv moved to Python 3.13 (onnxruntime has no 3.15 build). 13 new tests (31 total).

## Licence

This project is free software under the **GNU Affero General Public License v3.0 or later** (see `LICENSE`).
It re-implements several techniques from [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)
(AGPL-3.0), so it is AGPL-3.0 as well. What that means for this repo:
keep `LICENSE` and `NOTICE`, keep the copyright/SPDX line at the top of each source file, mark changes,
and anyone who uses the app (even over a network) must be able to get the source; the page footer links to it.
Model files are not part of the repo and have their own (mostly non-commercial) terms, listed in `NOTICE`.

## Credits

Face landmarks: Google MediaPipe Face Landmarker. Smoothing: One-Euro filter (Casiez, Roussel & Vogel, 2012).
Colour transfer: Reinhard et al. (2001). Optional HQ swap: InsightFace (inswapper_128, buffalo_l; research use only). Poisson blending: Pérez, Gangnet & Blake (2003).
Code and design: Victoria Yefymenko.
