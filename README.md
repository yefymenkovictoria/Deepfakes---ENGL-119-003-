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

Needs **Python 3.12 or newer** and a webcam. Tested on Python 3.15.2, macOS 26 (Apple silicon),
MediaPipe 1.2.3. On a Mac, the pinned OpenCV wheel needs macOS 15 or newer.

```bash
git clone https://github.com/yefymenkovictoria/Deepfakes---ENGL-119-003-.git
cd Deepfakes---ENGL-119-003-
git checkout live-deepfake-simulator      # until it is merged into main

python3 -m venv .venv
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

## Credits

Face landmarks: Google MediaPipe Face Landmarker. Smoothing: One-Euro filter (Casiez, Roussel & Vogel, 2012).
Colour transfer: Reinhard et al. (2001). Poisson blending: Pérez, Gangnet & Blake (2003).
Code and design: Victoria Yefymenko.
