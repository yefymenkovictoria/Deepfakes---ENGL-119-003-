# Who Owns Your Face? Live Deepfake Simulator

**Author: Victoria Yefymenko** (University of Waterloo, Computer Science) · ENGL 119, Section 003 · Dr. Jessica Van De Kemp

Companion demo for the group report *"Who Owns Your Face? Advocating for Safety Against Deepfakes"*
(with Monica Bian, Elina Zak, Shreeya Vadlamannati and Liz Saal Lopes de Almeida).
It scans a consenting user's face through the webcam and generates a **synthetic** version live, so an
audience can see how little it takes to fake a face. The next phase adds the report's four safeguards
(detection, watermarking, perceptual-hash matching, human literacy) and tests them against these fakes.

## What it does

| Mode | What happens |
|---|---|
| **Expression Forge** | Tracks 468 face landmarks, moves them (smile, brows, eyes, jaw, nose, lips) and warps your own face to match. |
| **Face Swap** | Warps a consenting person's reference photo onto your live face (colour matching, feathered mask, Poisson blend). |

Realism steps: One-Euro landmark smoothing (no shimmer), piecewise-affine mesh warp, LAB colour matching,
seamless cloning, skin smoothing and sensor-grain matching.
It is a classical computer-vision fake (no neural generator), so it runs live on a laptop CPU.
That is deliberate: it is a "good enough at a glance" fake, which is the kind the report's safeguards must handle.

## Run it (from this repo)

Needs **Python 3.10 - 3.12** (MediaPipe does not yet support newer versions on every platform) and a webcam.

```bash
git clone https://github.com/yefymenkovictoria/Deepfakes---ENGL-119-003-.git
cd Deepfakes---ENGL-119-003-
git checkout live-deepfake-simulator      # until it is merged into main

python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                             # downloads the ~4 MB landmark model on first run
```

Open **http://127.0.0.1:5000**, tick the consent box, allow the camera.
In VS Code: open the folder, open the terminal (Ctrl/Cmd + `), and run the commands above.

Run the tests (no camera or model needed): `pip install -r requirements-dev.txt && python -m pytest -q tests`

## Ethics and privacy (built in)

- Consent gate in the page **and** enforced by the server. Adults who agree only; no minors, public figures or intimate content.
- Video is processed locally and never stored; the server listens on `127.0.0.1` only.
- Every output frame is stamped **SYNTHETIC - ENGL 119 DEMO**.
- Confirm with Dr. Van De Kemp whether the live booth needs any approval before the Dec 8 poster fair.

## Layout

```
app.py                 entry point
download_models.py     fetches the MediaPipe face-landmark model
simulator/
  landmarks.py         face tracking + One-Euro smoothing
  engine.py            expression forge, face swap, blending
  app.py               Flask server (consent, frames, reference photo)
  safeguards.py        hook points for the four safeguards (next phase)
  static/              browser UI
tests/                 offline tests with synthetic landmarks
```

## Credits

Face landmarks: Google MediaPipe Face Landmarker. Smoothing: One-Euro filter (Casiez, Roussel & Vogel, 2012).
Code and design: Victoria Yefymenko.
