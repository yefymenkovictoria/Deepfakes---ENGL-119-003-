# Who Owns Your Face? Live Deepfake Simulator

**Author: Victoria Yefymenko** (University of Waterloo, Computer Science) · ENGL 119, Section 003 · Dr. Jessica Van De Kemp

Companion demo for the group report *"Who Owns Your Face? Advocating for Safety Against Deepfakes"*
(with Monica Bian, Elina Zak, Shreeya Vadlamannati and Liz Saal Lopes de Almeida).
It scans a consenting user's face through the webcam and generates a **synthetic** version live, so an
audience can see how little it takes to fake a face. Below the two panels, the report's four safeguards
(detection, watermarking, perceptual-hash matching, human literacy) run on that live fake, and an attack
panel shows how simple edits defeat each one.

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

Open **http://127.0.0.1:5000**. The stage has two panels: your **LIVE CAMERA** on the left, the
**SYNTHETIC** output on the right (stamped SYNTHETIC). Below them: tick the consent box, press **Start**,
choose a reference photo (consenting adults only). **Open photo bank** lets you add, select, and remove approved reference photos stored locally under `simulator/photo_bank/`; the bank is excluded from Git. **Stop** turns the camera off and makes the server forget the active reference photo, identity, every safeguard result and consent token (do this between visitors). Photos deliberately saved in the bank remain there for reuse until removed in the bank.
**Fake quality** (Crude / Standard / High) sets how convincing the swap is; High uses the GFPGAN enhancer.
The page falls back to the classical swap (with a note) if the HQ models are not installed.
Scroll down for the **Safeguard Lab**. Each safeguard card has its own simulated response view of the current fake: detection and hash matches show a platform block, watermark shows whether provenance survived, and the human control lets the visitor flag it. A larger shared view applies the combined verdict. The original fake stays visible above for comparison. These are classroom responses, not real platform enforcement. The top bar has **Story Mode** (a guided 4-step tour) and
**Booth Mode** (bigger type, fine settings hidden; readable from 2 m).

**Fonts.** The page uses Space Grotesk and JetBrains Mono, self-hosted from `simulator/static/fonts/`
(`SpaceGrotesk-Variable.woff2` or `SpaceGrotesk-VariableFont_wght.ttf`, and `JetBrainsMono-Variable.woff2`
or `JetBrainsMono-VariableFont_wght.ttf`; both are under the SIL Open Font Licence). The files are not in the
repo yet; until they are added, the page uses the system font stack. Nothing is ever loaded from outside.
Developer overlay (landmarks, mask edge, head pose, swap opacity): open **http://127.0.0.1:5000/?debug=1**.
Use the browser (Chrome/Safari) for the camera: the browser asks for camera permission, not Python.
In VS Code: open the folder, open the terminal (Ctrl/Cmd + `), and run the commands above.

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

## What we ported, and what we changed for head-turn robustness

The HQ backend borrows ideas (never files) from two open-source projects, re-implemented in our own code
with comments next to each adapted technique: **Deep-Live-Cam** (AGPL-3.0) and **DeepFaceLab** (GPL-3.0).
Speeds below were measured on this MacBook Air (Apple silicon, CoreML), server-side, on the synthetic test
face; they are **demo measurements, not benchmarks**, and they vary when other apps use the GPU.

**From Deep-Live-Cam (speed):**
- fp16 swap model, run in CoreML's MLProgram format: ~44 ms per swap instead of ~74 ms (fp32). In CoreML's
  default format the fp16 model was 4-5x *slower*, which is why the format matters.
- The swap network runs in a background thread ("newest job only", `simulator/workers.py`); each frame pastes
  its newest face at the current head position. A face that jumps or changes size sharply is treated as a new
  person; after the face is lost, the last result is kept for 0.5 s.
- GFPGAN v1.4 (~150 ms) as the default enhancer, CodeFormer optional; a cached soft elliptical paste mask.
- Not ported, and why: video-file processing, many-face/face-mapping modes and their GUI (the booth only needs
  one live face in the browser); CUDA/DirectML/OpenVINO paths (no such hardware here); their ONNX graph
  rewrites (no speed gain on onnxruntime 1.32, measured); their opennsfw2 filter (needs Keras plus a weights
  download; the consent gate covers the booth instead); their model downloader (we never download models);
  GPEN enhancers; the mouth-mask-size and sharpness sliders (tried, removed: the booth runs a plain face swap).

**Head turns (with DeepFaceLab's ideas).** `tools/headturn_report.py --synthetic` turns MediaPipe's average 3D
face to exact angles and measures the pipeline (results in `docs/headturn_synthetic.md`); given a recorded clip
of a consenting adult it reports per-yaw tracking, transform jumps, seam colour error and flicker.
- **Diagnosis:** with exact landmarks the old mask leaked only ~1-1.5 % even at 80 deg, so the visible glitches came
  from (1) the async swap pasting a one-frame-old face, which slid ~4 px per frame during a 120 deg/s turn, and
  (2) landmark errors on the far side of a turned face.
- **Head pose** (yaw/pitch/roll) from the 468 landmarks with solvePnP against MediaPipe's 3D face, read from the
  landmark model file we already have (`simulator/headpose.py`, ~0.1 ms).
- **Stable alignment:** each crop's transform (centre, angle, size) is smoothed with a One-Euro filter, not just
  the points (crop jitter ~30 % of raw); the old face is **warped to the current landmarks** before pasting
  (`simulator/meshwarp.py`, ~0.8 ms), which cut the mismatch during a turn by ~30 % near frontal and ~50 % at
  45-70 deg; the InsightFace key-point correction is learned only while facing the camera.
- **Mask** from the mesh triangles that face the camera (the far cheek drops out by itself), shrunk and
  feathered more as the head turns, far side cut back by up to 3 %. With far-side landmarks 4 % too far out it
  leaks less than the old outline hull at every angle (e.g. 3.2 % -> 2.4 % at 60 deg). The real mouth interior
  is shown only when the mouth is open.
- **Graceful fallback:** past 55 deg yaw or 40 deg pitch, or when the detector is unsure, the swap fades out over
  ~0.2 s instead of breaking, and fades back in 5 deg inside the limit; a 1-3 frame tracking drop holds the last
  alignment while fading. New faces fade in.
- **Realism:** Reinhard LAB colour transfer (default) or LAB histogram matching (`COLOUR_MODE = "hist"`; compare
  them on a clip with `--colour`), multi-band seam blend, GFPGAN on the aligned crop only, camera-grain matching.
- **Performance:** the reference embedding is computed once; below 10 fps the enhancer detail is applied on
  alternate frames.

**Measured speed now:** enhancer off: video loop ~60 fps, swapped face refreshed ~24 times a second; GFPGAN on:
~30 fps video, ~21-22 swapped faces a second. In the browser the webcam (~30 fps) is the limit.

**Remaining artefacts (honest):** it is not indistinguishable from real. Past ~55 deg of yaw the swap fades out
by design, so profiles show the real face. Hairline and ears stay the visitor's own. During fast turns the
expression lags one network run (~45 ms) and parts of the face that come into view cannot be recreated by the
catch-up warp. Strong side light is only partly matched. Teeth can show a seam when laughing. The head-turn
numbers above come from synthetic geometry; real-footage numbers need `tools/headturn_report.py` on a recorded
clip of a consenting adult.

## The Safeguard Lab (below the stage)

Everything here is computed from the visitor's own session, in memory, and forgotten on **Stop**.
Two kinds of number appear, and they are kept visually apart:

- **demo-measured** (amber tag): measured live on this laptop by our small demo versions. They show the
  *idea* only and say nothing about real-world accuracy.
- **Published** (grey italic lines with a rule on the left, and in tooltips): figures quoted from the
  research, with the source. We never measured these.

### The four layer cards (defender controls)

| Card | Value | Status chip | Defender control (and what it shows) |
|---|---|---|---|
| **Detection** (weight 1) | "likely synthetic" score of a *demo detector* (sharpness, noise and flicker of the face vs. the visitor's own real frames; calibrated live) | holding / degraded / failed vs. the threshold | **Threshold** slider: *real frames flagged* (false positives) vs. *fakes missed*, from the last 60 checks. Published: Carlini & Farid (2020). |
| **Watermark** (weight 2) | share of the 32 hidden bits (DWT-DCT) read back | holding at 98%+, degraded at 90%+, failed below | **Strength** slider: a stronger mark survives more edits but changes the image more; the **PSNR** readout shows that cost (above 40 dB is invisible). Published: Saberi et al. (2024). |
| **Hash match** (weight 1) | Hamming distance (of 64 bits) from the nearest blocklisted clean fake (pHash and dHash) | holding / degraded / failed vs. the threshold | **Match within** slider: *innocent images matched* vs. *edited copies missed*. Innocent stand-ins are the visitor's real frames mirrored or upside-down (to a hash, a different picture). The visitor's own unedited frame is reported separately: it matches its own fake, so a blocklisted fake also blocks the original photo. Published: Jain et al. (2022). |
| **Human literacy** (weight 2) | the visitor's accuracy in the real-or-fake test | holding at 80%+, degraded at 60%+, failed below | until the test is taken, people are counted at chance (50%). Published: Kobis et al. (2021); Huang & Hu (2025). |

Each card has an **on/off switch**; hover or Tab to a status chip for the published finding.

### Attacker: the attack budget

One **attack budget** slider (0 = no edit, 1 = the strongest edit here) applies every ticked attack at once
to the latest fake frame: JPEG quality (95 to 15), resize (100% to 30% and back), crop (0 to 15% per edge),
blur, noise, gamma, colour shift, the **one-bit edit** (flip the lowest bit of the face's pixels, at most
1/255; mirrors Carlini & Farid) and a re-encode loop (1 to 10 re-saves). The cards, chips and verdict update
live, and the attacked frame is shown (still stamped SYNTHETIC).

### Curves, verdict and quiz

- **Where each safeguard breaks** (demo-measured): detector score, watermark bits recovered and hash distance
  against the attack budget, measured on the 4 most recent fake frames at 11 budget steps, with each
  threshold dashed and the published finding under each chart. When the fake quality is switched, the
  earlier quality stays on the chart as a dashed line, so crude and high-quality fakes can be compared.
- **Combined catch rate**: the weighted stack (purple) vs. the best single layer (grey).
- **Combined verdict**: the layer stack (click or press Space on a row to switch it). Points: detector 1,
  watermark 2, hash 1, human 2; a frame is flagged at 3 or more. With only the human able to add the
  missing points, the combined image waits for a person's decision when needed. The Human literacy card's
  **Flag this fake** control records that decision for the current frame. The policy layer sits on top.
- **Real or fake?**: six face crops from this session, a confidence slider each, then accuracy, average
  confidence and the overconfidence gap, with a technique-based "what to look for" list (Huang & Hu 2025).

### Story Mode (for the booth)

1. **Make the fake**: sets High quality and shows the stage.
2. **Catch it**: all layers on, no attack; the cards hold.
3. **Break the safeguards**: ticks crop, JPEG, resize and the one-bit edit, and raises the budget to 0.6
   while the cards change.
4. **What actually protects us**: the verdict and the policy asks (amend Bill C-34, the Safe Social Media
   Act; one independent, shared hash database; prohibit "nudify" applications). Esc or Exit leaves it.

### Speed (measured on an Apple-silicon MacBook Air, server side, synthetic test face)

| Fake quality | Pipeline | Frame rate with the safeguards on |
|---|---|---|
| Crude | raw network output, hard mask, plain paste | about 67 fps |
| Standard | full HQ pipeline, no enhancer | about 45 fps |
| High | full HQ pipeline + GFPGAN | about 26 fps (p95 50 ms) |

The watermark costs about 1 ms per frame; the other live checks run on 1 frame in 5 (about 8 ms) and are
skipped, never waited for, while the Lab is busy. With the curve recomputed nonstop (the page does it every
10 s), the classical swap went from about 30 to 26 fps and no frame took more than 42 ms.

### Swap realism, and the artefacts that remain

Already in the HQ pipeline (see the head-turn section): a pose-aware mask from the visible mesh triangles,
eroded and feathered more as the head turns; One-Euro smoothing of the alignment and a catch-up warp; Reinhard
colour and low-frequency lighting match; a multi-band (pyramid) blend at the seam; GFPGAN on the aligned crop;
grain matching; the live mouth (real teeth and tongue); a fade at extreme angles (yaw 55°, pitch 40°); temporal
smoothing. **Crude** switches all of that off, so the Lab can show what each safeguard does with an obvious fake.
Remaining artefacts (from the earlier head-turn diagnosis; not re-measured on a real face in this stage): a soft seam at the far cheek in strong profile, hair crossing the forehead, hands in front
of the face, glasses frames, and a slight lag of the swapped face on fast head movement.

### Limitations (honest list)

- The **demo detector is not a real deepfake detector.** It compares a few hand-picked features with the
  visitor's own real frames using a threshold. It was not trained or evaluated on any dataset, so its score
  means nothing outside this booth. Real detectors fail too (Carlini & Farid), but for other reasons.
- **Demo-measured numbers come from one session, one laptop, one face, a few frames.** They are not accuracy
  rates and must not be quoted as research results. Only the grey "Published" lines are research results.
- The **false-positive rates use stand-ins**: real frames mirrored or flipped stand in for other people's
  photos. A real platform's innocent images are far more varied.
- The watermark is a classroom version: no error correction or synchronisation, so a small crop breaks it.
  Production watermarks (StegaStamp, TreeRing) are much stronger, and still breakable (Saberi et al.).
- The hash blocklist holds only this session's clean fakes (the last 50), and hashes the whole frame.
- The quiz uses six crops from one person under booth lighting: a demonstration, not a study.
- The **combined catch rate** follows the point rule above and assumes the visitor's quiz accuracy for the
  human layer; it is an illustration of layering, not a measured system.
- The attacks are a fixed set of simple edits; a real attacker would adapt to the specific safeguard.
- Crude vs. high-quality comparisons need a real (consenting) face: on our synthetic test face every quality
  is obviously fake to the demo detector.

### 60-second booth script

> **(Story Mode, step 1)** "This is a live deepfake. Your camera is on the left; on the right, your face is
> swapped with a photo of a consenting volunteer, in real time, on a laptop. Nothing is saved, and every frame
> says SYNTHETIC.
>
> **(Step 2)** Our report looks at four safeguards, and all four are checking your fake right now: a detector,
> an invisible watermark, a hash blocklist like platforms use, and you. On a clean fake, they hold.
>
> **(Step 3)** Now I play the attacker: crop a little, compress, resize, flip one bit per pixel. Everyday
> edits. Watch the cards: the watermark fails, the hash stops matching. The grey lines are the published
> research: Carlini and Farid dropped a detector to almost zero with exactly this one-bit trick.
>
> **(Quiz)** Your turn: real or fake, and how sure are you? Most people are more confident than they are
> right. That's the Kobis result.
>
> **(Step 4)** So no single layer is reliable, and even the stack depends on people. That's why we ask for
> policy on top: amend Bill C-34, one independent shared hash database, and a ban on nudify apps. Press Stop,
> and everything about you is forgotten."

### Booth-day checklist

- [ ] **Before the fair (with wifi):** `python download_models.py` once; start `python app.py` and confirm the
      server chip says *local server ready* and the HQ swap loads (the first load is the slowest). Copy the two
      font files into `simulator/static/fonts/` if you want the designed fonts.
- [ ] **Camera permission:** open http://127.0.0.1:5000 in Chrome or Safari and allow the camera once
      (System Settings > Privacy & Security > Camera must allow the browser). Close Zoom, Photo Booth and any
      other app holding the camera.
- [ ] **Lighting:** even light from the front (a desk lamp behind the laptop); no strong window behind the
      visitor. Test a head turn: the swap fades out at extreme angles by design.
- [ ] **Screen:** turn on **Booth Mode**; browser zoom 100%; full screen (Ctrl+Cmd+F); check from 2 m.
- [ ] **Consent sign** at the booth: "Adults (18+) only. Participation is optional. Nothing is recorded or
      saved. Use only your own photo or one from someone who agreed. No celebrities or public figures."
- [ ] **Reference photo:** one from a teammate who has agreed in writing, on the laptop; never a celebrity.
- [ ] **Between visitors:** press **Stop** (forgets the photo, frames, hashes, scores and quiz) and untick consent.
- [ ] **Quiz:** start it after about 15 seconds of swapping (it needs frames from this session).
- [ ] **Power:** laptop plugged in (fps drops on battery); turn off sleep and notifications.
- [ ] **Fallback if the camera fails:** reload the page and allow the camera again; restart the browser; quit
      other camera apps. If it still fails, walk through Story Mode on the poster and the published lines, and
      run `python -m pytest -q tests` to show the safeguards and attacks working on synthetic frames. If HQ
      fails, the page falls back to the classical swap automatically (the Lab still works).
- [ ] Confirm with Dr. Van De Kemp that the live booth needs no further approval.

## Ethics and privacy (built in)

- Consent gate in the page **and** enforced by the server: no token without an explicit "18+ and I agree",
  and no frame or photo is processed without a token. Adults who agree only; no minors, public figures or intimate content.
- Video is processed locally and never stored; the server listens on `127.0.0.1` only. The only network
  request the project ever makes is the one-time download of Google's public landmark model.
- Every output frame is stamped **SYNTHETIC - ENGL 119 DEMO** on the server; the page has no switch to remove it.
  The attacked preview in the attack panel is stamped again, so even a cropped copy says SYNTHETIC.
- The safeguards area keeps quiz crops, hashes and detector calibration in memory only, for the current
  consenting session; **Stop** forgets them. All lab endpoints need the consent token.
- The photo bank stores only images a visitor explicitly adds, on this computer, resized to a maximum
  1280 px edge and re-encoded as JPEG (which strips source metadata). Bank APIs require the active consent
  token; photos can be removed in the bank. Bank images persist across sessions and are gitignored.
- On reference load, the app adds a 28%-opacity `ENGL 119 / SYNTHETIC` mark to its in-memory copy
  before either swap backend uses it. The stored bank original is unchanged. Swaps may warp or weaken
  that visible source mark; the separate invisible DWT-DCT output mark remains too.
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
  headpose.py          head pose (yaw/pitch/roll) from landmarks
  meshwarp.py          fast landmark warp (catches up the async swap)
  workers.py           background "newest job only" worker
  debug_view.py        developer overlay (?debug=1)
  safeguards.py        the four safeguards: demo detector, DWT-DCT watermark, pHash/dHash blocklist
                       (+ the published figures, as cited labels)
  attacks.py           the attack panel's simple edits (JPEG, crop, one-bit edit, ...)
  lab.py               live checks, attack panel, summary grid and quiz (memory only)
  static/              browser UI: index.html, style.css (design system), app.js (stage),
                       lab.js (Safeguard Lab, curves, verdict, quiz, Story Mode), fonts/ (self-hosted)
  photo_bank/          optional locally stored reference photos (gitignored)
tools/headturn_report.py  head-turn diagnosis (synthetic sweep or a recorded consenting clip)
docs/                  diagnosis reports
tests/                 offline tests with synthetic landmarks
```

## Changelog

**Redesign and interactive lab**
- Stage 1: design system (CSS variables, 8 px grid, self-hosted fonts with system fallback), top bar,
  stage, Booth Mode, keyboard focus and reduced-motion support.
- Stage 2: audience-controlled Safeguard Lab (defender sliders with demo-measured trade-offs, attack budget,
  curves, status chips, layer-stack verdict, real-or-fake test, Story Mode).
- Stage 3: crude / standard / high swap quality, compared on the same curves.
- Stage 4: screenshots of every state at 1440x900 and 1920x1080 with an automatic overflow check; smoothness
  under Lab load; tests for the safeguards, attacks and controls.

**Safeguards and attacks**
- Stage 1: four safeguards behind one `inspect()` interface, run live on 1 frame in 5; watermark in every frame.
- Stages 2-3: attack panel (nine edits incl. the one-bit edit), demo-measured results table with published
  figures as tooltips, summary grid with takeaway, layered-defence diagram with the policy layer, quiz.
- Stage 4: the live check never makes the video wait; the grid uses one frame for all columns. 84 tests.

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
(AGPL-3.0), so it is AGPL-3.0 as well, and ideas from [DeepFaceLab](https://github.com/iperov/DeepFaceLab)
(GPL-3.0; GPL-3.0 and AGPL-3.0 may be combined, section 13 of both licences; no DeepFaceLab code was copied). What that means for this repo:
keep `LICENSE` and `NOTICE`, keep the copyright/SPDX line at the top of each source file, mark changes,
and anyone who uses the app (even over a network) must be able to get the source; the page footer links to it.
Model files are not part of the repo and have their own (mostly non-commercial) terms, listed in `NOTICE`.

## Credits

Face landmarks: Google MediaPipe Face Landmarker. Smoothing: One-Euro filter (Casiez, Roussel & Vogel, 2012).
Colour transfer: Reinhard et al. (2001). Head pose, transform smoothing, hull masks and histogram
matching: ideas from DeepFaceLab (iperov). Async swap, fp16 model, elliptical mask: ideas from Deep-Live-Cam
(hacksider). Optional HQ swap: InsightFace (inswapper_128, buffalo_l; research use only). Poisson blending: Pérez, Gangnet & Blake (2003).
Code and design: Victoria Yefymenko.
