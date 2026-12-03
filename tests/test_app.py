# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Server tests with a stub face tracker (no webcam or model needed).

Author: Victoria Yefymenko -- ENGL 119 Section 003
Run:  python -m pytest -q tests

These check the ethics rules are enforced by the SERVER, not just the web page:
no token without explicit 18+ consent, no frames without a token, and the
"Next visitor" button really forgets the reference photo.
"""
import cv2
import simulator.app as A
from tests.synthetic import tutte_mesh, sample_frame

CONSENT = {"adult": True, "consent": True}


class Stub:
    """Pretends to be MediaPipe: always 'finds' a synthetic face in the middle of the image."""
    def track(self, img, t): return tutte_mesh((img.shape[1] // 2, img.shape[0] // 2), (80, 100))
    def detect_still(self, img): return tutte_mesh((img.shape[1] // 2, img.shape[0] // 2), (80, 100))


def _jpg():
    return cv2.imencode(".jpg", sample_frame())[1].tobytes()


def _token(c):
    return c.post("/api/consent", json=CONSENT).get_json()["token"]


def setup_function():
    A._tracker = Stub()
    A._engine.set_reference(None)


def test_consent_is_enforced():
    c = A.app.test_client()
    assert c.post("/api/frame", data=_jpg()).status_code == 403
    tok = _token(c)
    r = c.post("/api/frame?smile=1", data=_jpg(), headers={"X-Consent-Token": tok})
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.headers["X-Face"] == "1"


def test_consent_needs_explicit_adult_and_agreement():
    c = A.app.test_client()
    assert c.post("/api/consent").status_code == 400                                  # no answers
    assert c.post("/api/consent", json={"adult": True}).status_code == 400            # not agreed
    assert c.post("/api/consent", json={"adult": "yes", "consent": True}).status_code == 400
    assert c.post("/api/consent", json=CONSENT).status_code == 200


def test_reference_then_swap():
    c = A.app.test_client(); h = {"X-Consent-Token": _token(c)}
    assert c.post("/api/reference", data=_jpg()).status_code == 403                   # needs token
    assert c.post("/api/reference", data=_jpg(), headers=h).status_code == 200
    assert c.post("/api/frame?mode=swap", data=_jpg(), headers=h).status_code == 200
    assert c.delete("/api/reference", headers=h).status_code == 200


def test_end_session_forgets_reference_and_revokes_token():
    c = A.app.test_client(); h = {"X-Consent-Token": _token(c)}
    c.post("/api/reference", data=_jpg(), headers=h)
    assert A._engine.reference is not None
    assert c.post("/api/session/end", headers=h).status_code == 200
    assert A._engine.reference is None
    assert c.post("/api/frame", data=_jpg(), headers=h).status_code == 403            # token revoked


def test_bad_slider_values_are_clamped_not_crashing():
    c = A.app.test_client(); h = {"X-Consent-Token": _token(c)}
    r = c.post("/api/frame?smile=nan&eyes=1e9&jaw=abc&mode=evil", data=_jpg(), headers=h)
    assert r.status_code == 200
    p = A._params({"smile": "nan", "eyes": "1e9", "jaw": "abc", "mode": "evil"})
    assert p.smile == 0.0 and p.eyes == 1.0 and p.jaw == 0.0 and p.mode == "forge"


def test_server_binds_to_localhost_only():
    import inspect
    assert inspect.signature(A.main).parameters["host"].default == "127.0.0.1"


def test_page_is_the_minimal_two_panel_layout():
    html = A.app.test_client().get("/").data.decode()
    assert 'id="agree"' in html and "consenting adults only" in html       # consent before camera
    assert 'id="live"' in html and 'id="out"' in html and "SYNTHETIC" in html
    panels = html.split('id="lab"')[0]               # the two main panels and their controls
    assert 'type="range"' not in panels and 'id="mode"' not in html        # no sliders, no mode switch
    assert html.index('class="stage"') < html.index('id="lab"')           # safeguards sit BELOW the panels


def test_redesigned_page_has_the_lab_controls_and_no_outside_requests():
    """Every Lab control is on the page, and no page file loads anything from outside."""
    import re
    from pathlib import Path
    c = A.app.test_client()
    html = c.get("/").data.decode()
    for i in ("boothMode", "storyBtn", "detThr", "hashThr", "wmStep", "budget", "stack", "startQuiz",
              "C-det", "C-wm", "C-hash", "C-all", "policy", "consentChip"):
        assert f'id="{i}"' in html, i
    for q in ("crude", "standard", "high"):
        assert f'value="{q}"' in html
    for a in ("jpeg", "resize", "crop", "blur", "noise", "gamma", "colour", "lsb", "reencode"):
        assert f'data-a="{a}"' in html
    static = Path(A.__file__).resolve().parent / "static"
    for f in static.glob("*.*"):
        text = f.read_text(errors="ignore")
        urls = re.findall(r"https?://[^\s\"')]+", text)
        assert all(u.startswith("http://www.w3.org/") for u in urls), (f.name, urls)   # SVG namespace only
        assert c.get(f"/static/{f.name}").status_code == 200
