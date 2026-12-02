"""Server tests with a stub tracker (no model needed).  Author: Victoria Yefymenko"""
import cv2, numpy as np
from skimage import data
import simulator.app as A
from tests.synthetic import tutte_mesh


class Stub:
    def track(self, img, t): return tutte_mesh((img.shape[1] // 2, img.shape[0] // 2), (80, 100))
    def detect_still(self, img): return tutte_mesh((img.shape[1] // 2, img.shape[0] // 2), (80, 100))


def _jpg():
    return cv2.imencode(".jpg", cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR))[1].tobytes()


def setup_function():
    A._tracker = Stub()


def test_consent_is_enforced():
    c = A.app.test_client()
    assert c.post("/api/frame", data=_jpg()).status_code == 403
    tok = c.post("/api/consent").get_json()["token"]
    r = c.post("/api/frame?smile=1", data=_jpg(), headers={"X-Consent-Token": tok})
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.headers["X-Face"] == "1"


def test_reference_then_swap():
    c = A.app.test_client(); h = {"X-Consent-Token": c.post("/api/consent").get_json()["token"]}
    assert c.post("/api/reference", data=_jpg(), headers=h).status_code == 200
    assert c.post("/api/frame?mode=swap", data=_jpg(), headers=h).status_code == 200
    assert c.delete("/api/reference", headers=h).status_code == 200
