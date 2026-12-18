"""Per-camera frame rate and size, live config updates, and distance calibration (2026-12-18)."""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core import protocol as p
from app.core.detector import Detection
from app.core.distance import estimate_distance_m, hfov_from_known_distance
from app.main import create_app
from app.models.schemas import Settings, stream_for

JPEG = cv2.imencode(".jpg", np.full((360, 640, 3), 128, np.uint8))[1].tobytes()


def hello(pos):
    return '{"type": "hello", "position": "%s", "client": "test"}' % pos


class CarAhead:
    """A car whose box is 72 px of a 360 px picture: 10.0 m with the 67 degree default."""
    device = "fake"
    last_infer_ms = 1.0

    def warmup(self):
        pass

    def predict(self, images):
        return [[Detection("car", 0.9, (0.4, 0.5, 0.6, 0.7))] for _ in images]


def test_each_camera_gets_its_own_frame_rate_and_size():
    s = Settings()
    assert (stream_for(s, "front").fps, stream_for(s, "front").width) == (30, 960)
    assert stream_for(s, "back").fps == 15 and stream_for(s, "left").fps == 12
    with TestClient(create_app(enable_detector=False)) as c:
        for cam, fps, w in (("front", 30, 960), ("left", 12, 640)):
            with c.websocket_connect(f"/ws/camera/{cam}") as ws:
                ws.send_text(hello(cam))
                assert ws.receive_json()["type"] == "ack"
                cfg = ws.receive_json()
                assert cfg["type"] == "config" and (cfg["fps"], cfg["width"]) == (fps, w)
                assert cfg["adaptive"] == {"on": True, "rtt_ms": 400}


def test_a_changed_frame_rate_reaches_the_phone_at_once_and_is_saved():
    with TestClient(create_app(enable_detector=False)) as c:
        with c.websocket_connect("/ws/camera/back") as ws:
            ws.send_text(hello("back"))
            ws.receive_json(), ws.receive_json()
            r = c.patch("/api/settings", json={"camera_stream": {"back": {"fps": 20, "width": 640, "height": 360}}})
            assert r.status_code == 200
            cfg = ws.receive_json()
            assert cfg["type"] == "config" and cfg["fps"] == 20
        assert c.get("/api/settings").json()["camera_stream"]["back"]["fps"] == 20
    # a new server on the same database keeps it
    with TestClient(create_app(enable_detector=False)) as c:
        assert c.get("/api/settings").json()["camera_stream"]["back"]["fps"] == 20
        assert c.get("/api/settings").json()["camera_stream"]["front"]["width"] == 960


def test_too_high_frame_rate_is_refused():
    with TestClient(create_app(enable_detector=False)) as c:
        r = c.patch("/api/settings", json={"camera_stream": {"front": {"fps": 60, "width": 640, "height": 360}}})
        assert r.status_code == 400


def test_view_angle_from_a_known_distance_round_trips():
    for hfov in (55.0, 67.0, 80.0):
        d = estimate_distance_m((0, 0.3, 0.1, 0.5), "car", 640, 360, hfov, {"car": 1.5}, 4)
        assert hfov_from_known_distance(0.2 * 360, 1.5, d, 640, 360) == pytest.approx(hfov)
    with pytest.raises(ValueError):
        hfov_from_known_distance(0, 1.5, 10, 640, 360)


def _stream_front(c, n=30):
    with c.websocket_connect("/ws/camera/front") as cam:
        cam.send_text(hello("front"))
        cam.receive_json(), cam.receive_json()
        for i in range(n):
            cam.send_bytes(p.pack_camera_frame(i, time.time() * 1000, JPEG))
            time.sleep(0.02)
        return c.post("/api/calibrate/distance", json={"camera": "front", "real_distance_m": 8, "apply": True})


def test_calibration_with_a_car_at_a_measured_distance():
    settings = Settings(det_fps={"front": 50, "back": 10, "left": 8, "right": 8})
    app = create_app(settings=settings, enable_detector=True, detector_factory=lambda s: CarAhead())
    with TestClient(app) as c:
        r = _stream_front(c).json()
        assert r["cls"] == "car" and r["box_height_px"] == pytest.approx(72, abs=0.5)
        assert r["distance_before_m"] == pytest.approx(10.0, abs=0.1)
        assert r["ok"] and r["applied"] and r["hfov_deg"] > 67  # really nearer -> wider view than thought
        assert c.get("/api/settings").json()["hfov_deg"] == r["hfov_deg"]
        d = estimate_distance_m((0.4, 0.5, 0.6, 0.7), "car", 640, 360, r["hfov_deg"], {"car": 1.5}, 4)
        assert d == pytest.approx(8.0, abs=0.05)


def test_calibration_needs_something_in_view():
    with TestClient(create_app(enable_detector=False)) as c:
        r = c.post("/api/calibrate/distance", json={"camera": "front", "real_distance_m": 10})
        assert r.status_code == 409 and r.json()["error"]["code"] == "NOTHING_TO_MEASURE"
        assert c.post("/api/calibrate/distance", json={"camera": "front", "real_distance_m": 0}).status_code == 400
        assert c.post("/api/calibrate/distance", json={"camera": "top", "real_distance_m": 5}).status_code == 400
