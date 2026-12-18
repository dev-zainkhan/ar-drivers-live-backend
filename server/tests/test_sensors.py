"""Phase B (2026-12-09): the front phone's own motion sensors and GPS speed (`motion` message).

The phone in these tests hangs on the windscreen in landscape, screen to the driver: gravity is
along its x axis and the car's length along its z axis (braking pushes towards the screen, +z)."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.core.incidents import IncidentDetector, MotionWorker, SensorBatch, SensorSample, parse_motion
from app.main import create_app
from app.models.schemas import Settings

G = 9.81
UP = (G, 0.0, 0.0)  # gravity reading of the mounted phone


def sample(t, up=0.0, along=0.0, grav=UP):
    """Acceleration without gravity: `up` along gravity, `along` the car (+ = braking)."""
    return SensorSample(t, (up, 0.0, along), grav)


def run(det, samples, speed=None, speed_t=None):
    return det.update_sensors(SensorBatch(samples, speed, speed_t))


# ---- parsing: broken values are dropped quietly --------------------------------------------

def test_parse_a_good_message():
    b = parse_motion({"type": "motion", "samples": [[1000, 0.1, 0.2, 0.3, 9.9, 0.2, 0.3], [1016, 0, 0, 1]],
                      "speed_mps": 12.5, "speed_t": 990})
    assert len(b.samples) == 2
    assert b.samples[0].t == 1.0 and b.samples[0].grav == pytest.approx((9.8, 0.0, 0.0))
    assert b.samples[1].grav is None  # no "including gravity" part
    assert b.speed == 12.5 and b.speed_t == 0.99


@pytest.mark.parametrize("bad", [
    {"samples": "x"},
    {"samples": [[1000, "a", 0, 0]]},
    {"samples": [[1000, 0, 0]]},  # too short
    {"samples": [[1000, 1e9, 0, 0]]},  # 100 million m/s2: broken
    {"samples": [[float("nan"), 0, 0, 0]]},
    {"samples": [[1000, True, 0, 0]]},
    {"speed_mps": -3, "speed_t": 1000},
    {"speed_mps": 500, "speed_t": 1000},
    {},
])
def test_broken_messages_give_nothing(bad):
    assert parse_motion({"type": "motion", **bad}) is None


def test_good_samples_survive_next_to_broken_ones():
    b = parse_motion({"samples": [[1000, "a", 0, 0], [1016, 0, 0, 1, 9.8, 0, 1], None, [1032, 0, 0, 2]]})
    assert [round(s.t, 3) for s in b.samples] == [1.016, 1.032]


# ---- hard jolt from the accelerometer ------------------------------------------------------

def test_up_down_jerk_is_a_jolt_and_a_small_one_is_not():
    det = IncidentDetector(Settings())
    assert run(det, [sample(1.0, up=0.5 * G)]) is None
    hit = run(det, [sample(1.1, up=1.3 * G)])
    assert hit[0] == "hard_jolt" and hit[1] == {"accel_g": 1.3, "source": "accelerometer"}


def test_jolt_on_a_pothole_is_that_pothole_but_a_crash_counts():
    det = IncidentDetector(Settings())
    det.note_flat(5.0)
    assert run(det, [sample(5.5, up=1.5 * G)]) is None
    assert det.suppressed_jolts == 1
    hit = run(det, [sample(5.6, up=3.0 * G)])  # crash_g 2.5
    assert hit[0] == "hard_jolt" and hit[1]["accel_g"] == 3.0


# ---- sudden brake from the accelerometer and from GPS (brake_auto stays off) ---------------

def test_hard_brake_from_the_accelerometer_with_brake_auto_off():
    s = Settings()
    assert s.brake_auto is False and s.sensor_brake is True
    det = IncidentDetector(s)
    hits = [run(det, [sample(10 + i / 60, along=5.5)]) for i in range(40)]  # 0.66 s at 5.5 m/s2
    found = [h for h in hits if h]
    assert len(found) == 1 and found[0][0] == "sudden_brake" and found[0][1]["source"] == "accelerometer"


def test_short_knock_or_other_direction_is_not_a_brake():
    det = IncidentDetector(Settings())
    assert not any(run(det, [sample(10 + i / 60, along=6.0)]) for i in range(6))  # 0.1 s
    det = IncidentDetector(Settings(sensor_axis_sign=-1))  # this phone reports the axis the other way
    assert not any(run(det, [sample(20 + i / 60, along=6.0)]) for i in range(60))
    det = IncidentDetector(Settings(sensor_brake=False))
    assert not any(run(det, [sample(30 + i / 60, along=6.0)]) for i in range(60))


def test_brake_from_gps_speed():
    det = IncidentDetector(Settings())
    speeds = [15, 15, 15, 10, 5]  # m/s, one fix a second: 5 m/s2 from 54 km/h
    hits = [run(det, [], speed=v, speed_t=100 + i) for i, v in enumerate(speeds)]
    found = [h for h in hits if h]
    assert found and found[0][0] == "sudden_brake"
    assert found[0][1]["source"] == "gps" and found[0][1]["speed_before_kmh"] == 54


def test_gentle_stop_from_gps_is_not():
    det = IncidentDetector(Settings())
    speeds = [15, 14, 13, 12, 11, 10, 9]  # 1 m/s2
    assert not any(run(det, [], speed=v, speed_t=100 + i) for i, v in enumerate(speeds))


# ---- the thread and the camera socket ------------------------------------------------------

def test_motion_thread_handles_sensors():
    reported = []
    w = MotionWorker(lambda: Settings(), lambda c, d: reported.append((c, d)), lambda: 0.45)
    w.start()
    try:
        w.offer_sensors(SensorBatch([sample(1.0, up=1.5 * G)]))
        end = time.time() + 2
        while not reported and time.time() < end:
            time.sleep(0.01)
    finally:
        w.stop()
    assert reported and reported[0][0] == "hard_jolt"


def test_camera_socket_takes_motion_and_ignores_rubbish():
    app = create_app(enable_detector=False)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/camera/front") as cam:
            cam.send_text(json.dumps({"type": "hello", "position": "front", "client": "test"}))
            cam.receive_json(), cam.receive_json()
            cam.send_text(json.dumps([1, 2, 3]))  # not a message object
            cam.send_text(json.dumps({"type": "motion", "samples": "rubbish"}))
            cam.send_text(json.dumps({"type": "ping", "t": 1}))
            assert cam.receive_json()["type"] == "pong"  # still connected
            assert c.get("/api/status").json()["cameras"]["front"]["sensors"] is False
            cam.send_text(json.dumps({"type": "motion", "samples": [[time.time() * 1000, 0, 0, 0.1, 9.8, 0, 0.1]]}))
            cam.send_text(json.dumps({"type": "ping", "t": 2}))
            cam.receive_json()
            assert c.get("/api/status").json()["cameras"]["front"]["sensors"] is True


# ---- HTTPS (off by default): the certificate tool ------------------------------------------

def test_certificate_names_the_laptop_addresses(tmp_path):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tools"))
    import make_cert

    assert make_cert.san(["192.168.1.5", "localhost", "192.168.1.5"]) == "IP:192.168.1.5,DNS:localhost"
    args = make_cert.openssl_args("openssl", ["10.0.0.2"], tmp_path / "c.pem", tmp_path / "k.pem")
    assert "subjectAltName=IP:10.0.0.2" in args and "-nodes" in args
    openssl = make_cert.find_openssl()
    if openssl is None:
        pytest.skip("no openssl on this machine")
    import subprocess
    subprocess.run(make_cert.openssl_args(openssl, ["127.0.0.1"], tmp_path / "c.pem", tmp_path / "k.pem"),
                   check=True, capture_output=True)
    import ssl
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(tmp_path / "c.pem", tmp_path / "k.pem")  # uvicorn loads it the same way


def test_https_is_off_by_default():
    bat = (__import__("pathlib").Path(__file__).resolve().parents[2] / "run_server.bat").read_text()
    first_run = bat.split(":https")[0]
    assert "--port 8000" in first_run and "ssl" not in first_run.split("goto https")[1]
