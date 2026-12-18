"""Sudden brake / hard jolt from the front video (app/core/incidents.py), phase A."""
import json
import math
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core import protocol as p
from app.core.incidents import IncidentDetector, Motion, MotionEstimator, road_speed
from app.main import create_app
from app.models.schemas import Settings
from tests.test_ws_flow import JPEG, _wait_for, hello

W, H, HORIZON, CAM_H, HFOV = 640, 360, 0.45, 1.3, 70.0


def ground(travelled_m: float, shift_px: int = 0) -> np.ndarray:
    """A camera 1.3 m above a flat textured road, `travelled_m` along it. Sky above the horizon.
    shift_px moves the whole picture down (a jolt)."""
    f = (W / 2) / math.tan(math.radians(HFOV) / 2)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    below = ys - HORIZON * H
    d = np.where(below > 1, CAM_H * f / np.maximum(below, 1), 0.0)  # distance of each road pixel
    z = d + travelled_m
    x = (xs - W / 2) * d / f
    tex = 0.5 + 0.25 * np.sin(z * 1.5) * np.sin(x * 1.2) + 0.25 * np.sin(z * 0.7 + x * 0.9)  # patches about 2 m
    img = np.where(below > 1, tex * 200, 230 - ys * 0.1)
    img = np.roll(img, shift_px, axis=0)
    return np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8)


def test_speed_from_a_moving_road():
    v = 12.0  # m/s = 43 km/h
    est = MotionEstimator()
    out = []
    for i in range(6):
        m = est.update(ground(v * i * 0.05), i * 0.05, HORIZON, CAM_H, HFOV, 0.05)
        if m is not None and m.speed is not None:
            out.append(m.speed)
    assert out and abs(np.median(out) - v) / v < 0.25


def test_standing_still_reads_about_zero():
    a, b = ground(5.0), ground(5.0)
    import cv2

    ga = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (320, 180))
    gb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (320, 180))
    speed, n = road_speed(ga, gb, 0.05, HORIZON, CAM_H, HFOV)
    assert n >= 8 and abs(speed) < 1.0


def test_jolt_is_a_vertical_jump_of_the_picture():
    est = MotionEstimator()
    est.update(ground(0), 0.0, HORIZON, CAM_H, HFOV, 0.05)
    m = est.update(ground(0, shift_px=36), 0.05, HORIZON, CAM_H, HFOV, 0.05)
    assert abs(m.shift - 0.1) < 0.02 and not m.cut


def test_a_different_scene_is_a_cut_not_a_jolt():
    est = MotionEstimator()
    est.update(ground(0), 0.0, HORIZON, CAM_H, HFOV, 0.05)
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    m = est.update(noise, 0.05, HORIZON, CAM_H, HFOV, Settings().motion_cut_response)
    assert m.cut and m.speed is None


def test_gap_or_time_going_back_starts_again():
    est = MotionEstimator()
    est.update(ground(0), 0.0, HORIZON, CAM_H, HFOV, 0.05)
    assert est.update(ground(1), 1.0, HORIZON, CAM_H, HFOV, 0.05) is None  # 1 s gap
    assert est.update(ground(1), 0.5, HORIZON, CAM_H, HFOV, 0.05) is None  # older picture


def test_flow_only_every_n_th_picture():
    est = MotionEstimator()
    speeds = [est.update(ground(0.6 * i), i * 0.05, HORIZON, CAM_H, HFOV, 0.05, every_n=2) for i in range(7)]
    got = [m.speed is not None for m in speeds[1:]]
    assert got == [False, True, False, True, False, True]


# ---- rules (IncidentDetector) with made-up measurements, 20 pictures per second -------------

def feed(det, speeds_kmh=None, shifts=None, t0=0.0, dt=0.05):
    n = len(speeds_kmh if speeds_kmh is not None else shifts)
    hits = []
    for i in range(n):
        v = None if speeds_kmh is None else speeds_kmh[i] / 3.6
        sh = 0.001 if shifts is None else shifts[i]
        r = det.update(Motion(t0 + i * dt, sh, 0.9, v, False, 50))
        if r:
            hits.append((round(t0 + i * dt, 2), r[0]))
    return hits


def steady_then(v0, v1, brake_s, before_s=2.0, after_s=1.0):
    n0, nb, n1 = int(before_s / 0.05), int(brake_s / 0.05), int(after_s / 0.05)
    return [v0] * n0 + [v0 + (v1 - v0) * (i + 1) / nb for i in range(nb)] + [v1] * n1


BRAKE = Settings(brake_auto=True)  # sudden brake is off by default (until phase B)


def test_hard_brake_is_found():
    hits = feed(IncidentDetector(BRAKE), steady_then(40, 10, 1.5))  # 5.6 m/s2
    assert [c for _, c in hits] == ["sudden_brake"]


def test_normal_stop_is_not():
    assert feed(IncidentDetector(BRAKE), steady_then(40, 0, 6.0)) == []  # 1.9 m/s2


def test_one_bad_reading_is_not():
    v = [40.0] * 60
    v[30] = 5.0
    assert feed(IncidentDetector(BRAKE), v) == []


def test_brake_from_walking_speed_is_not():
    assert feed(IncidentDetector(BRAKE), steady_then(12, 0, 0.6)) == []  # 5.6 m/s2 but from 12 km/h


def rough(n, level=0.004, seed=1):
    return list(np.random.default_rng(seed).uniform(-level, level, n))


def test_jolt_on_a_smooth_road_is_found():
    s = rough(60)
    s[40] = 0.06
    hits = feed(IncidentDetector(Settings()), shifts=s)
    assert [c for _, c in hits] == ["hard_jolt"]


def test_jolt_right_after_a_pothole_is_that_pothole():
    det = IncidentDetector(Settings())
    s = rough(60)
    s[40] = 0.06
    det.note_flat(1.6)  # pothole about to go under the car 0.4 s before the jolt
    assert feed(det, shifts=s) == [] and det.suppressed_jolts == 1


def test_very_big_jolt_counts_even_after_a_pothole():
    det = IncidentDetector(Settings())
    s = rough(60)
    s[40] = 0.2
    det.note_flat(1.9)
    assert [c for _, c in feed(det, shifts=s)] == ["hard_jolt"]


def test_shaky_road_needs_a_bigger_jump():
    s = rough(60, level=0.03)  # a bad road: the picture shakes all the time
    s[40] = 0.041  # over jolt_shift, but not 3 x the usual shaking (about 0.015)
    assert feed(IncidentDetector(Settings()), shifts=s) == []


def test_cut_resets_and_cooldown_holds():
    st = Settings()
    det = IncidentDetector(st)
    s = rough(60)
    s[30] = 0.06
    s[50] = 0.06  # 1 s later: same cause within incident_cause_cooldown_s
    assert len(feed(det, shifts=s)) == 1
    assert det.update(Motion(3.05, 0.0, 0.01, None, True)) is None  # a cut
    assert det._shifts == deque_empty()


def deque_empty():
    from collections import deque

    return deque()


# ---- the whole way: report -> save after incident_after_s -> `incident` message ------------

def test_reported_incident_is_saved_after_the_wait(tmp_path):
    app = create_app(enable_detector=False)
    with TestClient(app) as c:
        rt = app.state.runtime
        rt.recorder.folder = tmp_path / "incidents"
        rt.settings.incident_after_s = 0.3
        with c.websocket_connect("/ws/viewer") as viewer:
            viewer.receive_json(), viewer.receive_json()
            with c.websocket_connect("/ws/camera/front") as cam:
                cam.send_text(hello("front"))
                cam.receive_json(), cam.receive_json()
                for i in range(20):
                    cam.send_bytes(p.pack_camera_frame(i, time.time() * 1000, JPEG))
                    time.sleep(0.03)
                cam.send_text(json.dumps({"type": "ping", "t": 1}))
                cam.receive_json()
                t0 = time.time()
                rt.report_incident("sudden_brake", {"decel_mps2": 5.6})
                msg = _wait_for(viewer, lambda j: j["type"] == "incident")
                assert time.time() - t0 >= 0.3
        assert msg["cause"] == "sudden_brake" and msg["peak"] == {"decel_mps2": 5.6}
        assert c.get(f"/api/incidents/{msg['id']}").json()["cause"] == "sudden_brake"


@pytest.mark.parametrize("on", [True, False])
def test_inference_thread_hands_pictures_over_only_when_on(on):
    from types import SimpleNamespace

    from app.core.detector import Detection
    from app.core.scheduler import InferenceThread

    st = Settings(incident_auto=on)
    rt = SimpleNamespace(settings=st, pipelines={"front": SimpleNamespace(road=None)}, report_incident=lambda c, d: None)
    th = InferenceThread(rt)
    pothole = Detection("pothole", 0.8, (0.4, 0.8, 0.6, 0.95), distance_m=4.0)
    th._maybe_motion(ground(0), SimpleNamespace(capture_ts_ms=1000.0), [pothole])
    slot = th.motion._slot
    if on:
        assert slot[0].shape == (180, 320) and slot[1] == 1.0  # small grey copy, phone time in s
        assert th.motion.detector._flat_t == 1.0  # the pothole close ahead was noted
    else:
        assert slot is None


def test_motion_thread_reports_a_jolt():
    from app.core.incidents import MotionWorker

    reported = []
    w = MotionWorker(lambda: Settings(), lambda c, d: reported.append(c), lambda: HORIZON)
    w.start()
    try:
        for i in range(40):
            w.offer(ground(0, shift_px=30 if i == 30 else 0), i * 0.05)
            time.sleep(0.01)  # one picture at a time, as the camera sends them
        deadline = time.time() + 2
        while not reported and time.time() < deadline:
            time.sleep(0.01)
    finally:
        w.stop()
    assert reported == ["hard_jolt"] and w.last_ms > 0


def test_sudden_brake_is_off_by_default():
    assert Settings().brake_auto is False
    assert feed(IncidentDetector(Settings()), steady_then(40, 10, 1.5)) == []  # the same hard brake


def test_no_optical_flow_while_brakes_are_off():
    from app.core.incidents import MotionWorker

    for on in (False, True):
        w = MotionWorker(lambda: Settings(brake_auto=on, cut_brake=on, motion_every_n=1), lambda c, d: None, lambda: HORIZON)
        speeds = []
        for i in range(6):
            w.handle(ground(12 * i * 0.05), i * 0.05)
            if w.last_motion is not None:
                speeds.append(w.last_motion.speed)
        assert len(speeds) == 5
        assert any(v is not None for v in speeds) if on else all(v is None for v in speeds)
