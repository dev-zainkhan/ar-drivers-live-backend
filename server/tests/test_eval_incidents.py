"""tools/eval_incidents.py: made-up brakes and jolts on a synthetic moving road are found,
and plain driving gives no incident (the whole chain: pictures -> MotionEstimator -> rules)."""
import sys
from pathlib import Path

import cv2

from app.models.schemas import Settings
from tests.test_incidents import HORIZON, ground

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_incidents as ev  # noqa: E402

FPS = 20
V = 11.0  # m/s, about 40 km/h


def drive(seconds=12):
    return [(i / FPS, ground(V * i / FPS)) for i in range(int(seconds * FPS))]


def test_plain_driving_has_no_incident():
    r = ev.run(iter(drive()), Settings(), HORIZON)
    assert r["incidents"] == [] and 30 < r["speed_kmh"]["median"] < 50


def test_made_up_brake_is_found():
    clip = ev.braked(drive(), 120, FPS)
    r = ev.run(iter(clip), Settings(), HORIZON)
    assert [h["cause"] for h in r["incidents"]] == ["sudden_brake"]


def test_made_up_jolt_is_found():
    clip = ev.jolted(drive(), 120, FPS)
    r = ev.run(iter(clip), Settings(), HORIZON)
    assert [h["cause"] for h in r["incidents"]] == ["hard_jolt"]


def test_pictures_follow_the_video_clock(tmp_path):
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180))
    for i in range(60):
        w.write(cv2.resize(ground(i * 0.3), (320, 180)))
    w.release()
    got = list(ev.pictures(path, 20))
    assert 38 <= len(got) <= 41 and got[0][1].shape == (360, 640, 3)
    assert abs((got[-1][0] - got[0][0]) - 1.95) < 0.1
