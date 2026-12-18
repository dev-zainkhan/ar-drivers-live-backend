"""Per-camera horizon for the distance to potholes and speed breakers (item 6, 2026-12-09)."""
import sqlite3

import pytest

from app.core.road_objects import ground_distance_m
from app.core.scheduler import flat_horizon
from app.models.schemas import Settings
from app.storage.db import Database


def test_default_is_045_for_every_camera():
    s = Settings()
    assert s.horizon_y == {"front": 0.45, "left": 0.45, "right": 0.45, "back": 0.45}
    assert flat_horizon(s, "front") == 0.45


def test_clean_test_pothole_is_near_with_the_right_horizon():
    box = (0.44, 0.64, 0.67, 0.761)  # wr0x (8): pothole right in front of the car, 1376 x 768
    far = ground_distance_m(box, 1376, 768, 0.725, 1.3, 70)  # old: top of the Lane setup trapezoid
    near = ground_distance_m(box, 1376, 768, flat_horizon(Settings(), "front"), 1.3, 70)
    assert far > 40 and 4 < near < 7


def test_out_of_range_is_refused():
    with pytest.raises(ValueError):
        Settings(horizon_y={"front": 1.2, "left": 0.45, "right": 0.45, "back": 0.45})


def test_saved_and_loaded(tmp_path):
    db = Database(tmp_path / "s.db")
    db.init()
    s = Settings(horizon_y={"front": 0.41, "left": 0.45, "right": 0.45, "back": 0.52})
    db.save_settings(s)
    assert db.load_settings().horizon_y == s.horizon_y


def test_old_database_gets_the_column(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE cameras (name TEXT PRIMARY KEY, checks_per_second REAL NOT NULL, is_on INTEGER NOT NULL)")
        con.execute("INSERT INTO cameras VALUES ('front', 20, 1)")
        con.execute("CREATE TABLE advanced_settings (name TEXT PRIMARY KEY, value REAL NOT NULL, unit TEXT, description TEXT)")
        con.execute("INSERT INTO advanced_settings VALUES ('flat_horizon', 0.5, '', '')")
    db = Database(path)
    db.init()
    assert db.load_settings().horizon_y["front"] == 0.45
    with sqlite3.connect(path) as con:
        assert con.execute("SELECT COUNT(*) FROM advanced_settings WHERE name = 'flat_horizon'").fetchone()[0] == 0


# ---- Lane setup sets horizon_y and camera_height_m (2026-12-09): their effect end to end ----

def _pothole_distance(settings):
    """Run the inference thread's own road-objects step with a fake model; return the distance."""
    from types import SimpleNamespace

    import numpy as np

    from app.core.detector import Detection
    from app.core.scheduler import InferenceThread

    class FakeModel:
        extra = object()

        def predict_extra(self, images):
            return [[Detection("pothole", 0.8, (0.44, 0.64, 0.67, 0.761))]]

    rt = SimpleNamespace(settings=settings, detector=FakeModel(), report_incident=lambda c, d: None)
    th = InferenceThread(rt)
    dets = th._extra_dets("front", np.zeros((768, 1376, 3), np.uint8), now=1.0)
    return dets[0].distance_m


def test_horizon_y_moves_the_pothole_distance():
    near = _pothole_distance(Settings())  # default 0.45
    lower = _pothole_distance(Settings(horizon_y={"front": 0.6, "left": 0.45, "right": 0.45, "back": 0.45}))
    assert 4 < near < 7
    assert lower > near * 1.5  # horizon closer to the pothole = the pothole is farther away
    other_camera = _pothole_distance(Settings(horizon_y={"front": 0.45, "left": 0.45, "right": 0.45, "back": 0.6}))
    assert other_camera == near  # only the front camera's own horizon counts


def test_camera_height_scales_the_distance():
    base = _pothole_distance(Settings())
    high = _pothole_distance(Settings(camera_height_m=2.6))
    assert high == pytest.approx(base * 2, rel=1e-6)


def test_patch_one_camera_horizon_keeps_the_others():
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app(enable_detector=False)) as c:
        r = c.patch("/api/settings", json={"horizon_y": {"left": 0.55}, "camera_height_m": 1.2})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["horizon_y"]["left"] == 0.55 and j["horizon_y"]["front"] == 0.45 and j["camera_height_m"] == 1.2
        assert c.patch("/api/settings", json={"horizon_y": {"left": 0.99}}).status_code == 400
        assert c.patch("/api/settings", json={"camera_height_m": 9}).status_code == 400


def test_cpu_threads_are_set_from_settings():
    import cv2

    from app.core.scheduler import set_cpu_threads
    from app.models.schemas import Settings

    before = cv2.getNumThreads()
    try:
        set_cpu_threads(Settings(cv_threads=1, torch_threads=0))
        assert cv2.getNumThreads() == 1
    finally:
        cv2.setNumThreads(before)
    assert Settings().cv_threads == 1 and Settings().torch_threads == 2
