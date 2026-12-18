"""Ignore regions: a part of a camera's picture (our own dashboard or bonnet) where detections are dropped."""
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.detector import Detection
from app.core.scheduler import drop_ignored, ignore_region
from app.main import create_app
from app.models.schemas import Region, Settings
from app.storage.db import Database

BONNET = {"x1": 0.0, "y1": 0.85, "x2": 1.0, "y2": 1.0}


def det(box, cls="car"):
    return Detection(cls, 0.9, box)


def test_default_ignores_nothing():
    s = Settings()
    assert s.ignore_regions == {"front": None, "left": None, "right": None, "back": None}
    dets = [det((0.4, 0.9, 0.6, 1.0))]
    assert drop_ignored(dets, s.ignore_regions["front"]) == dets


def test_box_mostly_inside_is_dropped_others_kept():
    region = Region(**BONNET)
    bonnet = det((0.1, 0.88, 0.9, 1.0))  # all inside
    close_car = det((0.3, 0.5, 0.7, 1.0))  # reaches the bottom, but only 30 % inside: kept
    far_car = det((0.45, 0.4, 0.55, 0.5))
    assert drop_ignored([bonnet, close_car, far_car], region) == [close_car, far_car]


def test_min_inside_is_the_limit():
    region = Region(**BONNET)
    half = det((0.4, 0.8, 0.6, 0.9))  # 50 % inside
    assert drop_ignored([half], region, min_inside=0.8) == [half]
    assert drop_ignored([half], region, min_inside=0.5) == []


# ---- our own car's body in the side cameras (item 4) ----------------------------------------

def test_side_cameras_ignore_our_own_car_by_default():
    s = Settings()
    assert s.side_camera_facing == "rear"
    assert ignore_region(s, "left") == Region(x1=0, y1=0.1, x2=0.35, y2=1)  # looking back: body at the left edge
    assert ignore_region(s, "right") == Region(x1=0.65, y1=0.1, x2=1, y2=1)
    assert ignore_region(s, "front") is None and ignore_region(s, "back") is None
    s.side_camera_facing = "forward"
    assert ignore_region(s, "left").x1 == 0.65 and ignore_region(s, "right").x2 == 0.35


def test_own_car_box_is_dropped_but_a_car_alongside_is_kept():
    s = Settings()
    own_door = det((0.0, 0.3, 0.3, 1.0))  # our own door / body seen as a "car"
    alongside = det((0.25, 0.35, 0.75, 0.9))  # a real car in the next lane, touching our body area
    far_behind = det((0.5, 0.45, 0.6, 0.55))
    kept = drop_ignored([own_door, alongside, far_behind], ignore_region(s, "left"), s.ignore_min_inside)
    assert kept == [alongside, far_behind]
    right_own = det((0.7, 0.2, 1.0, 1.0))
    assert drop_ignored([right_own], ignore_region(s, "right"), s.ignore_min_inside) == []


def test_own_ignore_region_wins_and_width_zero_switches_it_off():
    s = Settings(ignore_regions={"left": {"x1": 0.0, "y1": 0.8, "x2": 1.0, "y2": 1.0}})
    assert ignore_region(s, "left") == Region(x1=0, y1=0.8, x2=1, y2=1)
    s = Settings(side_own_car_width=0)
    assert ignore_region(s, "left") is None


def test_side_camera_facing_is_saved(temp_database):
    db = Database(temp_database)
    db.init()
    s = db.load_settings()
    assert s.side_camera_facing == "rear"
    s.side_camera_facing = "forward"
    db.save_settings(s)
    assert db.load_settings().side_camera_facing == "forward"
    with pytest.raises(ValidationError):
        Settings(side_camera_facing="up")


@pytest.mark.parametrize("bad", [
    {"x1": 0.5, "y1": 0.8, "x2": 0.4, "y2": 1.0},  # x2 < x1
    {"x1": 0.0, "y1": 0.9, "x2": 1.0, "y2": 0.9},  # empty
    {"x1": -0.1, "y1": 0.8, "x2": 1.0, "y2": 1.0},  # outside 0..1
    {"x1": 0.0, "y1": 0.8, "x2": 1.2, "y2": 1.0},
])
def test_bad_regions_are_refused(bad):
    with pytest.raises(ValidationError):
        Region(**bad)


def test_unknown_camera_is_refused():
    with pytest.raises(ValidationError):
        Settings(ignore_regions={"roof": BONNET})


def test_database_round_trip(temp_database):
    db = Database(temp_database)
    db.init()
    s = db.load_settings()
    s.ignore_regions["front"] = Region(**BONNET)
    db.save_settings(s)
    back = db.load_settings()
    assert back.ignore_regions["front"] == Region(**BONNET)
    assert back.ignore_regions["back"] is None
    s.ignore_regions["front"] = None  # clearing it removes the row
    db.save_settings(s)
    assert db.load_settings().ignore_regions["front"] is None
    assert db.table_counts()["ignore_areas"] == 0


def test_patch_settings_sets_and_clears_a_region():
    with TestClient(create_app(enable_detector=False)) as c:
        r = c.patch("/api/settings", json={"ignore_regions": {"front": BONNET}})
        assert r.status_code == 200, r.text
        assert r.json()["ignore_regions"]["front"] == BONNET
        assert r.json()["ignore_regions"]["left"] is None
        assert c.get("/api/settings").json()["ignore_regions"]["front"] == BONNET
        bad = c.patch("/api/settings", json={"ignore_regions": {"front": {"x1": 0.5, "y1": 0.9, "x2": 0.2, "y2": 1}}})
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "INVALID_SETTING"
        r = c.patch("/api/settings", json={"ignore_regions": {"front": None}})
        assert r.json()["ignore_regions"]["front"] is None


def test_old_database_gets_side_camera_facing(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE general_settings (id INTEGER PRIMARY KEY, voice_on INTEGER NOT NULL, beep_on INTEGER NOT NULL, "
                    "voice_volume INTEGER NOT NULL, speech_speed REAL NOT NULL, mirror_on INTEGER NOT NULL, updated_at TEXT NOT NULL)")
        con.execute("INSERT INTO general_settings VALUES (1, 1, 0, 70, 1.0, 0, 'x')")
    db = Database(path)
    db.init()
    s = db.load_settings()
    assert s.side_camera_facing == "rear" and s.volume == 0.7  # the old row is kept
