"""Our own model's classes: names, flat-ground distance, and their warnings (front camera)."""
import time

from app.core.detector import Detection
from app.core.road_objects import ground_distance_m, map_class, sign_label
from app.core.scheduler import flat_horizon
from app.core.tracker import CameraTracker
from app.core.warnings import WarningEngine
from app.models.schemas import Settings


def test_sign_names_are_readable():
    assert sign_label("forb_speed_over_40") == "Speed limit 40"
    assert sign_label("warn_children") == "Children crossing"
    assert sign_label("forb_u_turn") == "No U-turn"
    assert sign_label("warn_something_new") == "Something new"
    assert map_class("pothole") == ("pothole", None)
    assert map_class("speed_breaker") == ("speed breaker", None)
    assert map_class("prio_stop") == ("stop sign", None)
    assert map_class("forb_no_entry") == ("road sign", "No entry")


def test_flat_ground_distance():
    # 640 px wide, 70 degree view: focal ~457 px. Camera 1.3 m high, horizon at 0.45.
    d = ground_distance_m((0.4, 0.6, 0.6, 0.7), 640, 360, 0.45, 1.3, 70)
    assert 6 < d < 7.5  # bottom 0.25 x 360 = 90 px under the horizon -> 1.3 * 457 / 90 = 6.6 m
    assert ground_distance_m((0.4, 0.3, 0.6, 0.4), 640, 360, 0.45, 1.3, 70) is None  # above the horizon
    assert flat_horizon(Settings(), "front") == 0.45  # its own setting, not the Lane setup top
    assert flat_horizon(Settings(horizon_y={"front": 0.4, "left": 0.45, "right": 0.45, "back": 0.5}), "back") == 0.5


def run(cls, distance=None, label=None, real_h=None, bottom=0.8, cx=0.5, camera="front"):
    s = Settings(road_auto=True, road_filter=True)  # road filtering on (off by default)
    tr, en = CameraTracker(s), WarningEngine(camera, s)
    for i in range(4):
        t = time.time()
        d = Detection(cls, 0.9, (cx - 0.05, bottom - 0.05, cx + 0.05, bottom), label=label, distance_m=distance)
        levels, _ = en.update(tr.update([d], i * 0.05, 640, 360), t)
    return next(iter(levels.values())), en.state


def test_pothole_close_is_orange_far_is_yellow():
    level, state = run("pothole", distance=10)
    assert level == "danger" and state.codes == ["POTHOLE"] and state.text == "Pothole, 10 m"
    assert run("pothole", distance=28)[0] == "caution"
    assert run("pothole", distance=10, cx=0.03)[0] == "none"  # beside the road (footpath)


def test_speed_breaker_is_yellow():
    level, state = run("speed breaker", distance=10)
    assert level == "caution" and state.codes == ["SPEED_BREAKER"]


def test_road_sign_is_blue_info_with_its_words():
    level, state = run("road sign", distance=12, label="Speed limit 40")
    assert level == "info" and state.codes == ["ROAD_SIGN"] and state.text == "Speed limit 40"
    assert run("road sign", distance=12, label="No entry", camera="back")[0] == "none"
