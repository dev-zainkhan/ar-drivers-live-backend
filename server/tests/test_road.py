"""Automatic road area (app/core/road.py): mask clean-up, on-road checks, warnings, overlay."""
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from app.core import protocol as p
from app.core.detector import Detection
from app.core.road import GRID_H, GRID_W, RoadMask, clean_mask, outline
from app.core.tracker import CameraTracker
from app.core.warnings import WarningEngine, on_road
from app.main import create_app
from app.models.schemas import Settings
from tests.test_warnings import box_for
from tests.test_ws_flow import JPEG, hello


def lower_half_road(t=None) -> RoadMask:
    """Road in the middle of the lower half of the picture (x 0.3..0.7, y 0.6..1)."""
    g = np.zeros((GRID_H, GRID_W), bool)
    g[int(0.6 * GRID_H) :, int(0.3 * GRID_W) : int(0.7 * GRID_W)] = True
    return RoadMask(grid=g, t=time.time() if t is None else t, polygons=outline(g))


def test_clean_mask_fills_car_holes_and_drops_specks():
    raw = np.zeros((360, 640), bool)
    raw[200:360, 150:500] = True
    raw[250:270, 300:320] = False  # a car standing on the road leaves a small hole
    raw[10:14, 10:14] = True  # a tiny speck in the sky
    g = clean_mask(raw, min_area=0.01)
    assert g.shape == (GRID_H, GRID_W)
    assert g[int(260 / 360 * GRID_H), int(310 / 640 * GRID_W)]  # hole filled
    assert not g[:5, :5].any()  # speck removed


def test_outline_is_normalised_polygons():
    polys = lower_half_road().polygons
    assert len(polys) == 1 and len(polys[0]) >= 3
    xs = [x for x, _ in polys[0]]
    ys = [y for _, y in polys[0]]
    assert 0.25 <= min(xs) and max(xs) <= 0.75 and min(ys) >= 0.55 and max(ys) <= 1.0


def test_contains_looks_just_below_the_vehicle():
    road = lower_half_road()
    # a car ahead stands on the road: its bottom edge is just above visible road
    assert road.contains(0.5, 0.58, side=0.03, below=0.05)
    # a parked car on the footpath, left of the road
    assert not road.contains(0.15, 0.9, side=0.03, below=0.05)
    # a car up in the sky / buildings
    assert not road.contains(0.5, 0.3, side=0.03, below=0.05)


def test_on_road_uses_the_mask_when_fresh_else_the_lane():
    s = Settings(road_auto=True, road_filter=True)  # road filtering on (off by default)
    now = time.time()
    road = lower_half_road(now)
    off_road = (0.05, 0.6, 0.2, 0.95)  # left edge: inside the hand-made road area, not on the model's road
    assert on_road(s, "front", off_road)  # lane-based area (old way) says yes
    assert not on_road(s, "front", off_road, road, now)  # road model says no
    assert on_road(s, "front", off_road, lower_half_road(now - 10), now)  # too old: lane again
    s.road_auto = False
    assert on_road(s, "front", off_road, road, now)  # switched off: lane again


def test_side_cameras_ignore_the_road_model():
    s = Settings(road_auto=True, road_filter=True)  # road filtering on (off by default)
    now = time.time()
    assert on_road(s, "left", (0.05, 0.6, 0.2, 0.95), lower_half_road(now), now)


def run_engine(cx, road, cls="car", real_h=1.5, distance=6):
    s = Settings(road_auto=True, road_filter=True)  # road filtering on (off by default)
    tr, en = CameraTracker(s), WarningEngine("front", s)
    en.road = road
    level = "none"
    for i in range(6):
        t = time.time()
        levels, _ = en.update(tr.update([Detection(cls, 0.9, box_for(distance, real_h, cx=cx))], i * 0.05, 640, 360), t)
        level = next(iter(levels.values()))
    return level


def test_vehicle_off_the_model_road_does_not_warn():
    now = time.time()
    road = lower_half_road(now)
    assert run_engine(0.5, road) == "danger"  # 6 m ahead, on the road
    assert run_engine(0.15, road) == "none"  # same car at the roadside, off the road


def test_people_on_the_model_road_warn_and_people_beside_it_do_not():
    road = lower_half_road()
    assert run_engine(0.42, road, cls="person", real_h=1.7, distance=4) == "danger"  # on the road
    assert run_engine(0.2, road, cls="person", real_h=1.7, distance=4) == "none"  # on the footpath


def test_person_ahead_above_the_lane_area_warns_with_the_road_model():
    """Clean test hezx (1) / wr0x (7): feet at y 0.70, just above the Lane setup area (top 0.725)."""
    s = Settings(road_auto=True, road_filter=True, hfov_deg=70)  # the dashcam of this picture (5.9 m ahead)
    s.zones["front_people"].polygon = [(0.244, 1.0), (0.816, 1.0), (0.576, 0.725), (0.484, 0.725)]
    g = np.zeros((GRID_H, GRID_W), bool)
    g[int(0.45 * GRID_H) :, int(0.2 * GRID_W) : int(0.8 * GRID_W)] = True
    road = RoadMask(grid=g, t=time.time(), polygons=outline(g))
    person = (0.531, 0.328, 0.612, 0.697)
    tr, en = CameraTracker(s), WarningEngine("front", s)
    en.road = road
    for i in range(4):
        levels, _ = en.update(tr.update([Detection("person", 0.92, person)], i * 0.05, 1376, 768), time.time())
    assert next(iter(levels.values())) == "danger"  # 5.9 m ahead, on the road
    assert on_road(s, "front", person, road, time.time(), "people")
    # without the road model the Lane setup area decides, as before
    tr2, en2 = CameraTracker(s), WarningEngine("front", s)
    for i in range(4):
        levels, _ = en2.update(tr2.update([Detection("person", 0.92, person)], i * 0.05, 1376, 768), time.time())
    assert next(iter(levels.values())) == "none"


def test_people_window_is_smaller_than_for_cars():
    s = Settings(road_auto=True, road_filter=True)  # road filtering on (off by default)
    road = lower_half_road()
    feet_left_of_road = (0.26, 0.5, 0.30, 0.8)  # feet at x 0.28, just left of the road edge (x 0.3)
    assert on_road(s, "front", feet_left_of_road, road, time.time(), "vehicles")
    assert not on_road(s, "front", feet_left_of_road, road, time.time(), "people")


class CarDetector:
    device = "fake"
    last_infer_ms = 1.0

    def warmup(self):
        pass

    def predict(self, images):
        on = Detection("car", 0.9, (0.42, 0.45, 0.58, 0.62))  # in the middle, on the road
        off = Detection("car", 0.9, (0.02, 0.55, 0.2, 0.9))  # parked at the left
        return [[on, off] for _ in images]


class FakeRoad:
    last_ms = 1.0

    def predict(self, img, t=None, min_area=0.01):
        return lower_half_road(time.time())


def test_road_filter_hides_off_road_cars_and_sends_no_road_shape():
    # Road filtering is off by default since 2026-12-14; when turned on it still hides parked cars.
    # The apps get no road shape at all (the green road area was removed).
    settings = Settings(det_fps={"front": 50, "back": 10, "left": 8, "right": 8}, road_auto=True, road_filter=True)
    app = create_app(settings=settings, enable_detector=True, detector_factory=lambda s: CarDetector())
    app.state.runtime.road_factory = lambda device: FakeRoad()
    with TestClient(app) as c:
        with c.websocket_connect("/ws/viewer") as viewer:
            viewer.receive_json(), viewer.receive_json()
            with c.websocket_connect("/ws/camera/front") as cam:
                cam.send_text(hello("front"))
                cam.receive_json(), cam.receive_json()
                found = None
                for i in range(300):
                    cam.send_bytes(p.pack_camera_frame(i, time.time() * 1000, JPEG))
                    time.sleep(0.01)
                    m = viewer.receive()
                    if m.get("text"):
                        j = json.loads(m["text"])
                        if j["type"] == "overlay" and j["objects"] and app.state.runtime.pipelines["front"].road:
                            found = j
                            break
                assert found is not None, "the road model never ran"
                assert "road" not in found
                xs = [(o["box"][0] + o["box"][2]) / 2 for o in found["objects"]]
                assert xs and all(0.3 < x < 0.7 for x in xs)  # the parked car is hidden


def test_almost_no_road_found_falls_back_to_the_lane():
    s = Settings(road_auto=True, road_filter=True)  # road filtering on (off by default)
    now = time.time()
    g = np.zeros((GRID_H, GRID_W), bool)
    g[-3:, 75:85] = True  # sun glare: only a tiny piece of road found
    glare = RoadMask(grid=g, t=now, polygons=outline(g))
    car_ahead = (0.42, 0.45, 0.58, 0.62)
    assert glare.area < s.road_min_found
    assert on_road(s, "front", car_ahead, glare, now)  # lane area decides, the car keeps its box


def _front_road_runs(settings) -> bool:
    """Stream a few front frames and say whether the road model ran on them."""
    app = create_app(settings=settings, enable_detector=True, detector_factory=lambda s: CarDetector())
    app.state.runtime.road_factory = lambda device: FakeRoad()
    with TestClient(app) as c, c.websocket_connect("/ws/camera/front") as cam:
        cam.send_text(hello("front"))
        cam.receive_json(), cam.receive_json()
        for i in range(60):
            cam.send_bytes(p.pack_camera_frame(i, time.time() * 1000, JPEG))
            time.sleep(0.02)
            if app.state.runtime.pipelines["front"].road is not None:
                return True
    return False


def test_lane_check_runs_the_road_model_without_road_filtering():
    # 2026-12-18: the lane lines come from the road model, which used to run only with road_auto,
    # so the lane check (on by default) never ran while road_auto was off (the default).
    rates = {"front": 50, "back": 10, "left": 8, "right": 8}
    assert _front_road_runs(Settings(det_fps=rates, road_auto=False, lane_check=True))
    assert not _front_road_runs(Settings(det_fps=rates, road_auto=False, lane_check=False))
