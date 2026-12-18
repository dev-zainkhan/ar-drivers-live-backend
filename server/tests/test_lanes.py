"""Lane change check (app/core/lanes.py and Runtime.update_lane), on drawn lane lines."""
import cv2
import numpy as np

from app.core.lanes import LaneWatcher, lane_edges
from app.core.road import LANE_H, LANE_W, RoadMask, GRID_H, GRID_W
from app.core.tracker import Track
from app.models.schemas import Settings

FPS = 4  # road model results per second (road_fps)


def lines(left_x: float | None, right_x: float | None) -> np.ndarray:
    """A lane picture: straight lines from the bottom (x given, 0..1) to a vanishing point."""
    img = np.zeros((LANE_H, LANE_W), np.uint8)
    vp = (LANE_W // 2, int(0.35 * LANE_H))
    for x in (left_x, right_x):
        if x is not None:
            cv2.line(img, (int(x * (LANE_W - 1)), LANE_H - 1), vp, 1, 2)
    return img.astype(bool)


def drive(s, frames):
    """frames: list of (left_x, right_x) at the bottom of the picture. Returns what was said per frame."""
    w = LaneWatcher()
    out = []
    for i, (lx, rx) in enumerate(frames):
        out.append(w.update(i / FPS, *lane_edges(lines(lx, rx), 0.5, s), 0.5, s))
    return out


def change(direction: str, steady_s=6.0, change_s=3.0, after_s=6.0, lane=0.5, start=0.25):
    """The car moves one lane to `direction`: the lines move the other way by one lane width.
    A three-lane road, so the next lines show up."""
    frames = []
    n0, n1, n2 = int(steady_s * FPS), int(change_s * FPS), int(after_s * FPS)
    sign = -1 if direction == "right" else 1
    for i in range(n0 + n1 + n2):
        k = min(1.0, max(0.0, (i - n0) / n1))
        shift = sign * k * lane
        xs = [start + shift + j * lane for j in (-1, 0, 1, 2)]  # lines of three lanes
        left = max((x for x in xs if x < 0.5), default=None)
        right = min((x for x in xs if x >= 0.5), default=None)
        left = left if left is not None and left > 0 else None
        right = right if right is not None and right < 1 else None
        frames.append((left, right))
    return frames, n0, n0 + n1


def test_lane_edges_finds_the_nearest_line_on_each_side():
    s = Settings()
    lx, rx = lane_edges(lines(0.25, 0.75), 0.5, s)
    assert abs(lx - 0.25) < 0.08 and abs(rx - 0.75) < 0.08
    assert lane_edges(lines(None, 0.75), 0.5, s)[0] is None
    assert lane_edges(np.zeros((LANE_H, LANE_W), bool), 0.5, s) == (None, None)


def test_driving_straight_says_nothing():
    s = Settings()
    frames = [(0.25 + 0.01 * np.sin(i), 0.75 + 0.01 * np.sin(i)) for i in range(80)]
    assert not any(drive(s, frames))


def test_a_lane_change_is_found_on_the_right_side():
    s = Settings()
    for direction in ("left", "right"):
        frames, t0, t1 = change(direction)
        said = drive(s, frames)
        during = [x for x in said[t0 : t1 + 2 * FPS] if x]
        assert during and set(during) == {direction}, (direction, said)
        assert not any(said[: t0]), "nothing before the change"
        assert not any(said[t1 + int((s.lane_after_cross_s + 1) * FPS) :]), "quiet after settling in the new lane"


def test_a_road_that_widens_at_a_junction_is_not_a_lane_change():
    """Seen on a dashcam video (2026-12-10): the left line moved away, the right one stayed."""
    s = Settings()
    frames = [(0.25, 0.75)] * 30 + [(0.25 - 0.05 * i, 0.75) for i in range(1, 5)] + [(None, 0.75)] * 6 + [(0.25, 0.75)] * 20
    assert not any(drive(s, frames))


def test_the_usual_place_is_learned_so_an_off_centre_phone_does_not_warn():
    s = Settings()
    frames = [(0.42, 0.92)] * 60  # the phone sits left of the car's middle: offset -0.34 all the time
    assert not any(drive(s, frames))


def _runtime():
    from app.core.runtime import Runtime

    return Runtime(Settings(), enable_detector=False)


def _feed_change(rt, direction):
    frames, t0, t1 = change(direction)
    sides = []
    for i, (lx, rx) in enumerate(frames):
        mask = RoadMask(grid=np.ones((GRID_H, GRID_W), bool), t=1000 + i / FPS, lanes=lines(lx, rx))
        sides.append(rt.update_lane(mask))
        if any(sides):
            break
    return sides


def test_runtime_warns_orange_when_a_car_is_on_that_side():
    import time

    rt = _runtime()
    car = Track(1, "car", 0.9, (0.3, 0.4, 0.7, 0.9), last_det_t=time.time() + 60, hits=5, distance_m=6.0)
    rt.pipelines["left"].tracker.tracks[1] = car
    assert "left" in _feed_change(rt, "left")
    st = rt.pipelines["front"].engine.state
    assert st.level == "danger" and st.codes[0] == "LANE_LEFT" and st.text == "Car on left, stay in lane"


def test_runtime_says_clear_in_blue_when_nothing_is_there():
    rt = _runtime()
    assert "right" in _feed_change(rt, "right")
    st = rt.pipelines["front"].engine.state
    assert st.level == "info" and st.codes == ["LANE_RIGHT"] and st.text == "Moving into right lane, right is clear"


def test_runtime_checks_the_back_camera_for_a_car_in_the_next_lane():
    import time

    rt = _runtime()
    # back picture: the car's left side is on the right of the picture; this car is right of our lane
    car = Track(2, "car", 0.9, (0.85, 0.5, 0.98, 0.7), last_det_t=time.time() + 60, hits=5, distance_m=12.0)
    rt.pipelines["back"].tracker.tracks[2] = car
    assert rt.lane_side_busy("left", time.time()) == "Car behind"
    assert rt.lane_side_busy("right", time.time()) is None
    rt.settings.back_picture_mirrored = True
    assert rt.lane_side_busy("left", time.time()) is None


def test_lane_check_off_or_no_lines_does_nothing():
    rt = _runtime()
    rt.settings.lane_check = False
    assert _feed_change(rt, "left")[-1] is None
    rt.settings.lane_check = True
    assert rt.update_lane(RoadMask(grid=np.ones((GRID_H, GRID_W), bool), t=1.0)) is None  # no lanes
