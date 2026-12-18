"""Traffic light colour and the red light / stop sign warnings (front camera)."""
import numpy as np
import pytest

from app.core.detector import Detection, wanted_classes
from app.core.lights import light_colour
from app.core.protocol import group_of
from app.core.tracker import CameraTracker
from app.core.warnings import WarningEngine
from app.models.schemas import Settings
from tests.test_warnings import box_for


def light_image(lit: str) -> np.ndarray:
    """A dark vertical traffic light (60 x 150 px) with one lamp lit, on a grey picture."""
    img = np.full((360, 640, 3), 90, np.uint8)
    img[100:250, 300:360] = (25, 25, 25)  # housing
    colour = {"red": (40, 40, 255), "yellow": (30, 210, 255), "green": (90, 230, 40)}[lit]  # BGR
    cy = {"red": 125, "yellow": 175, "green": 225}[lit]
    yy, xx = np.ogrid[:360, :640]
    img[(yy - cy) ** 2 + (xx - 330) ** 2 <= 18**2] = colour
    return img


BOX = (300 / 640, 100 / 360, 360 / 640, 250 / 360)


@pytest.mark.parametrize("lit", ["red", "yellow", "green"])
def test_light_colour(lit):
    assert light_colour(light_image(lit), BOX) == lit


def test_dark_or_tiny_light_is_unknown():
    img = np.full((360, 640, 3), 30, np.uint8)
    assert light_colour(img, BOX) is None
    assert light_colour(light_image("red"), (0.5, 0.5, 0.501, 0.501)) is None


def test_groups_and_wanted_classes():
    assert group_of("traffic light") == "traffic_lights"
    assert group_of("stop sign") == "traffic_signs"
    assert group_of("car") == "vehicles" and group_of("person") == "people"
    s = Settings()
    assert {"traffic light", "stop sign"} <= set(wanted_classes(s))
    s.alerts["traffic_lights"].detect = False
    assert "traffic light" not in wanted_classes(s)


def run(camera, cls, state, distance, real_h):
    s = Settings()
    tr, en = CameraTracker(s), WarningEngine(camera, s)
    for i in range(4):
        d = Detection(cls, 0.9, box_for(distance, real_h, bottom=0.4), state)
        levels, _ = en.update(tr.update([d], i * 0.05, 640, 360), i * 0.05)
    return next(iter(levels.values())), en.state


def test_red_light_close_is_orange_and_spoken_text():
    level, state = run("front", "traffic light", "red", 10, 0.9)
    assert level == "danger"
    assert state.codes == ["RED_LIGHT"] and state.text == "Red light, stop"


def test_yellow_light_is_yellow_and_green_is_quiet():
    assert run("front", "traffic light", "yellow", 10, 0.9)[0] == "caution"
    assert run("front", "traffic light", "green", 10, 0.9)[0] == "none"
    assert run("front", "traffic light", "red", 40, 0.9)[0] == "none"  # far away


def test_stop_sign_is_yellow_on_front_only():
    level, state = run("front", "stop sign", None, 10, 0.75)
    assert level == "caution" and state.codes == ["STOP_SIGN"]
    assert run("back", "stop sign", None, 10, 0.75)[0] == "none"
    assert run("left", "traffic light", "red", 10, 0.9)[0] == "none"


def test_unsure_stop_sign_is_ignored():
    s = Settings()
    tr, en = CameraTracker(s), WarningEngine("front", s)
    for i in range(4):
        d = Detection("stop sign", 0.4, box_for(6, 0.75, bottom=0.4))  # e.g. a round "P" sign
        levels, _ = en.update(tr.update([d], i * 0.05, 640, 360), i * 0.05)
    assert next(iter(levels.values())) == "none" and en.state.codes == []
