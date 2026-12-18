"""Sign board reading (app/core/ocr.py): filtering, confirming, announcing, overlay."""
import time

import numpy as np

from app.core.ocr import BoardReader, board_from_lines, is_urdu, same_text
from app.core.runtime import Runtime
from app.models.schemas import Settings

W, H = 640, 360


def line(x1, y1, x2, y2, text, conf):
    return ([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text, conf)


def test_keeps_board_lines_and_drops_bad_ones():
    lines = [
        line(80, 60, 300, 100, "Model Town", 0.8),
        line(80, 105, 300, 135, "Lahore 12 km", 0.9),
        line(300, 300, 340, 305, "tiny", 0.9),  # too small
        line(400, 60, 500, 100, "xx?", 0.2),  # unsure
        line(420, 250, 470, 275, "LEA 1234", 0.95),  # number plate on a car
    ]
    car = [(400 / W, 200 / H, 520 / W, 300 / H)]
    b = board_from_lines(lines, W, H, car, min_conf=0.4, min_height=0.03, t=1.0)
    assert b.text == "Model Town · Lahore 12 km" and b.lang == "en"
    assert 0 < b.box[0] < b.box[2] < 0.5 and 0 < b.box[1] < b.box[3] < 0.4


def test_urdu_and_similarity():
    assert is_urdu("ماڈل ٹاؤن") and not is_urdu("Model Town")
    assert same_text("Model Town", "MODEL T0WN", 0.7)
    assert not same_text("Model Town", "Gulberg", 0.7)
    assert same_text("MODEL TOWN", "MODEL TOWN · Lahore 12 km", 0.7)  # far board: only the big line
    assert same_text("MODEL TOWN · Lahore 12 kmn", "MODEL TOWN · Lahore 12 km", 0.7)


class FakeOCR:
    def __init__(self, texts):
        self.texts = list(texts)

    def readtext(self, img):
        t = self.texts.pop(0)
        return [line(80, 60, 300, 110, t, 0.9)] if t else []


def test_a_board_must_be_read_twice_before_it_is_reported():
    got = []
    r = BoardReader(Settings(), got.append, reader_factory=lambda: FakeOCR(["Model Town", "Model Town", "Gulberg", ""]))
    r._reader = r._load()
    img = np.zeros((H, W, 3), np.uint8)
    assert r.read_once(img, [], 1.0) is None  # first sight: not yet
    assert r.read_once(img, [], 2.0).text == "Model Town"  # same again: reported
    assert r.read_once(img, [], 3.0) is None  # a different text once: not yet
    assert r.read_once(img, [], 4.0) is None
    assert [b.text for b in got] == ["Model Town"]


def test_runtime_announces_new_boards_once_and_shows_them_in_the_overlay():
    rt = Runtime(Settings(), enable_detector=False)
    sent = []
    rt.broadcaster.publish_json = sent.append

    class Loop:
        def call_soon_threadsafe(self, fn, *a):
            fn(*a)

    rt.loop = Loop()
    from app.core.ocr import Board

    now = time.time()
    b = Board(text="Model Town", lang="en", box=(0.1, 0.1, 0.4, 0.3), conf=0.8, t=now)
    rt.set_board(b)
    rt.set_board(Board(text="Model Town", lang="en", box=b.box, conf=0.8, t=now + 1))  # same board again
    assert [m["text"] for m in sent] == ["Model Town"] and sent[0]["type"] == "board"
    objs = rt.overlay("front", 1, now)["objects"]
    assert any(o["cls"] == "sign board" and o["text"] == "Model Town" and o["level"] == "info" for o in objs)
    assert not any(o["cls"] == "sign board" for o in rt.overlay("back", 1, now)["objects"])
