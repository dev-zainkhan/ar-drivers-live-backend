"""Reading sign boards (English and Urdu) on the front camera, with EasyOCR.

EasyOCR finds lines of text in a picture (CRAFT) and reads them (English + Urdu model).
It takes about 200 ms per picture on the GPU, so it runs in its OWN worker thread: the
inference thread hands it the newest decoded front picture a few times per second (newest
wins, nothing queues), so car and person detection never waits for it.

A board is reported when the same text is read in two runs in a row (one-off misreads of
shop signs and number plates are dropped). Text inside a vehicle's box (number plates) and
very small or unsure text is ignored.
"""
from __future__ import annotations

import difflib
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.config import WEIGHTS_DIR

log = logging.getLogger("da.ocr")

OCR_DIR = WEIGHTS_DIR / "easyocr"
LANGS = ["ur", "en"]
MAX_LINES = 6  # lines kept per board (3 until 2026-12-13: stacked boards lost "Sectors I-10, I-11")


@dataclass
class Board:
    """A confirmed sign board reading: its lines, language, box and confidence."""
    text: str  # lines joined with " · ", top to bottom
    lang: str  # "ur" if any Urdu letters, else "en"
    box: tuple[float, float, float, float]  # normalised, around all lines
    conf: float
    t: float  # time.time() of the picture


def is_urdu(text: str) -> bool:
    """Does the text contain Urdu letters?"""
    return any("؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ" for ch in text)


def _norm(text: str) -> str:
    """Lower case letters and digits only, to compare two readings."""
    return " ".join("".join(ch.lower() for ch in text if ch.isalnum() or ch.isspace()).split())


def same_text(a: str, b: str, ratio: float) -> bool:
    """Same board? Similar enough, or one reading holds the other ("MODEL TOWN" is part of
    "MODEL TOWN · Lahore 12 km": the far board showed only its big top line)."""
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 4 and short in long_:
        return True
    if difflib.SequenceMatcher(None, a, b).ratio() >= ratio:
        return True
    # one line read in full and the other partly: compare the first line on its own
    return difflib.SequenceMatcher(None, a[: len(short)], b[: len(short)]).ratio() >= max(ratio, 0.85)


_SECTOR = re.compile(r"(?<![A-Za-z0-9])[|/lI!]\s*-\s*(\d{1,2})(?!\d)")


def fix_line(text: str) -> str:
    """Common OCR slips on Pakistani boards: an "I" read as | / l ! before a sector number
    ("|-10,/-11" -> "I-10, I-11"), and no space after a comma."""
    text = _SECTOR.sub(r"I-\1", text)
    return re.sub(r",(?=\S)", ", ", text)


def board_from_lines(lines, w: int, h: int, vehicle_boxes, min_conf: float, min_height: float, t: float) -> Board | None:
    """Keep good lines (sure, big enough, not on a vehicle) and join them into one board.

    `lines` is EasyOCR's output: [(4 corner points in pixels, text, confidence), ...]."""
    kept = []
    for pts, text, conf in lines:
        text = fix_line(text.strip())
        if conf < min_conf or sum(ch.isalnum() for ch in text) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, y1, x2, y2 = min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h
        if y2 - y1 < min_height:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in vehicle_boxes):
            continue  # number plates and writing on vehicles
        kept.append((y1, x1, y2, x2, text, conf))
    if not kept:
        return None
    kept.sort()  # top to bottom
    kept = kept[:MAX_LINES]
    text = " · ".join(k[4] for k in kept)
    box = (min(k[1] for k in kept), min(k[0] for k in kept), max(k[3] for k in kept), max(k[2] for k in kept))
    conf = float(np.mean([k[5] for k in kept]))
    return Board(text=text, lang="ur" if is_urdu(text) else "en", box=tuple(round(v, 4) for v in box), conf=round(conf, 2), t=t)


class BoardReader(threading.Thread):
    """Worker thread: reads the newest front picture it was given, reports confirmed boards."""

    def __init__(self, settings, on_board: Callable[[Board], None], reader_factory=None) -> None:
        """Prepare the reader thread; the EasyOCR model loads when it starts."""
        super().__init__(name="ocr", daemon=True)
        self.settings = settings
        self.on_board = on_board
        self._reader_factory = reader_factory
        self._reader = None
        self._slot = None  # (img, vehicle_boxes, t): newest picture only
        self._cv = threading.Condition()
        self._halt = False
        self._prev: Board | None = None  # last run's reading, for confirming
        self._read_lock = threading.Lock()  # the live reader and video processing share the model
        self.ready = False
        self.failed = False
        self.last_ms = 0.0

    def offer(self, img: np.ndarray, vehicle_boxes, t: float) -> None:
        """Called from the inference thread. Replaces any picture not read yet."""
        with self._cv:
            self._slot = (img, list(vehicle_boxes), t)
            self._cv.notify()

    def stop(self) -> None:
        """Stop the thread when the server stops."""
        with self._cv:
            self._halt = True
            self._cv.notify()

    def _load(self):
        """Load EasyOCR (English + Urdu) from server/weights/easyocr, never from the internet."""
        if self._reader_factory is not None:
            return self._reader_factory()
        import easyocr

        return easyocr.Reader(LANGS, gpu=True, model_storage_directory=str(OCR_DIR), download_enabled=False, verbose=False)

    def run(self) -> None:
        """Load the model, then read each front picture handed over."""
        try:
            self._reader = self._load()
            self.ready = True
            log.info("sign board reader ready (%s)", "+".join(LANGS))
        except Exception:
            self.failed = True
            log.exception("sign board reader not available")
            return
        while True:
            with self._cv:
                while self._slot is None and not self._halt:
                    self._cv.wait()
                if self._halt:
                    return
                img, vboxes, t = self._slot
                self._slot = None
            try:
                self.read_once(img, vboxes, t)
            except Exception:
                log.exception("reading a sign board failed; continuing")

    def read_lines(self, img: np.ndarray):
        """EasyOCR's lines for the top `ocr_top` of a picture (any thread; one read at a time)."""
        h = img.shape[0]
        top = img[: max(1, int(h * self.settings.ocr_top))]  # boards are up; the road and number plates are below
        with self._read_lock:
            return self._reader.readtext(top)

    def read_once(self, img: np.ndarray, vehicle_boxes, t: float) -> Board | None:
        """Read one picture; report a board read the same way twice in a row."""
        s = self.settings
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        lines = self.read_lines(img)
        self.last_ms = (time.perf_counter() - t0) * 1000
        board = board_from_lines(lines, w, h, vehicle_boxes, s.ocr_min_conf, s.ocr_min_height, t)
        prev, self._prev = self._prev, board
        if board is not None and prev is not None and same_text(board.text, prev.text, s.ocr_same_ratio):
            self.on_board(board)  # read the same way twice in a row: report it
            return board
        return None
