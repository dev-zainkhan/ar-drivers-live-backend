"""Traffic light colour: red, yellow or green, from the pixels inside the light's box.

YOLO (COCO) finds "traffic light" but not its colour. A lit lamp is a small, very bright,
strongly coloured spot, so we count bright saturated pixels of each colour (HSV) and also
look at where they are: red is at the top, yellow in the middle, green at the bottom of a
vertical light. No training needed; runs in the inference thread only.
"""
from __future__ import annotations

import cv2
import numpy as np

# Hue ranges on OpenCV's 0..179 scale.
RED_LOW, RED_HIGH = (0, 10), (165, 179)
YELLOW = (15, 35)
GREEN = (45, 95)
MIN_SAT, MIN_VAL = 110, 150
MIN_SHARE = 0.03  # at least this share of the box must be lit in one colour


def light_colour(img_bgr: np.ndarray, box) -> str | None:
    """'red', 'yellow', 'green' or None (off, too small or unclear). box is normalised."""
    h, w = img_bgr.shape[:2]
    x1, y1 = int(box[0] * w), int(box[1] * h)
    x2, y2 = int(np.ceil(box[2] * w)), int(np.ceil(box[3] * h))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 3 or y2 - y1 < 6:
        return None
    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (sat >= MIN_SAT) & (val >= MIN_VAL)
    masks = {
        "red": lit & (((hue >= RED_LOW[0]) & (hue <= RED_LOW[1])) | ((hue >= RED_HIGH[0]) & (hue <= RED_HIGH[1]))),
        "yellow": lit & (hue >= YELLOW[0]) & (hue <= YELLOW[1]),
        "green": lit & (hue >= GREEN[0]) & (hue <= GREEN[1]),
    }
    total = lit.size
    rows = np.arange(lit.shape[0])[:, None] / max(1, lit.shape[0] - 1)  # 0 top .. 1 bottom
    expected = {"red": 0.17, "yellow": 0.5, "green": 0.83}  # where the lamp sits in a vertical light
    tall = (y2 - y1) > 1.6 * (x2 - x1)
    best, best_score = None, 0.0
    for name, m in masks.items():
        share = m.sum() / total
        if share < MIN_SHARE:
            continue
        score = share
        if tall:  # vertical light: a lamp in its usual place counts more
            pos = float((rows * m).sum() / max(1, m.sum()))
            score *= 1.5 - min(1.0, abs(pos - expected[name]) * 2)
        if score > best_score:
            best, best_score = name, score
    return best
