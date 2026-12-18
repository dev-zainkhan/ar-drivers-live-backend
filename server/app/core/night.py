"""Night vision for detection (slides 29-30): brighten dark pictures before YOLO sees them.

At night the phone picture is dark and YOLO misses cars and people. When a picture's average
brightness is below `night_dark_level`, we brighten it with CLAHE (local contrast, on the
lightness channel only, so colours stay the same) and a gamma curve. This copy is used only
for detection, in the inference thread. The video sent to the apps is never changed (the
apps brighten their own view), so there is no re-encoding on the server.
"""
from __future__ import annotations

import cv2
import numpy as np

_LUTS: dict[float, np.ndarray] = {}


def brightness(img_bgr: np.ndarray) -> float:
    """Average brightness 0..255, measured on a small copy (cheap)."""
    small = cv2.resize(img_bgr, (64, 36), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


def is_dark(img_bgr: np.ndarray, level: float) -> bool:
    """Is the picture darker than the night level (then the AI gets a brightened copy)?"""
    return brightness(img_bgr) < level


def _gamma_lut(gamma: float) -> np.ndarray:
    """The brightening table for a gamma value (made once, then reused)."""
    lut = _LUTS.get(gamma)
    if lut is None:
        lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255).astype(np.uint8)
        _LUTS[gamma] = lut
    return lut


def enhance(img_bgr: np.ndarray, clip: float = 3.0, gamma: float = 1.8) -> np.ndarray:
    """Brighter copy: CLAHE on the L channel of LAB, then a gamma curve (gamma > 1 = brighter)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.LUT(out, _gamma_lut(gamma))
