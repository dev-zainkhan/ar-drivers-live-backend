"""Pinhole distance estimate (DESIGN.md 3.6): distance = real_height * focal_px / box_height_px."""
from __future__ import annotations

import math


def focal_px(frame_width_px: float, hfov_deg: float, frame_height_px: float = 0) -> float:
    """Focal length in pixels. `hfov_deg` is the camera's view across the LONG side of the picture,
    so a phone held upright (portrait video, e.g. 478 x 850) gets the same focal length as held
    sideways. Before 2026-12-13 the width was used, and portrait videos read about 1.8x too close."""
    long_side = max(frame_width_px, frame_height_px)
    return (long_side / 2) / math.tan(math.radians(hfov_deg) / 2)


def estimate_distance_m(
    box: tuple[float, float, float, float],
    cls: str,
    frame_w: int,
    frame_h: int,
    hfov_deg: float,
    real_heights_m: dict[str, float],
    min_box_height_px: float,
) -> float | None:
    """Distance to an object from its box height and its usual real height (pinhole camera rule)."""
    real_h = real_heights_m.get(cls)
    if real_h is None:
        return None
    h_px = (box[3] - box[1]) * frame_h
    if h_px < min_box_height_px:
        return None
    return real_h * focal_px(frame_w, hfov_deg, frame_h) / h_px


def hfov_from_known_distance(box_height_px: float, real_height_m: float, distance_m: float,
                             frame_width_px: float, frame_height_px: float) -> float:
    """Distance calibration: the view angle (across the long side) that makes this box read
    exactly `distance_m`. From distance = real_height x focal / box_height:
    focal = distance x box_height / real_height, and view angle = 2 x atan(long_side / 2 / focal)."""
    if box_height_px <= 0 or real_height_m <= 0 or distance_m <= 0:
        raise ValueError("box height, real height and distance must be above 0")
    focal = distance_m * box_height_px / real_height_m
    long_side = max(frame_width_px, frame_height_px)
    return math.degrees(2 * math.atan((long_side / 2) / focal))
