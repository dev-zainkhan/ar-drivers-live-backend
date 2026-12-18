"""Our own fine-tuned model (server/tools/train_road_objects.py): potholes, speed breakers and
road signs. This file turns its raw class names into what the rest of the server uses:

- class "pothole"        -> cls "pothole",       group "potholes"
- class "speed_breaker"  -> cls "speed breaker", group "speed_breakers"
- class "rickshaw"       -> cls "rickshaw",      group "vehicles" (2026-12-09, once retrained)
- any road sign class    -> cls "road sign",     group "traffic_signs", with a readable label
  ("Speed limit 40", "No entry", ...); the stop sign becomes cls "stop sign" (same as COCO).

Potholes and speed breakers lie flat on the road, so their box height says nothing about
distance. For them the distance comes from how far below the horizon the box's bottom is
(flat-ground rule): distance = camera height x focal length / (bottom - horizon) in pixels.
"""
from __future__ import annotations

import dataclasses
from app.core.distance import focal_px

SIGN_LABELS = {
    "prio_give_way": "Give way",
    "prio_stop": "Stop",
    "prio_priority_road": "Priority road",
    "forb_no_entry": "No entry",
    "forb_no_parking": "No parking",
    "forb_no_stopping": "No stopping",
    "forb_overtake_car": "No overtaking",
    "forb_overtake_trucks": "No overtaking for trucks",
    "forb_trucks": "No trucks",
    "forb_turn_left": "No left turn",
    "forb_turn_right": "No right turn",
    "forb_u_turn": "No U-turn",
    "info_bus_station": "Bus stop",
    "info_crosswalk": "Pedestrian crossing",
    "info_highway": "Motorway",
    "info_one_way": "One way",
    "info_parking": "Parking",
    "info_taxi_parking": "Taxi stand",
    "warn_children": "Children crossing",
    "warn_construction": "Road works",
    "warn_crosswalk": "Pedestrian crossing ahead",
    "warn_cyclists": "Cyclists ahead",
    "warn_left_curve": "Curve to the left",
    "warn_right_curve": "Curve to the right",
    "warn_domestic_animals": "Animals ahead",
    "warn_other_dangers": "Danger ahead",
    "warn_poor_road_surface": "Bad road ahead",
    "warn_roundabout": "Roundabout ahead",
    "warn_sharp_left_curve": "Sharp left curve",
    "warn_sharp_right_curve": "Sharp right curve",
    "warn_slippery_road": "Slippery road",
    "warn_hump": "Speed breaker ahead",
    "warn_traffic_light": "Traffic light ahead",
    "warn_tram": "Tram crossing",
    "warn_two_way_traffic": "Two-way traffic",
    "warn_wild_animals": "Wild animals",
    "mand_bike_lane": "Cycle lane",
    "mand_go_left": "Turn left",
    "mand_go_left_right": "Turn left or right",
    "mand_go_right": "Turn right",
    "mand_go_straight": "Go straight",
    "mand_go_straight_left": "Straight or left",
    "mand_go_straight_right": "Straight or right",
    "mand_pass_left": "Keep left",
    "mand_pass_left_right": "Pass either side",
    "mand_pass_right": "Keep right",
    "mand_roundabout": "Roundabout",
}


def sign_label(name: str) -> str:
    """Readable name of a road sign class, e.g. forb_speed_over_40 -> "Speed limit 40"."""
    if name.startswith("forb_speed_over_"):
        return f"Speed limit {name.rsplit('_', 1)[1]}"
    if name.startswith("forb_weight_over_"):
        return f"No vehicles over {name.rsplit('_', 1)[1]}"
    return SIGN_LABELS.get(name, name.split("_", 1)[-1].replace("_", " ").capitalize())


def map_class(name: str) -> tuple[str, str | None] | None:
    """Model class name -> (our cls, label). None for unknown classes."""
    if name == "pothole":
        return "pothole", None
    if name == "speed_breaker":
        return "speed breaker", None
    if name == "prio_stop":
        return "stop sign", None
    if name == "rickshaw":  # a vehicle (group "vehicles"), distance from its height like a car
        return "rickshaw", None
    if "_" in name:
        return "road sign", sign_label(name)
    return None


def ground_distance_m(box, frame_w: int, frame_h: int, horizon_y: float, camera_h_m: float, hfov_deg: float) -> float | None:
    """Distance to something flat on the road from where its bottom edge is in the picture.

    horizon_y: height of the horizon (0..1). None when the box bottom is at or above it."""
    focal = focal_px(frame_w, hfov_deg, frame_h)
    dy = (box[3] - horizon_y) * frame_h
    if dy <= 1:
        return None
    return camera_h_m * focal / dy


def board_near_sign(sign_box, board_box) -> bool:
    """Is the board's text on or right next to this sign? The text is often under the picture part
    of the sign ("NO ENTRY" under the crossed-out car), so the sign box is widened by half its
    width on each side and by its height above and below before the text's centre is checked."""
    x1, y1, x2, y2 = sign_box
    w, h = x2 - x1, y2 - y1
    cx, cy = (board_box[0] + board_box[2]) / 2, (board_box[1] + board_box[3]) / 2
    return x1 - w / 2 <= cx <= x2 + w / 2 and y1 - h <= cy <= y2 + h


def apply_board(dets: list, board, now_wall: float, settings) -> list:
    """Road signs from our model, checked against the sign board OCR read (item 1, 2026-12-09).

    The model mixes up signs it has not seen ("DRIVE SLOW" -> "Speed limit 130"), while the words
    on the board are what the sign really says. So:
    - a road sign next to a fresh board (read within board_sign_max_age_s) whose text matches the
      phrase table gets the board's phrase as its label;
    - otherwise the model's own name is kept only at sign_model_min_conf or more; the sign is
      dropped below that.
    Other detections pass unchanged. New Detection objects are made (the inputs may be cached)."""
    from app.core.board_phrases import table_phrase

    phrase = None
    if board is not None and now_wall - board.t <= settings.board_sign_max_age_s:
        phrase = table_phrase(board.text, board.lang, settings.ocr_fuzzy_max)
    out = []
    for d in dets:
        if d.cls == "road sign":
            if phrase is not None and board_near_sign(d.box, board.box):
                d = dataclasses.replace(d, label=phrase)
            elif d.conf < settings.sign_model_min_conf:
                continue
        out.append(d)
    return out
