"""SQLite database: settings and saved incidents (docs/database.md).

One file on the laptop, next to the server. Only the server uses it; the apps go through the
REST API. Table and column names are the simple names from docs/database.md; the rest of the
server keeps using the `Settings` model, and this module converts between the two.

Each call opens its own short connection, so it is safe from any thread. Writes are rare
(only when someone changes a setting or an incident is saved), so this is fast enough.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.protocol import COCO_IDS, POSITIONS, group_of
from app.models.schemas import Incident, IncidentWarning, Settings, Zone

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

-- Slide 34, Voice and audio. Always exactly one row (id = 1).
CREATE TABLE IF NOT EXISTS general_settings (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    voice_on     INTEGER NOT NULL CHECK (voice_on IN (0, 1)),
    beep_on      INTEGER NOT NULL CHECK (beep_on IN (0, 1)),
    voice_volume INTEGER NOT NULL CHECK (voice_volume BETWEEN 0 AND 100),
    speech_speed REAL    NOT NULL CHECK (speech_speed BETWEEN 0.5 AND 2.0),
    mirror_on    INTEGER NOT NULL CHECK (mirror_on IN (0, 1)),
    updated_at   TEXT    NOT NULL,
    side_camera_facing TEXT NOT NULL DEFAULT 'rear' CHECK (side_camera_facing IN ('rear', 'forward'))
);

-- Slides 6-13 and 36-43, Vision type.
CREATE TABLE IF NOT EXISTS vision_types (
    name        TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    description TEXT NOT NULL,
    is_chosen   INTEGER NOT NULL CHECK (is_chosen IN (0, 1))
);

-- Slide 35, Detection and alerts. One row per object.
CREATE TABLE IF NOT EXISTS object_settings (
    name                   TEXT PRIMARY KEY,
    title                  TEXT NOT NULL,
    is_safety              INTEGER NOT NULL CHECK (is_safety IN (0, 1)),
    detect                 INTEGER NOT NULL CHECK (detect IN (0, 1)),
    announce               INTEGER NOT NULL CHECK (announce IN (0, 1)),
    alert_distance_m       REAL NOT NULL,
    recommended_distance_m REAL NOT NULL,
    min_distance_m         REAL NOT NULL,
    max_distance_m         REAL NOT NULL,
    show_text              INTEGER NOT NULL CHECK (show_text IN (0, 1)),
    phase                  INTEGER NOT NULL,
    CHECK (min_distance_m > 0 AND min_distance_m <= alert_distance_m AND alert_distance_m <= max_distance_m)
);

-- What YOLO detects -> which row of object_settings, and its usual height (for distance).
CREATE TABLE IF NOT EXISTS yolo_classes (
    name           TEXT PRIMARY KEY,
    object         TEXT NOT NULL REFERENCES object_settings(name),
    yolo_id        INTEGER NOT NULL UNIQUE,
    usual_height_m REAL NOT NULL CHECK (usual_height_m > 0)
);

-- Slide 44, the four cameras.
CREATE TABLE IF NOT EXISTS cameras (
    name              TEXT PRIMARY KEY CHECK (name IN ('front', 'left', 'right', 'back')),
    checks_per_second REAL NOT NULL CHECK (checks_per_second >= 0),
    is_on             INTEGER NOT NULL CHECK (is_on IN (0, 1)),
    horizon_y         REAL NOT NULL DEFAULT 0.45 CHECK (horizon_y BETWEEN 0.05 AND 0.95),
    stream_fps        INTEGER NOT NULL DEFAULT 0,  -- what the camera sends (0 = not set yet: the default)
    stream_width      INTEGER NOT NULL DEFAULT 0,
    stream_height     INTEGER NOT NULL DEFAULT 0
);

-- Where in the picture something counts as a danger (e.g. our own lane). corners = [[x, y], ...]
CREATE TABLE IF NOT EXISTS warning_areas (
    id      INTEGER PRIMARY KEY,
    camera  TEXT NOT NULL REFERENCES cameras(name),
    object  TEXT NOT NULL REFERENCES object_settings(name),
    corners TEXT NOT NULL,
    UNIQUE (camera, object)
);

-- A part of a camera's picture to ignore (our own dashboard or bonnet), 0..1. Boxes whose
-- centre is inside are dropped. No row = nothing ignored on that camera.
CREATE TABLE IF NOT EXISTS ignore_areas (
    camera TEXT PRIMARY KEY REFERENCES cameras(name),
    x1     REAL NOT NULL,
    y1     REAL NOT NULL,
    x2     REAL NOT NULL,
    y2     REAL NOT NULL,
    CHECK (0 <= x1 AND x1 < x2 AND x2 <= 1 AND 0 <= y1 AND y1 < y2 AND y2 <= 1)
);

-- Fine-tuning numbers for the team, one per row.
CREATE TABLE IF NOT EXISTS advanced_settings (
    name        TEXT PRIMARY KEY,
    value       REAL NOT NULL,
    unit        TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT ''
);

-- Slides 45-47, saved incidents.
CREATE TABLE IF NOT EXISTS incidents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    cause         TEXT NOT NULL CHECK (cause IN ('sudden_brake', 'hard_jolt', 'saved_by_driver')),
    happened_at   TEXT NOT NULL,
    length_s      INTEGER NOT NULL DEFAULT 90,
    front_picture TEXT
);

CREATE TABLE IF NOT EXISTS incident_videos (
    id         INTEGER PRIMARY KEY,
    incident   INTEGER NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
    camera     TEXT NOT NULL REFERENCES cameras(name),
    video_file TEXT NOT NULL,
    UNIQUE (incident, camera)
);

CREATE TABLE IF NOT EXISTS incident_warnings (
    id              INTEGER PRIMARY KEY,
    incident        INTEGER NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
    camera          TEXT NOT NULL REFERENCES cameras(name),
    time_in_video_s INTEGER NOT NULL,
    message         TEXT NOT NULL,
    distance_m      INTEGER,
    colour          TEXT NOT NULL CHECK (colour IN ('orange', 'yellow')),
    was_spoken      INTEGER NOT NULL DEFAULT 0 CHECK (was_spoken IN (0, 1))
);
"""

VISION_TYPES = {
    "peripheral_vision": ("Peripheral vision", "Hard to see things at the sides"),
    "night_blindness": ("Night blindness", "Hard to see in low light or at night"),
    "night_vision": ("Night vision", "Use the night camera view all the time"),
}

# Settings field -> (unit, description). These go to the advanced_settings table.
ADVANCED: dict[str, tuple[str, str]] = {
    "conf": ("", "Minimum confidence (0 to 1) for YOLO to count a detection"),
    "iou": ("", "Overlap above which YOLO merges two boxes"),
    "imgsz": ("px", "Image size given to YOLO"),
    "cv_threads": ("", "CPU threads for OpenCV (0 = one per CPU); used after a restart"),
    "torch_threads": ("", "CPU threads for torch (0 = one per CPU); used after a restart"),
    "include_other_vehicles": ("yes/no", "Also treat bus, truck, motorcycle and bicycle as vehicles"),
    "hfov_deg": ("deg", "Camera field of view across the long side of the picture, used to guess distance"),
    "hold_seconds": ("s", "A warning stays on this long after the object is gone (stops flicker)"),
    "caution_factor": ("x", "Yellow when closer than this many times the alert distance"),
    "confirm_detections": ("checks", "An object must be seen this many times in a row before it warns"),
    "side_min_track_s": ("s", "Left/right cameras: object must be in view this long (ignores parked cars)"),
    "peripheral_side_factor": ("x", "With peripheral vision, side cameras warn this many times earlier"),
    "road_width_factor": ("x", "Road area shown = own lane this many times wider; things outside are hidden"),
    "road_above_horizon": ("", "Road area reaches this far above the horizon (0 to 1 of picture height)"),
    "road_filter": ("yes/no", "Only show objects on the road (off: every detected object gets a box)"),
    "road_auto": ("yes/no", "Find the road automatically with the road model (front and back cameras)"),
    "road_fps": ("fps", "How often the road model runs per camera"),
    "road_max_age_s": ("s", "A road result older than this is not used (Lane setup is used instead)"),
    "road_check_side": ("", "A vehicle counts as on the road if there is road this far left or right of it"),
    "road_check_below": ("", "...or this far below it (0 to 1 of picture height)"),
    "people_road_side": ("", "People: road is looked for this far left/right of their feet (smaller than for cars)"),
    "people_road_below": ("", "People: ...or this far below their feet"),
    "road_min_area": ("", "Road pieces smaller than this share of the picture are ignored"),
    "road_min_found": ("", "If the model finds less road than this share of the picture, Lane setup is used"),
    "road_info_min_conf": ("", "Traffic lights and stop signs need at least this confidence (0 to 1)"),
    "night_enhance": ("yes/no", "Brighten dark pictures before the AI looks at them (night vision)"),
    "night_dark_level": ("", "A picture darker than this (average 0 to 255) is brightened"),
    "night_clahe_clip": ("", "Night vision: local contrast strength"),
    "night_gamma": ("", "Night vision: brightening curve (higher = brighter)"),
    "ocr_fps": ("fps", "Sign boards: front pictures read per second"),
    "ocr_top": ("", "Sign boards: only this top share of the picture is read (faster)"),
    "ocr_min_conf": ("", "Sign boards: lines read less surely than this are ignored (0 to 1)"),
    "ocr_min_height": ("", "Sign boards: smaller text than this share of the picture height is ignored"),
    "ocr_same_ratio": ("", "Sign boards: two readings this similar count as the same board"),
    "board_show_s": ("s", "Sign boards: stay on screen this long"),
    "board_repeat_s": ("s", "Sign boards: the same board is not announced again within this time"),
    "merge_iou": ("", "Two boxes of the same class from the two models overlapping this much are one object"),
    "sign_model_min_conf": ("", "Road signs without a readable board: the model's name only from this confidence"),
    "board_sign_max_age_s": ("s", "Road signs: a board read within this time names the sign next to it"),
    "ocr_fuzzy_max": ("letters", "Sign boards: misread letters corrected towards sign words (0 = exact only)"),
    "road_objects_fps": ("fps", "Our own model (potholes, speed breakers, road signs): front checks per second"),
    "camera_height_m": ("m", "Phone height above the road (distance to potholes and speed breakers)"),
    "vehicle_close_m": ("m", "A car ahead or behind closer than this is orange, even if it is not coming closer"),
    "closing_speed_mps": ("m/s", "Within the alert distance, a car is orange only if it comes closer at least this fast"),
    "ttc_danger_s": ("s", "Orange if a car would reach us in less than this (time to collision)"),
    "path_width": ("", "Middle share of the lane our car drives in"),
    "path_min_overlap": ("", "A car ahead or behind must cover at least this share of our path to be orange"),
    "approach_max_m": ("m", "The time-to-collision rule only applies closer than this"),
    "approach_window_s": ("s", "Time window used to measure approach speed"),
    "track_low_conf": ("", "Low-confidence detections down to this still keep a track alive"),
    "track_iou": ("", "Minimum overlap to match a detection to an existing track"),
    "min_box_height_px": ("px", "Boxes smaller than this get no distance"),
    "smoother_alpha": ("", "How quickly box movement prediction reacts (0 to 1)"),
    "smoother_max_predict_s": ("s", "Boxes are moved forward at most this far between detections"),
    "smoother_drop_s": ("s", "A track not seen for this long is removed"),
    "voice_gap_s": ("s", "At least this long between two spoken warnings"),
    "voice_repeat_s": ("s", "The same warning is not spoken again within this time"),
    "record_seconds": ("s", "Incidents save this many seconds from every camera"),
    "record_fps": ("fps", "Frames per second kept for incident videos"),
    "incident_cooldown_s": ("s", "A second incident within this time is not saved"),
    "incident_auto": ("yes/no", "Save an incident by itself after a sudden brake or a hard jolt (seen in the front video)"),
    "side_own_car_width": ("", "Side cameras: our own car's body takes this share of the picture width (0 = off)"),
    "side_own_car_top": ("", "Side cameras: our own car's body starts this far down the picture"),
    "ignore_min_inside": ("", "A box is ignored when at least this share of it is inside an ignored area"),
    "sensor_brake": ("yes/no", "Sudden brake from the front phone's GPS speed / accelerometer, when it sends them"),
    "jolt_g": ("g", "Hard jolt from the phone's accelerometer: up/down jerk of at least this"),
    "incident_need_both": ("yes/no", "With phone sensors, a jolt counts only if the video and the sensors both felt it"),
    "incident_agree_s": ("s", "The video jolt and the sensor jolt must come within this time"),
    "incident_agree_g": ("g", "Phone jerk that confirms a jolt seen in the video"),
    "incident_agree_shift": ("", "Picture jump that confirms a jolt the sensors felt (share of the height)"),
    "crash_g": ("g", "Any jerk this big is a hard jolt (crash), even right after a pothole"),
    "sensor_axis_sign": ("", "+1 or -1: which way the phone reports 'along the car' (check on the real phone)"),
    "gps_brake_window_s": ("s", "Sudden brake from GPS: the speed fall is measured over this time"),
    "sensors_max_age_s": ("s", "A phone counts as sending sensors while a motion message came within this"),
    "brake_auto": ("yes/no", "Also look for sudden brakes in the video (off until phone sensors: too many false alarms)"),
    "incident_after_s": ("s", "Wait this long after a brake or jolt before saving, so the video shows what followed"),
    "incident_cause_cooldown_s": ("s", "The same cause (brake or jolt) is not saved again within this time"),
    "motion_every_n": ("", "Speed (optical flow) is measured on every n-th front picture; jolts on every one"),
    "motion_cut_response": ("", "Two pictures matching less than this are a different scene (video cut), not a jolt"),
    "brake_decel_mps2": ("m/s2", "Sudden brake: the car slows down at least this fast"),
    "brake_window_s": ("s", "Sudden brake: slowing down is measured over this time"),
    "brake_min_s": ("s", "Sudden brake: the hard slowing must last this long"),
    "brake_max_decel_mps2": ("m/s2", "Sudden brake: faster slowing than this is a measuring error"),
    "brake_confirm_s": ("s", "Sudden brake: the speed must stay down this long afterwards"),
    "motion_min_points": ("", "Speed readings from fewer road points than this are ignored"),
    "brake_min_speed_kmh": ("km/h", "Sudden brake: only from at least this speed"),
    "brake_drop_ratio": ("", "Sudden brake: the speed must fall by at least this share"),
    "jolt_shift": ("", "Hard jolt: the picture jumps by this share of its height in one step"),
    "jolt_factor": ("x", "Hard jolt: and by this many times the usual shaking of the last 2 s"),
    "jolt_crash_shift": ("", "Hard jolt: a jump this big counts even right after a pothole"),
    "jolt_flat_near_m": ("m", "A pothole or speed breaker this close is about to go under the car (for the jolt rule)"),
    "jolt_pothole_window_s": ("s", "A jolt this soon after a pothole or speed breaker is that pothole, not an incident"),
    "lane_check": ("yes/no", "Lane change check: warn when the car moves into the next lane and that side is not clear"),
    "lane_say_clear": ("yes/no", "Lane change check: also say 'Moving into left lane, left is clear'"),
    "lane_band_top": ("", "Lane lines are looked for from this height of the front picture (0 = top) ..."),
    "lane_band_bottom": ("", "... down to this height"),
    "lane_min_rows": ("", "A lane line must show in at least this many of about 16 rows"),
    "lane_min_width": ("", "Two lines closer than this share of the picture are not a lane"),
    "lane_one_line": ("yes/no", "Also use pictures where only one lane line shows (more warnings, more false ones)"),
    "lane_width_change": ("", "A lane this much wider or narrower than usual (a junction) is ignored"),
    "lane_width_reset": ("", "... unless it stays so for this many road model results (the road changed)"),
    "lane_cross_edge": ("", "A line crossing goes from at least this near one line to near the other"),
    "lane_width_alpha": ("", "How fast the remembered lane width follows the road"),
    "lane_max_offset": ("", "A place in the lane further than this from the middle is a misreading"),
    "lane_drift": ("", "Moving this share of the lane width from the car's usual place ..."),
    "lane_drift_s": ("s", "... for this long counts as moving into the next lane"),
    "lane_jump": ("", "The place jumping this much at once = a line passed under the car"),
    "lane_after_cross_s": ("s", "After a line crossing, the warning stays this long"),
    "lane_settle_s": ("s", "After a crossing, settling into the new lane is not another lane change"),
    "lane_baseline_s": ("s", "The car's usual place in its lane (phone mounting) is averaged over this"),
    "lane_warmup": ("", "Road model results needed before the first lane warning"),
    "lane_lost_s": ("s", "No lane lines for this long: the moment is forgotten"),
    "lane_side_m": ("m", "A car or person this close in that side's camera = the side is not clear"),
    "lane_back_m": ("m", "A car this close behind us in the next lane = the side is not clear"),
    "lane_side_max_age_s": ("s", "Only cars and people seen this recently count for the lane check"),
    "back_picture_mirrored": ("yes/no", "The back camera's picture is mirrored (the car's left is on the left of it)"),
    "jpeg_quality": ("", "JPEG quality the phones send (0 to 1)"),
    "stream_fps": ("fps", "Frames per second the phones send (old apps; each camera's own value in camera_stream wins)"),
    "adaptive_stream": ("yes/no", "Phones send fewer frames and lower quality by themselves when the Wi-Fi is slow"),
    "adaptive_rtt_ms": ("ms", "A round trip slower than this means the Wi-Fi is too slow"),
    "stream_width": ("px", "Width of the frames the phones send"),
    "stream_height": ("px", "Height of the frames the phones send"),
    "show_far": ("yes/no", "Also show things farther than their alert distance (white boxes)"),
    "backup_on_start": ("yes/no", "When the server starts, the backup videos play as the cameras that have no phone"),
    "show_all_cameras": ("yes/no", "Every camera's picture always shows (off: side and back only while they warn)"),
}

# How the Advanced settings screen shows each number: group, short title, min, max, step.
# The same ranges are checked by PATCH /api/settings.
ADVANCED_UI: dict[str, tuple[str, str, float, float, float]] = {
    "vehicle_close_m": ("Cars ahead and behind", "Very close", 2, 20, 0.5),
    "closing_speed_mps": ("Cars ahead and behind", "Coming-closer speed", 0.5, 10, 0.5),
    "ttc_danger_s": ("Cars ahead and behind", "Time to collision", 1, 8, 0.5),
    "approach_max_m": ("Cars ahead and behind", "Time-to-collision range", 5, 50, 1),
    "approach_window_s": ("Cars ahead and behind", "Speed measuring window", 0.3, 3, 0.1),
    "path_width": ("Cars ahead and behind", "Our path width (share of lane)", 0.2, 1, 0.05),
    "path_min_overlap": ("Cars ahead and behind", "Must cover our path at least", 0.05, 1, 0.05),
    "hold_seconds": ("Warnings", "Hold time", 0, 5, 0.1),
    "caution_factor": ("Warnings", "Yellow zone (x alert distance)", 1, 3, 0.1),
    "confirm_detections": ("Warnings", "Seen in a row before warning", 1, 10, 1),
    "side_min_track_s": ("Warnings", "Side cameras: time in view", 0, 5, 0.1),
    "peripheral_side_factor": ("Warnings", "Peripheral vision: earlier on sides", 1, 3, 0.1),
    "road_width_factor": ("Road area", "Road area width (x lane)", 1, 4, 0.1),
    "road_above_horizon": ("Road area", "Road area above horizon", 0, 0.3, 0.01),
    "road_filter": ("Road area", "Only show objects on the road", 0, 1, 1),
    "road_auto": ("Road area", "Find the road automatically", 0, 1, 1),
    "road_fps": ("Road area", "Road model runs per second", 1, 10, 1),
    "road_max_age_s": ("Road area", "Use a road result for up to", 0.5, 10, 0.5),
    "road_check_side": ("Road area", "Road check: left/right of a car", 0, 0.1, 0.01),
    "road_check_below": ("Road area", "Road check: below a car", 0, 0.15, 0.01),
    "people_road_side": ("Road area", "Road check: left/right of a person", 0, 0.1, 0.005),
    "people_road_below": ("Road area", "Road check: below a person", 0, 0.15, 0.005),
    "road_min_area": ("Road area", "Ignore road pieces smaller than", 0, 0.1, 0.005),
    "road_min_found": ("Road area", "Too little road found: use Lane setup", 0, 0.3, 0.01),
    "conf": ("Detection", "Minimum confidence", 0.05, 0.95, 0.05),
    "road_info_min_conf": ("Detection", "Lights and stop signs: minimum confidence", 0.05, 0.95, 0.05),
    "night_enhance": ("Night vision", "Brighten dark pictures for the AI", 0, 1, 1),
    "night_dark_level": ("Night vision", "Dark below brightness", 10, 150, 5),
    "night_clahe_clip": ("Night vision", "Local contrast strength", 1, 8, 0.5),
    "night_gamma": ("Night vision", "Brightening curve", 1, 3, 0.1),
    "ocr_fps": ("Sign boards (reading)", "Pictures read per second", 0.5, 5, 0.5),
    "ocr_top": ("Sign boards (reading)", "Read only the top part", 0.3, 1, 0.05),
    "ocr_min_conf": ("Sign boards (reading)", "Minimum reading confidence", 0.05, 0.95, 0.05),
    "ocr_min_height": ("Sign boards (reading)", "Smallest text height", 0.005, 0.2, 0.005),
    "ocr_same_ratio": ("Sign boards (reading)", "Same board if this similar", 0.3, 1, 0.05),
    "board_show_s": ("Sign boards (reading)", "Show a board for", 1, 20, 1),
    "board_repeat_s": ("Sign boards (reading)", "Do not repeat a board for", 0, 120, 5),
    "merge_iou": ("Road objects model", "Same object from both models: overlap", 0.3, 1, 0.05),
    "sign_model_min_conf": ("Road objects model", "Road sign name only from", 0.3, 1, 0.05),
    "board_sign_max_age_s": ("Sign boards (reading)", "Board names a nearby sign for", 0.5, 10, 0.5),
    "ocr_fuzzy_max": ("Sign boards (reading)", "Fix misread letters (up to)", 0, 2, 1),
    "road_objects_fps": ("Road objects model", "Front checks per second", 1, 20, 1),
    "camera_height_m": ("Road objects model", "Phone height above the road", 0.5, 3, 0.1),
    "iou": ("Detection", "Box overlap merge", 0.1, 0.95, 0.05),
    "imgsz": ("Detection", "YOLO image size", 320, 1280, 32),
    "cv_threads": ("Detection", "OpenCV CPU threads", 0, 64, 1),
    "torch_threads": ("Detection", "Torch CPU threads", 0, 64, 1),
    "include_other_vehicles": ("Detection", "Bus, truck, bike count as vehicles", 0, 1, 1),
    "hfov_deg": ("Detection", "Camera field of view", 40, 120, 1),
    "min_box_height_px": ("Detection", "Smallest box with a distance", 1, 50, 1),
    "track_low_conf": ("Tracking", "Low confidence that keeps a track", 0.05, 0.9, 0.05),
    "track_iou": ("Tracking", "Overlap to match a track", 0.05, 0.9, 0.05),
    "smoother_alpha": ("Tracking", "Movement prediction speed", 0.05, 1, 0.05),
    "smoother_max_predict_s": ("Tracking", "Predict boxes up to", 0, 1, 0.05),
    "smoother_drop_s": ("Tracking", "Forget a track after", 0.2, 5, 0.1),
    "record_seconds": ("Incidents", "Seconds saved per incident", 10, 120, 5),
    "record_fps": ("Incidents", "Frames per second in incident videos", 2, 30, 1),
    "incident_cooldown_s": ("Incidents", "Ignore another save for", 0, 120, 1),
    "incident_auto": ("Incidents", "Save after a sudden brake or jolt", 0, 1, 1),
    "side_own_car_width": ("Cameras", "Side cameras: own car width", 0, 0.6, 0.05),
    "side_own_car_top": ("Cameras", "Side cameras: own car starts at", 0, 0.9, 0.05),
    "ignore_min_inside": ("Cameras", "Ignore a box when inside by", 0.1, 1, 0.05),
    "sensor_brake": ("Incidents", "Sudden brake from phone sensors", 0, 1, 1),
    "jolt_g": ("Incidents", "Phone jolt at least (g)", 0.2, 5, 0.1),
    "incident_need_both": ("Incidents", "Video and sensors must agree", 0, 1, 1),
    "incident_agree_s": ("Incidents", "Agree within", 0.2, 5, 0.1),
    "incident_agree_g": ("Incidents", "Sensor jerk that confirms", 0.1, 5, 0.1),
    "incident_agree_shift": ("Incidents", "Picture jump that confirms", 0.005, 0.2, 0.005),
    "crash_g": ("Incidents", "Phone crash at least (g)", 1, 10, 0.5),
    "sensor_axis_sign": ("Incidents", "Phone axis sign", -1, 1, 2),
    "gps_brake_window_s": ("Incidents", "GPS brake window", 1, 10, 0.5),
    "sensors_max_age_s": ("Incidents", "Sensors count as on for", 0.5, 30, 0.5),
    "brake_auto": ("Incidents", "Sudden brake from the video (test only)", 0, 1, 1),
    "incident_after_s": ("Incidents", "Keep recording after it for", 0, 20, 1),
    "incident_cause_cooldown_s": ("Incidents", "Same cause not again for", 0, 300, 5),
    "motion_every_n": ("Incidents", "Speed on every n-th picture", 1, 5, 1),
    "motion_cut_response": ("Incidents", "Scene cut below match", 0, 0.5, 0.01),
    "brake_decel_mps2": ("Incidents", "Sudden brake: slowing at least", 1, 10, 0.5),
    "brake_window_s": ("Incidents", "Sudden brake: measured over", 0.2, 2, 0.1),
    "brake_min_s": ("Incidents", "Sudden brake: lasting at least", 0, 2, 0.1),
    "brake_max_decel_mps2": ("Incidents", "Sudden brake: measuring error above", 5, 20, 0.5),
    "brake_confirm_s": ("Incidents", "Sudden brake: speed stays down for", 0, 3, 0.1),
    "motion_min_points": ("Incidents", "Speed needs road points", 8, 100, 1),
    "brake_min_speed_kmh": ("Incidents", "Sudden brake: from at least", 0, 80, 5),
    "brake_drop_ratio": ("Incidents", "Sudden brake: speed falls by", 0, 1, 0.05),
    "jolt_shift": ("Incidents", "Hard jolt: picture jumps by", 0.01, 0.5, 0.01),
    "jolt_factor": ("Incidents", "Hard jolt: times usual shaking", 1, 10, 0.5),
    "jolt_crash_shift": ("Incidents", "Hard jolt: always counts from", 0.05, 0.6, 0.01),
    "jolt_flat_near_m": ("Incidents", "Pothole counts as under the car within", 2, 20, 1),
    "jolt_pothole_window_s": ("Incidents", "Jolt after a pothole ignored for", 0, 5, 0.1),
    "voice_gap_s": ("Voice", "Gap between spoken warnings", 0, 15, 0.5),
    "voice_repeat_s": ("Voice", "Do not repeat the same warning for", 0, 120, 1),
    "lane_check": ("Lane change", "Check lane changes", 0, 1, 1),
    "lane_say_clear": ("Lane change", "Also say when the side is clear", 0, 1, 1),
    "lane_band_top": ("Lane change", "Look for lines from height", 0.3, 0.98, 0.01),
    "lane_band_bottom": ("Lane change", "Look for lines down to", 0.35, 1, 0.01),
    "lane_min_rows": ("Lane change", "A line needs rows", 1, 16, 1),
    "lane_min_width": ("Lane change", "Narrowest lane", 0.01, 0.9, 0.01),
    "lane_one_line": ("Lane change", "Use pictures with one line", 0, 1, 1),
    "lane_width_change": ("Lane change", "Ignore a lane width change of", 0.05, 2, 0.05),
    "lane_width_reset": ("Lane change", "New width accepted after", 1, 100, 1),
    "lane_cross_edge": ("Lane change", "Crossing starts this near a line", 0, 0.5, 0.05),
    "lane_width_alpha": ("Lane change", "Lane width follows by", 0.05, 1, 0.05),
    "lane_max_offset": ("Lane change", "Misreading beyond", 0.5, 2, 0.05),
    "lane_drift": ("Lane change", "Moved from the usual place by", 0.05, 1, 0.05),
    "lane_drift_s": ("Lane change", "... for at least", 0, 5, 0.1),
    "lane_jump": ("Lane change", "Line crossing jump", 0.1, 2, 0.05),
    "lane_after_cross_s": ("Lane change", "Warning stays after a crossing", 0, 10, 0.5),
    "lane_settle_s": ("Lane change", "Settling after a crossing", 0, 20, 0.5),
    "lane_baseline_s": ("Lane change", "Usual place averaged over", 1, 300, 1),
    "lane_warmup": ("Lane change", "Results before the first warning", 1, 100, 1),
    "lane_lost_s": ("Lane change", "Forget after no lines for", 0.5, 30, 0.5),
    "lane_side_m": ("Lane change", "Side not clear within", 1, 60, 1),
    "lane_back_m": ("Lane change", "Car behind counts within", 1, 80, 1),
    "lane_side_max_age_s": ("Lane change", "Seen within the last", 0.2, 10, 0.1),
    "back_picture_mirrored": ("Cameras", "Back picture is mirrored", 0, 1, 1),
    "jpeg_quality": ("Phone stream", "JPEG quality", 0.3, 0.95, 0.05),
    "stream_fps": ("Phone stream", "Frames per second", 5, 30, 1),
    "adaptive_stream": ("Phone stream", "Slow down on weak Wi-Fi", 0, 1, 1),
    "adaptive_rtt_ms": ("Phone stream", "Slow Wi-Fi above", 100, 2000, 50),
    "stream_width": ("Phone stream", "Frame width", 320, 1280, 16),
    "stream_height": ("Phone stream", "Frame height", 180, 720, 9),
    "show_far": ("Boxes", "Show far things too", 0, 1, 1),
    "backup_on_start": ("Cameras", "Backup videos when the server starts", 0, 1, 1),
    "show_all_cameras": ("Cameras", "Always show every camera", 0, 1, 1),
}

# What the Advanced settings screen shows (2026-12-14, the team asked for a simple screen for drivers
# who are not technical): a few plain options, in this order. Every other number in ADVANCED_UI keeps
# its default and can still be changed with PATCH /api/settings (GET /api/settings/advanced?all=true
# lists them all for the team). Name -> (group, title, plain description).
SIMPLE_UI: dict[str, tuple[str, str, str]] = {
    "show_all_cameras": ("Screen", "Always show every camera",
                         "Show all four cameras all the time. Off: the side and back cameras stay dark until something is near."),
    "show_far": ("Screen", "Show far things too", "Also draw boxes around things farther away than the warning distance."),
    "voice_gap_s": ("Voice", "Pause between warnings", "Seconds of quiet between two spoken warnings."),
    "voice_repeat_s": ("Voice", "Repeat the same warning after", "The same warning is not said again before this many seconds."),
    "lane_check": ("Driving help", "Warn when changing lanes",
                   "Tells you if a car is beside or behind you when you move into another lane."),
    "lane_say_clear": ("Driving help", "Say when the lane is clear", "Also says \"left is clear\" when you change lanes safely."),
    "night_enhance": ("Driving help", "Brighten dark roads", "Makes dark pictures brighter so cars and people are found at night."),
    "incident_auto": ("Saved incidents", "Save by itself after a hard jolt",
                      "When the car jolts hard (for example a crash), the last moments of every camera are saved."),
    "record_seconds": ("Saved incidents", "Seconds saved", "How many seconds of every camera are saved for one incident."),
}

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "driving_assistant.db"
# The team's settings (2026-12-14): one file in git, so every laptop runs with the same settings as
# the team laptop. Made by `python server/tools/server_helper.py save-team-settings`.
TEAM_FILE = Path(__file__).resolve().parents[2] / "team_settings.json"
LOCAL_KEYS = ("device", "model")  # belong to each laptop's hardware, never shared


def _now() -> str:
    """The time now, for updated_at."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def zone_to_corners(z: Zone) -> list[list[float]]:
    """A danger area as corner points for the warning_areas table."""
    if z.polygon:
        return [[x, y] for x, y in z.polygon]
    return [[z.x_min, z.y_min], [z.x_max, z.y_min], [z.x_max, z.y_max], [z.x_min, z.y_max]]


def object_of_class(cls: str) -> str:
    """The object_settings row of a YOLO class."""
    return group_of(cls)


class Database:
    """The SQLite file with the settings and saved incidents; only the server opens it."""
    def __init__(self, path: Path | str = DEFAULT_DB) -> None:
        """Open (or create) the database and its tables."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- connection ----------------
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """A short connection for one job (safe from any thread)."""
        with closing(sqlite3.connect(self.path, timeout=5)) as con:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            with con:  # one transaction: commit on success, roll back on error
                yield con

    def init(self, defaults: Settings | None = None) -> None:
        """Create the tables and fill in any missing rows with the recommended values.

        Safe to run on every start: rows that already exist are never overwritten.
        """
        d = defaults or Settings()
        with self.connect() as con:
            con.execute("PRAGMA journal_mode = WAL")
            con.executescript(SCHEMA)
            # 2026-12-09: each camera has its own horizon (was one flat_horizon setting).
            if "horizon_y" not in {r["name"] for r in con.execute("PRAGMA table_info(cameras)")}:
                con.execute("ALTER TABLE cameras ADD COLUMN horizon_y REAL NOT NULL DEFAULT 0.45 "
                            "CHECK (horizon_y BETWEEN 0.05 AND 0.95)")
            # 2026-12-18: each camera sends its own frame rate and picture size.
            have = {r["name"] for r in con.execute("PRAGMA table_info(cameras)")}
            for col in ("stream_fps", "stream_width", "stream_height"):
                if col not in have:
                    con.execute(f"ALTER TABLE cameras ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")
            for cam, st in d.camera_stream.items():
                con.execute("UPDATE cameras SET stream_fps = ?, stream_width = ?, stream_height = ? "
                            "WHERE name = ? AND stream_fps = 0", (st.fps, st.width, st.height, cam))
            con.execute("DELETE FROM advanced_settings WHERE name = 'flat_horizon'")
            # 2026-12-13: boxes use the alert distances of Detection and alerts instead.
            con.execute("DELETE FROM advanced_settings WHERE name IN ('show_car_m', 'show_bike_m', 'show_person_m')")
            # 2026-12-09: which way the side phones look (for our own car's body in their picture).
            if "side_camera_facing" not in {r["name"] for r in con.execute("PRAGMA table_info(general_settings)")}:
                con.execute("ALTER TABLE general_settings ADD COLUMN side_camera_facing TEXT NOT NULL DEFAULT 'rear' "
                            "CHECK (side_camera_facing IN ('rear', 'forward'))")
            if con.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
                con.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
            self._write(con, d, overwrite=False)
            # Phase 3 part 1: traffic lights now work (older databases still say "later").
            con.execute("UPDATE object_settings SET phase = 1 WHERE phase = 3")
            # 2026-12-09: a board is not repeated within 25 s (was 20). Only the old default is moved.
            con.execute("UPDATE advanced_settings SET value = 25 WHERE name = 'board_repeat_s' AND value = 20")
            # 2026-12-13: boards are read from the top 90% (was 70%: the lower lines were cut off).
            con.execute("UPDATE advanced_settings SET value = 0.9 WHERE name = 'ocr_top' AND value = 0.7")
            # 2026-12-14: no green road shape any more, and no road filtering by default (the old
            # default "on" is moved to the new "off").
            con.execute("DELETE FROM advanced_settings WHERE name = 'show_road'")
            con.execute("UPDATE advanced_settings SET value = 0 WHERE name IN ('road_auto', 'road_filter') AND value = 1")

    # ---------------- settings: Settings -> rows ----------------
    def _write(self, con: sqlite3.Connection, s: Settings, overwrite: bool) -> None:
        """Write every setting into its table."""
        verb = "INSERT OR REPLACE" if overwrite else "INSERT OR IGNORE"
        con.execute(
            f"{verb} INTO general_settings (id, voice_on, beep_on, voice_volume, speech_speed, mirror_on, updated_at, "
            "side_camera_facing) VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
            (int(s.voice), int(s.beep), round(s.volume * 100), s.speech_speed, int(s.ar_mirror), _now(),
             s.side_camera_facing),
        )
        for name, (title, desc) in VISION_TYPES.items():
            con.execute(f"{verb} INTO vision_types VALUES (?, ?, ?, ?)", (name, title, desc, int(getattr(s.vision, name))))
        for name, a in s.alerts.items():
            con.execute(
                f"{verb} INTO object_settings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, a.title or name, int(a.is_safety), int(a.detect), int(a.announce), a.alert_at_m,
                 a.recommended_m, a.min_m, a.max_m, int(a.show_text), a.phase),
            )
        for cls, h in s.real_heights_m.items():
            if cls in COCO_IDS:
                con.execute(f"{verb} INTO yolo_classes VALUES (?, ?, ?, ?)", (cls, object_of_class(cls), COCO_IDS[cls], h))
        from app.models.schemas import stream_for

        for cam in POSITIONS:
            st = stream_for(s, cam)
            con.execute(
                f"{verb} INTO cameras (name, checks_per_second, is_on, horizon_y, stream_fps, stream_width, stream_height) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (cam, getattr(s.det_fps, cam), int(s.camera_on.get(cam, True)), s.horizon_y.get(cam, 0.45),
                 st.fps, st.width, st.height),
            )
        for cam, r in s.ignore_regions.items():
            if r is not None:
                con.execute(f"{verb} INTO ignore_areas VALUES (?, ?, ?, ?, ?)", (cam, r.x1, r.y1, r.x2, r.y2))
            elif overwrite:
                con.execute("DELETE FROM ignore_areas WHERE camera = ?", (cam,))
        for key, z in s.zones.items():
            cam, obj = key.split("_", 1)
            corners = json.dumps(zone_to_corners(z))
            if overwrite:
                con.execute(
                    "INSERT INTO warning_areas (camera, object, corners) VALUES (?, ?, ?) "
                    "ON CONFLICT (camera, object) DO UPDATE SET corners = excluded.corners",
                    (cam, obj, corners),
                )
            else:
                con.execute("INSERT OR IGNORE INTO warning_areas (camera, object, corners) VALUES (?, ?, ?)", (cam, obj, corners))
        for field, (unit, desc) in ADVANCED.items():
            value = float(getattr(s, field))
            if overwrite:
                con.execute(
                    "INSERT INTO advanced_settings VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (name) DO UPDATE SET value = excluded.value",
                    (field, value, unit, desc),
                )
            else:
                con.execute("INSERT OR IGNORE INTO advanced_settings VALUES (?, ?, ?, ?)", (field, value, unit, desc))

    def save_settings(self, s: Settings) -> None:
        """Save changed settings."""
        with self.connect() as con:
            self._write(con, s, overwrite=True)

    def apply_team_settings(self, path: Path = TEAM_FILE) -> bool:
        """Write the team's settings file into this database once per version of the file.

        Why: each laptop keeps its own settings in SQLite, so a fresh copy from GitHub started with the
        code defaults and looked different (e.g. the green road). Every laptop now gets the team
        laptop's settings when the file is new or changed; changes made on this laptop later are kept
        until the file changes again. Returns True when the settings were written."""
        if not path.is_file():
            return False
        raw = path.read_bytes()
        digest = hashlib.sha1(raw).hexdigest()
        with self.connect() as con:
            con.execute("CREATE TABLE IF NOT EXISTS team_settings (id INTEGER PRIMARY KEY CHECK (id = 1), "
                        "file_hash TEXT NOT NULL, applied_at TEXT NOT NULL)")
            row = con.execute("SELECT file_hash FROM team_settings WHERE id = 1").fetchone()
            if row is not None and row["file_hash"] == digest:
                return False
        data = self.load_settings().model_dump()
        data.update({k: v for k, v in json.loads(raw).items() if k not in LOCAL_KEYS})
        self.save_settings(Settings.model_validate(data))
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO team_settings VALUES (1, ?, ?)",
                        (digest, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return True

    def export_team_settings(self, path: Path = TEAM_FILE) -> Path:
        """Save this laptop's settings as the team's settings file (without its hardware keys)."""
        data = json.loads(self.load_settings().model_dump_json())
        for k in LOCAL_KEYS:
            data.pop(k, None)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    # ---------------- settings: rows -> Settings ----------------
    def load_settings(self, base: Settings | None = None) -> Settings:
        """Build a Settings object from the tables. Values not stored (model, device) come from `base`."""
        data: dict[str, Any] = (base or Settings()).model_dump()
        with self.connect() as con:
            g = con.execute("SELECT * FROM general_settings WHERE id = 1").fetchone()
            if g:
                data.update(voice=bool(g["voice_on"]), beep=bool(g["beep_on"]), volume=g["voice_volume"] / 100,
                            speech_speed=g["speech_speed"], ar_mirror=bool(g["mirror_on"]))
                if "side_camera_facing" in g.keys():
                    data["side_camera_facing"] = g["side_camera_facing"]
            for r in con.execute("SELECT * FROM vision_types"):
                data["vision"][r["name"]] = bool(r["is_chosen"])
            alerts = {}
            for r in con.execute("SELECT * FROM object_settings"):
                alerts[r["name"]] = {
                    "title": r["title"], "is_safety": bool(r["is_safety"]), "detect": bool(r["detect"]),
                    "announce": bool(r["announce"]), "alert_at_m": r["alert_distance_m"],
                    "recommended_m": r["recommended_distance_m"], "min_m": r["min_distance_m"],
                    "max_m": r["max_distance_m"], "show_text": bool(r["show_text"]), "phase": r["phase"],
                }
            if alerts:
                data["alerts"] = alerts
            heights = {r["name"]: r["usual_height_m"] for r in con.execute("SELECT * FROM yolo_classes")}
            if heights:
                data["real_heights_m"] = {**Settings().real_heights_m, **heights}  # classes of our own model are not YOLO-COCO rows
            for r in con.execute("SELECT * FROM cameras"):
                data["det_fps"][r["name"]] = r["checks_per_second"]
                data["camera_on"][r["name"]] = bool(r["is_on"])
                data.setdefault("horizon_y", {p: 0.45 for p in POSITIONS})[r["name"]] = r["horizon_y"] if "horizon_y" in r.keys() else 0.45
                if "stream_fps" in r.keys() and r["stream_fps"] > 0:
                    data["camera_stream"][r["name"]] = {"fps": r["stream_fps"], "width": r["stream_width"],
                                                        "height": r["stream_height"]}
            zones = {}
            for r in con.execute("SELECT * FROM warning_areas"):
                zones[f"{r['camera']}_{r['object']}"] = {"polygon": json.loads(r["corners"])}
            if zones:
                data["zones"] = zones
            data["ignore_regions"] = {p: None for p in POSITIONS}
            for r in con.execute("SELECT * FROM ignore_areas"):
                data["ignore_regions"][r["camera"]] = {"x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"]}
            fields = Settings.model_fields
            for r in con.execute("SELECT name, value FROM advanced_settings"):
                f = fields.get(r["name"])
                if f is None:
                    continue  # old row for a setting that no longer exists
                typ = f.annotation
                v = r["value"]
                data[r["name"]] = bool(v) if typ is bool else int(v) if typ is int else v
        return Settings.model_validate(data)

    def reset_alerts(self) -> None:
        """'Reset to recommended' (slide 35)."""
        with self.connect() as con:
            con.execute("UPDATE object_settings SET alert_distance_m = recommended_distance_m")

    # ---------------- incidents ----------------
    def add_incident(self, cause: str, happened_at: datetime, length_s: int = 90, front_picture: str | None = None,
                     videos: dict[str, str] | None = None, warnings: list[IncidentWarning] | None = None) -> int:
        """Add an incident and the warnings before it."""
        with self.connect() as con:
            cur = con.execute(
                "INSERT INTO incidents (cause, happened_at, length_s, front_picture) VALUES (?, ?, ?, ?)",
                (cause, happened_at.isoformat(timespec="seconds"), length_s, front_picture),
            )
            iid = int(cur.lastrowid)
            for cam, path in (videos or {}).items():
                con.execute("INSERT INTO incident_videos (incident, camera, video_file) VALUES (?, ?, ?)", (iid, cam, path))
            for w in warnings or []:
                con.execute(
                    "INSERT INTO incident_warnings (incident, camera, time_in_video_s, message, distance_m, colour, was_spoken) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (iid, w.camera, w.time_in_video_s, w.message, w.distance_m, w.colour, int(w.was_spoken)),
                )
        return iid

    def _incident(self, con: sqlite3.Connection, row: sqlite3.Row, full: bool) -> Incident:
        """An incident row with its videos and warnings."""
        videos = {r["camera"]: r["video_file"] for r in con.execute(
            "SELECT camera, video_file FROM incident_videos WHERE incident = ?", (row["id"],))}
        warnings = []
        if full:
            warnings = [
                IncidentWarning(camera=r["camera"], time_in_video_s=r["time_in_video_s"], message=r["message"],
                                distance_m=r["distance_m"], colour=r["colour"], was_spoken=bool(r["was_spoken"]))
                for r in con.execute("SELECT * FROM incident_warnings WHERE incident = ? ORDER BY time_in_video_s", (row["id"],))
            ]
        return Incident(id=row["id"], cause=row["cause"], happened_at=datetime.fromisoformat(row["happened_at"]),
                        length_s=row["length_s"], front_picture=row["front_picture"], videos=videos, warnings=warnings)

    def list_incidents(self, limit: int = 100) -> list[Incident]:
        """Incidents, newest first."""
        with self.connect() as con:
            rows = con.execute("SELECT * FROM incidents ORDER BY happened_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
            return [self._incident(con, r, full=False) for r in rows]

    def count_incidents(self) -> int:
        """How many incidents are saved."""
        with self.connect() as con:
            return con.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]

    def get_incident(self, iid: int) -> Incident | None:
        """One incident with everything."""
        with self.connect() as con:
            row = con.execute("SELECT * FROM incidents WHERE id = ?", (iid,)).fetchone()
            return self._incident(con, row, full=True) if row else None

    def delete_incident(self, iid: int, files_root: Path | None = None) -> bool:
        """Delete the incident, its video and warning rows (cascade) and its folder."""
        with self.connect() as con:
            n = con.execute("DELETE FROM incidents WHERE id = ?", (iid,)).rowcount
        if n and files_root is not None:
            shutil.rmtree(files_root / str(iid), ignore_errors=True)
        return bool(n)

    # ---------------- for reports and debugging ----------------
    def table_counts(self) -> dict[str, int]:
        """Rows in every table (tests and checks)."""
        with self.connect() as con:
            names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
            return {n: con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}
