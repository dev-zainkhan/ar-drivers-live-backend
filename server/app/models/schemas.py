"""Pydantic models shared by the whole server (DESIGN.md section 3.8)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Position = Literal["front", "left", "right", "back"]
Level = Literal["none", "caution", "danger", "info"]  # white, yellow, orange, blue

POSITIONS: tuple[Position, ...] = ("front", "left", "right", "back")


class CameraRates(BaseModel):
    """Detection checks per second of each camera."""
    front: float = 20
    back: float = 10
    left: float = 8
    right: float = 8


class ObjectAlert(BaseModel):
    """One row of the 'Detection & alerts' screen (slide 35). Stored in `object_settings`."""

    title: str = ""
    is_safety: bool = False  # "Safety" badge on the slide
    detect: bool = True
    announce: bool = True
    alert_at_m: float
    recommended_m: float = 0  # "Reset to recommended" restores this
    min_m: float = 1  # the minus button stops here
    max_m: float = 50  # the plus button stops here
    show_text: bool = False
    phase: int = 1  # 1 = works now, 3 = later (signs, potholes...)

    @model_validator(mode="after")
    def _check_range(self) -> "ObjectAlert":
        """The alert distance must stay between min and max."""
        if not self.recommended_m:
            self.recommended_m = self.alert_at_m
        if not (0 < self.min_m <= self.alert_at_m <= self.max_m):
            raise ValueError(f"alert distance {self.alert_at_m} m must be between {self.min_m} and {self.max_m} m")
        return self


class CameraStream(BaseModel):
    """What one camera sends: frames per second and picture size (2026-12-18). The screen only needs
    a smooth picture where the driver looks most (front); the other cameras send fewer frames, which
    saves Wi-Fi. The front picture is bigger so far sign boards can be read."""
    fps: int = Field(30, ge=5, le=30)
    width: int = Field(640, ge=320, le=1280)
    height: int = Field(360, ge=180, le=720)


def _default_camera_stream() -> dict[str, "CameraStream"]:
    """Front 30 fps at 960x540, back 15 fps, sides 12 fps at 640x360."""
    return {
        "front": CameraStream(fps=30, width=960, height=540),
        "back": CameraStream(fps=15),
        "left": CameraStream(fps=12),
        "right": CameraStream(fps=12),
    }


class VisionType(BaseModel):
    """The driver's vision problems (Vision type screen)."""
    peripheral_vision: bool = False
    night_blindness: bool = False
    night_vision: bool = False


class Zone(BaseModel):
    """Warning zone in normalised 0..1 coordinates, tested with an object's bottom-centre point.

    If `polygon` is set (list of [x, y] corners) the point must be inside it; this is used
    for the lane trapezoid, which narrows towards the horizon. Otherwise the point must be
    inside the x/y band.
    """

    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    polygon: list[tuple[float, float]] | None = None


class Region(BaseModel):
    """A rectangle of one camera's picture, normalised 0..1 (x1, y1 top-left; x2, y2 bottom-right).

    Used to ignore a part of the picture, e.g. our own dashboard or bonnet at the bottom of the
    front camera: a detection whose box centre is inside it is dropped.
    """

    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _check_order(self) -> "Region":
        """A region needs x1 < x2 and y1 < y2."""
        if not (self.x1 < self.x2 and self.y1 < self.y2):
            raise ValueError("region needs x1 < x2 and y1 < y2")
        return self

    def contains(self, x: float, y: float) -> bool:
        """Is the point inside the region?"""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


def lane(bottom_left: float, bottom_right: float, top_left: float, top_right: float, top_y: float) -> Zone:
    """Trapezoid from the bottom edge of the frame up to `top_y` (about the horizon)."""
    return Zone(polygon=[(bottom_left, 1.0), (bottom_right, 1.0), (top_right, top_y), (top_left, top_y)])


def _default_alerts() -> dict[str, ObjectAlert]:
    # Recommended values from slide 35. Min/max: the slide shows "+" turned off at 20 m for
    # vehicles and potholes; the other limits are our choice.
    """The rows of Detection and alerts with their recommended distances."""
    return {
        "vehicles": ObjectAlert(title="Vehicles", is_safety=True, alert_at_m=20, min_m=5, max_m=20),
        "people": ObjectAlert(title="People", is_safety=True, alert_at_m=6, min_m=2, max_m=15),
        "traffic_lights": ObjectAlert(title="Traffic lights", is_safety=True, alert_at_m=15, min_m=5, max_m=30),
        "traffic_signs": ObjectAlert(title="Traffic signs", alert_at_m=17, show_text=True, min_m=5, max_m=30),
        "speed_breakers": ObjectAlert(title="Speed breakers", alert_at_m=14, min_m=5, max_m=30),
        "potholes": ObjectAlert(title="Potholes", alert_at_m=20, min_m=5, max_m=20),
        "sign_boards": ObjectAlert(title="Sign boards", alert_at_m=6, announce=False, show_text=True, min_m=2, max_m=15),
    }


def _default_zones() -> dict[str, Zone]:
    # Keys: "<camera>_<group>" where group is "people" or "vehicles" (section 3.6).
    """Default danger areas: own lane on front and back, the lower band on the sides."""
    return {
        # Own lane: wide at the bottom of the frame, narrow near the horizon, so cars
        # parked at the roadside fall outside it. People get a wider band (crossing).
        "front_people": lane(0.05, 0.95, 0.38, 0.62, 0.45),
        "front_vehicles": lane(0.18, 0.82, 0.45, 0.55, 0.45),
        "left_people": Zone(y_min=0.30),
        "left_vehicles": Zone(y_min=0.30),
        "right_people": Zone(y_min=0.30),
        "right_vehicles": Zone(y_min=0.30),
        "back_people": lane(0.05, 0.95, 0.38, 0.62, 0.45),
        "back_vehicles": lane(0.18, 0.82, 0.45, 0.55, 0.45),
    }


def stream_for(settings: "Settings", position: str) -> CameraStream:
    """The frame rate and size this camera should send (its camera_stream entry)."""
    return settings.camera_stream.get(position) or CameraStream(
        fps=settings.stream_fps, width=settings.stream_width, height=settings.stream_height)


class Settings(BaseModel):
    """Every setting of the system; checked here, saved in SQLite, shared with every app."""
    model: str = "yolov8n.pt"
    device: str = "cuda:0"
    imgsz: int = 640
    # CPU threads for OpenCV and torch (whole server, read at start). Their default is one per CPU
    # (12 here): with 4 backup videos they fought each other and the front camera got ~14 checks/s;
    # with 1 and 2 it got 15-17 (measured 2026-12-10, KAAM 4). Set once in create_app.
    cv_threads: int = Field(1, ge=0, le=64)  # 0 = OpenCV's own default
    torch_threads: int = Field(2, ge=0, le=64)  # 0 = torch's own default
    conf: float = 0.35
    iou: float = 0.5
    det_fps: CameraRates = Field(default_factory=CameraRates)
    camera_on: dict[str, bool] = Field(default_factory=lambda: {p: True for p in POSITIONS})
    include_other_vehicles: bool = True  # bus, truck, motorcycle, bicycle -> vehicle
    hfov_deg: float = 67  # across the long side of the picture (Galaxy A16 main camera, about 26 mm)
    hold_seconds: float = 1.0
    caution_factor: float = 1.5
    confirm_detections: int = 2  # seen in N consecutive detections before warning
    track_low_conf: float = 0.15  # second-stage (low score) association, ByteTrack style
    track_iou: float = 0.3  # min IoU to match a detection to a track
    min_box_height_px: float = 4.0  # smaller boxes get no distance estimate
    voice_gap_s: float = 4.0  # viewers speak at most one sentence per this many seconds
    voice_repeat_s: float = 15.0  # the same warning (code) is not spoken again within this time
    # Vehicles ahead / behind (front and back cameras), so a car simply driving in front of us
    # in city traffic is not orange all the time:
    vehicle_close_m: float = 7.0  # closer than this is orange even if it is not coming closer
    closing_speed_mps: float = 2.0  # within the alert distance, orange only if it comes closer at least this fast
    ttc_danger_s: float = 3.0  # orange if it would reach us in less than this (time to collision)
    # Our path: the middle part of the lane our car drives in (share of the lane width). The
    # coming-closer rules apply only there, so parked cars at the lane edge we drive past stay yellow.
    path_width: float = 0.6
    path_min_overlap: float = 0.3  # a car must cover at least this share of our path to be orange
    # Left/right cameras: a parked car passes the side camera in well under a second while
    # we drive; an overtaking car stays longer. Warn only after this long in view.
    side_min_track_s: float = 0.8
    # Only objects on the road are shown: the own lane widened this many times (front/back),
    # from the bottom of the picture up to a little above the horizon.
    road_width_factor: float = 2.0
    road_above_horizon: float = 0.04
    # Automatic road area (app/core/road.py): a road model marks the drivable road on the
    # front and back cameras; only vehicles on it get boxes and warnings. When it is off or
    # has no fresh result, the default lane area above is used. Off by default since 2026-12-14 (the
    # team saw real objects hidden by it); the road model then only finds lane lines for the lane check.
    road_auto: bool = False
    # Off: every detected object gets a box and can warn, on the road or not (no road check at all).
    road_filter: bool = False
    road_fps: float = 4  # road model runs per second, per camera (the road changes slowly)
    road_max_age_s: float = 2.0  # an older road result is not used
    road_check_side: float = 0.03  # look this far left/right of a vehicle's bottom-centre
    road_check_below: float = 0.05  # and this far below it, for road
    people_road_side: float = 0.01  # people: smaller window, so the footpath next to the road does not count
    people_road_below: float = 0.02
    road_min_area: float = 0.01  # road pieces smaller than this share of the picture are ignored
    road_min_found: float = 0.04  # less road than this share of the picture: use Lane setup instead
    # Lane change check (app/core/lanes.py, 2026-12-10): the road model's lane lines in the front
    # picture say when the car moves into the left or right lane; that side's camera and the back
    # camera are then checked. Starting values from one dashcam video: check on real roads.
    lane_check: bool = True
    lane_say_clear: bool = True  # also say "Moving into left lane, left is clear" (blue), not only the danger
    lane_band_top: float = Field(0.72, ge=0.3, le=0.98)  # lane lines are looked for in these rows (0 = top)
    lane_band_bottom: float = Field(0.95, ge=0.35, le=1.0)
    lane_min_rows: int = Field(3, ge=1, le=16)  # a line must show in at least this many of the ~16 rows
    lane_min_width: float = Field(0.08, ge=0.01, le=0.9)  # lines closer than this share of the picture are not a lane
    lane_one_line: bool = False  # also use readings where only one line shows (more readings, more false alarms)
    lane_width_change: float = Field(0.25, gt=0, le=2)  # a lane this much wider/narrower than usual is ignored ...
    lane_width_reset: int = Field(8, ge=1, le=100)  # ... unless it stays so for this many readings (the road changed)
    lane_cross_edge: float = Field(0.15, ge=0, le=0.5)  # a crossing goes from at least this near one line to the other
    lane_width_alpha: float = Field(0.3, gt=0, le=1)  # how fast the remembered lane width follows
    lane_max_offset: float = Field(0.8, gt=0, le=2)  # a reading further from the lane middle is a mistake
    lane_drift: float = Field(0.25, gt=0, le=1)  # moving this share of the lane width from the usual place ...
    lane_drift_s: float = Field(0.6, ge=0, le=5)  # ... for this long = moving into the next lane
    lane_jump: float = Field(0.4, gt=0, le=2)  # the place jumps this much at once = a line passed under the car
    lane_after_cross_s: float = Field(2.0, ge=0, le=10)  # after a crossing, keep saying it this long
    lane_settle_s: float = Field(4.0, ge=0, le=20)  # after a crossing, the car settling in its new lane is not a change
    lane_baseline_s: float = Field(20.0, gt=0, le=300)  # the car's usual place in the lane is averaged over this
    lane_warmup: int = Field(8, ge=1, le=100)  # readings needed before the first warning
    lane_lost_s: float = Field(2.0, gt=0, le=30)  # no lines for this long: start again
    lane_side_m: float = Field(15.0, gt=0, le=60)  # a car or person this close in that side's camera = not clear
    lane_back_m: float = Field(20.0, gt=0, le=80)  # a car this close behind, in the next lane = not clear
    lane_side_max_age_s: float = Field(1.0, gt=0, le=10)  # only objects seen this recently count
    back_picture_mirrored: bool = False  # False: the car's left side is on the right of the back picture
    # Traffic lights and stop signs need a surer detection than cars before they are shown
    # or warn: other round signs (e.g. "P" parking) were taken for stop signs.
    road_info_min_conf: float = 0.6
    # Night vision for detection (app/core/night.py): dark pictures are brightened before YOLO.
    night_enhance: bool = True
    night_dark_level: float = 70  # average brightness 0..255 below which a picture counts as dark
    night_clahe_clip: float = 3.0
    night_gamma: float = 1.8
    # Sign boards, English and Urdu (app/core/ocr.py, EasyOCR in its own thread, front camera).
    ocr_fps: float = 1.0  # pictures read per second
    ocr_top: float = 0.9  # read only the top part of the picture (boards; number plates are below). 0.7 until 2026-12-13: cut off low boards
    ocr_min_conf: float = 0.4  # lines read less surely than this are ignored
    ocr_min_height: float = 0.03  # text smaller than this share of the picture height is ignored
    ocr_same_ratio: float = 0.7  # two readings this similar count as the same board (confirmed)
    board_show_s: float = 5.0  # a board stays on screen this long
    board_repeat_s: float = 25.0  # the same board (or the same spoken phrase) is not announced again within this time
    # OCR noise ("WDRK", "NO ENTR") may be corrected towards sign words by up to this many
    # look-alike letters (app/core/board_phrases.py). 0 = only exact matches.
    ocr_fuzzy_max: int = Field(2, ge=0, le=2)
    # Road signs from our model (app/core/road_objects.apply_board): next to a board OCR read in the
    # last board_sign_max_age_s, the board's phrase is used; otherwise the model's name only from
    # sign_model_min_conf (at 0.9, wrong names on 400 test pictures fell from 50 to 13).
    sign_model_min_conf: float = 0.9
    # Two boxes of the same class from the two models overlapping this much are one object.
    merge_iou: float = 0.5
    board_sign_max_age_s: float = 3.0
    # Our own model (server/weights/road_objects.pt): potholes, speed breakers, road signs.
    road_objects_fps: float = 6  # front pictures checked per second by it (results are reused in between)
    camera_height_m: float = 1.3  # phone height above the road, for the distance to flat things
    # Horizon height (0..1, from the top) of each camera's picture, for the distance to flat things.
    # It must be measured on the real mounted camera: the y where the road meets the sky far away.
    # (It used to be taken from the top of the Lane setup trapezoid, which is where the lane drawing
    # ends, not the horizon: 0.725 instead of about 0.45 made a pothole 5 m away read 46 m.)
    horizon_y: dict[Position, float] = Field(default_factory=lambda: {p: 0.45 for p in POSITIONS})
    # Incident recorder (slides 45-47): keep the last record_seconds of every camera.
    record_seconds: float = 90
    record_fps: float = 10
    incident_cooldown_s: float = 10  # a second save within this time is ignored
    # Sudden brake / hard jolt from the front video (app/core/incidents.py). Starting values from
    # vehicle telematics (harsh brake about 0.4 g); see server/tools/eval_incidents.py.
    incident_auto: bool = True  # save incidents by themselves (else only the driver saves)
    # Sudden brake from the video is off until phase B (phone accelerometer): the speed read from
    # the video gave ~22 false brakes an hour on normal dashcam videos (2026-12-09). Hard jolt stays on.
    brake_auto: bool = False
    # Phase B (phone sensors, 2026-12-09; not yet tried in a car): used only when the front
    # phone sends `motion` messages (camera page over HTTPS).
    sensor_brake: bool = True  # sudden brake from the phone's GPS speed / accelerometer (not the video)
    jolt_g: float = Field(1.0, gt=0, le=10)  # hard jolt: up/down jerk of the phone, in g
    crash_g: float = Field(2.5, gt=0, le=20)  # any jerk this big is a hard jolt (crash), even on a pothole
    sensor_axis_sign: int = Field(1, ge=-1, le=1)  # +1 or -1: flips "along the car" if a phone reports it the other way
    # Video and sensors agree (2026-12-18): while the front phone sends its sensors, a hard jolt is
    # saved only when the picture AND the phone both jolted within incident_agree_s (a knock on the
    # phone holder, or a shaky picture alone, is not an accident). A crash (crash_g, jolt_crash_shift)
    # is saved at once. Without sensors the video alone decides, as before.
    incident_need_both: bool = True
    incident_agree_s: float = Field(1.0, gt=0, le=5)
    incident_agree_g: float = Field(0.5, gt=0, le=10)  # the phone's up/down jerk that confirms a video jolt
    incident_agree_shift: float = Field(0.02, gt=0, le=1)  # the picture jump that confirms a sensor jolt
    gps_brake_window_s: float = Field(3.0, gt=0, le=10)  # GPS speed comes ~1 per second: measure the fall over this
    sensors_max_age_s: float = Field(2.0, gt=0, le=30)  # status shows "sensors" while a motion message came within this
    incident_after_s: float = 5.0  # wait this long after the event, so the video shows what followed
    incident_cause_cooldown_s: float = 30.0  # the same cause is not reported again within this time
    motion_every_n: int = Field(2, ge=1, le=5)  # the speed (optical flow, ~2 ms) only on every n-th front picture
    motion_cut_response: float = 0.3  # picture match below this = a different scene (video cut); next pictures measured >= 0.51, other scenes mostly < 0.45
    brake_decel_mps2: float = 4.0
    brake_window_s: float = 0.8  # the slowing down is measured over this time
    brake_min_s: float = 0.4  # ... and must last this long
    brake_max_decel_mps2: float = 12.0  # faster "slowing" is a measuring error (no car brakes that hard)
    brake_confirm_s: float = 1.0  # the speed must stay down this long (a misreading jumps back)
    motion_min_points: int = 25  # speed readings from fewer road points are ignored
    # Crash as a sudden brake (2026-12-14): moving at brake_min_speed_kmh or more, the whole picture
    # suddenly changes (a "cut": the camera is thrown about) and right after it the speed is near 0.
    cut_brake: bool = True
    cut_brake_min_points: int = 12  # road points a speed reading needs for this rule (it is less strict)
    cut_brake_min_speed_kmh: float = 1.0  # moving at least this fast before the cut (the video speed can read low)
    cut_brake_window_s: float = 3.0  # the speed before the cut is the median of this many seconds
    cut_brake_stop_ratio: float = 0.3  # after the cut the speed must fall below this share of the speed before
    cut_brake_wait_s: float = 3.0  # give up if no clear speed is read within this time after the cut
    brake_min_speed_kmh: float = 15.0
    brake_drop_ratio: float = 0.25  # the speed must fall by this share
    jolt_shift: float = 0.04  # the picture jumps by this share of its height in one step
    jolt_factor: float = 3.0  # ... and by this many times the usual shaking of the last 2 s
    jolt_crash_shift: float = 0.15  # a jump this big is an incident even right after a pothole
    jolt_pothole_window_s: float = 1.5  # a jolt this soon after a pothole / speed breaker is that pothole
    jolt_flat_near_m: float = 8.0  # a pothole / speed breaker this close counts as "about to go under the car"
    # Vision type "peripheral vision": side cameras warn this many times earlier (slide 36).
    peripheral_side_factor: float = 1.5
    approach_max_m: float = 20.0  # time-to-collision rule only closer than this (farther, oncoming cars near the horizon looked "in our path")
    approach_window_s: float = 1.0  # longer window = steadier approach speed (distance estimates are noisy)
    smoother_alpha: float = 0.5
    smoother_max_predict_s: float = 0.3
    smoother_drop_s: float = 0.7
    zones: dict[str, Zone] = Field(default_factory=_default_zones)
    # Per camera, a part of the picture to ignore (our own dashboard or bonnet): detections whose
    # box centre is inside are dropped before tracking. None = ignore nothing (the default, so
    # every camera works as before until a region is set for it).
    @model_validator(mode="after")
    def _check_axis_sign(self):
        """sensor_axis_sign must be 1 or -1."""
        if self.sensor_axis_sign not in (-1, 1):
            raise ValueError("sensor_axis_sign must be 1 or -1")
        return self

    @model_validator(mode="after")
    def _check_horizons(self):
        """Every camera's horizon must be between 0.05 and 0.95."""
        for cam, y in self.horizon_y.items():
            if not 0.05 <= y <= 0.95:
                raise ValueError(f"horizon_y.{cam} must be between 0.05 and 0.95")
        return self

    ignore_regions: dict[Position, Region | None] = Field(default_factory=lambda: {p: None for p in POSITIONS})
    # Our own car's body in the side cameras (item 4, 2026-12-09). These are guesses until the
    # phones are mounted: measure them on the real cameras. "rear" = the side phones look back
    # like mirrors (default), "forward" = they look ahead. With "rear" the body is at the left
    # edge of the left camera and the right edge of the right camera; "forward" is the other way.
    # A left/right camera with its own ignore_regions entry uses that instead.
    side_camera_facing: Literal["rear", "forward"] = "rear"
    side_own_car_width: float = Field(0.35, ge=0, le=0.6)  # share of the picture width; 0 = off
    side_own_car_top: float = Field(0.1, ge=0, le=0.9)  # the body starts this far down the picture
    ignore_min_inside: float = Field(0.8, gt=0, le=1)  # a box is dropped when this share of it is inside
    real_heights_m: dict[str, float] = Field(
        default_factory=lambda: {
            "person": 1.7,
            "car": 1.5,
            "bus": 3.0,
            "truck": 3.0,
            "motorcycle": 1.4,
            "bicycle": 1.4,
            "traffic light": 0.9,  # the lamp housing, not the pole
            "stop sign": 0.75,
            "road sign": 0.6,  # the sign plate
            "rickshaw": 1.8,  # auto rickshaw / qingqi (our own model, 2026-12-09)
        }
    )
    alerts: dict[str, ObjectAlert] = Field(default_factory=_default_alerts)
    vision: VisionType = Field(default_factory=VisionType)
    voice: bool = True  # "Voice assistance" (slide 34)
    beep: bool = True  # "Beep" (slide 34)
    volume: float = Field(0.85, ge=0, le=1)  # "Voice volume" 85% (slide 34)
    speech_speed: float = Field(1.0, ge=0.5, le=2.0)  # "Speech speed" 1.0x (slide 34)
    ar_mirror: bool = False
    jpeg_quality: float = 0.7
    # Old single values (kept for older apps); camera_stream below wins for every camera.
    stream_fps: int = 30
    stream_width: int = 640
    stream_height: int = 360
    camera_stream: dict[Position, CameraStream] = Field(default_factory=_default_camera_stream)
    # Phones lower their frame rate and JPEG quality by themselves when the Wi-Fi cannot keep up
    # (frames waiting to be sent, or a slow round trip), and go back up when it is fine again.
    adaptive_stream: bool = True
    adaptive_rtt_ms: float = Field(400, ge=50, le=5000)  # a round trip slower than this counts as "Wi-Fi too slow"
    # Boxes (2026-12-13): only things within the alert distance set in Detection and alerts get a
    # box (red in the apps); farther ones are not sent at all. show_far = True shows them again.
    show_far: bool = False
    # Backup mode: when the server starts, videos/backup/<camera>.mp4 play as the cameras, frame by
    # frame through the live path (a phone that connects on a position replaces its video).
    backup_on_start: bool = True
    # Every camera's picture always shows (2026-12-13, asked by the team). False: side and back
    # slots stay black unless their camera warns (the slides).
    show_all_cameras: bool = True


IncidentCause = Literal["sudden_brake", "hard_jolt", "saved_by_driver"]  # slide 46


class IncidentWarning(BaseModel):
    """One line of "Warnings before it" (slide 47)."""

    camera: Position
    time_in_video_s: int
    message: str
    distance_m: int | None = None
    colour: Literal["orange", "yellow"]
    was_spoken: bool = False


class Incident(BaseModel):
    """A saved incident as the API sends it."""
    id: int
    cause: IncidentCause
    happened_at: datetime
    length_s: int = 90
    front_picture: str | None = None
    videos: dict[Position, str] = Field(default_factory=dict)
    warnings: list[IncidentWarning] = Field(default_factory=list)
