"""Runtime: every long-lived object of the server (one per app).

Threads:
- asyncio event loop: WebSockets, REST, forwarding frames to viewers (display path).
- inference thread (scheduler.py): decode + YOLO + tracking + warnings (detection path).
Shared per-camera pipeline state is guarded by one lock per camera.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from app.core import protocol
from app.core.broadcaster import Broadcaster
from app.core.frame_store import FrameStore, StoredFrame
from app.core.protocol import POSITIONS
from app.core.stats import CameraStats
from app.core.tracker import CameraTracker
from app.core.lanes import LaneWatcher, lane_edges
from app.core.warnings import (
    LANE_CODES,
    ROAD_INFO_GROUPS,
    ROAD_MODEL_GROUPS,
    CameraWarning,
    WarningEngine,
    near_flag,
    _lane_at,
    auto_road,
    in_zone,
    lane_position,
    on_road,
)
from app.models.schemas import Settings

log = logging.getLogger("da.runtime")

STATS_EVERY_S = 1.0


def power_state() -> dict:
    """Is the laptop on battery? On battery the GPU is held to its power limit and detection is
    3-5x slower (measured 2026-12-10: 2-4 checks/s per camera instead of 8-15). Unknown -> None."""
    try:
        import psutil

        b = psutil.sensors_battery()
    except Exception:
        b = None
    if b is None:  # a desktop, or no battery information
        return {"on_battery": None, "battery_percent": None}
    return {"on_battery": not b.power_plugged, "battery_percent": round(b.percent)}


def default_detector_factory(settings: Settings):
    """The real detector (tests give a fake one instead)."""
    from app.core.detector import Detector

    return Detector(settings)


@dataclass
class CameraConn:
    """One connected camera: a phone, or a video file played by the server."""
    session_id: str
    source: str  # "phone" | "file"
    client: str = ""
    video_name: str = ""
    close: Callable[[dict], Any] | None = None  # async callable(msg) that tells the old node and closes it
    send: Callable[[dict], Any] | None = None  # async callable(msg): a message to this phone (new config)
    motion_ts: float = 0.0  # when the last usable `motion` (phone sensors) message came


class CameraPipeline:
    """Per camera: its tracker, warning rules and road result."""
    def __init__(self, position: str, settings: Settings) -> None:
        """A new tracker and warning engine for this camera."""
        self.lock = threading.Lock()
        self.tracker = CameraTracker(settings)
        self.engine = WarningEngine(position, settings)
        self.levels: dict[int, str] = {}
        self.det_seq: int | None = None
        self.road = None  # latest RoadMask from the road model (front/back only)
        self.lanes = LaneWatcher()  # lane change check (front only)
        self.frame_size: tuple[int, int] | None = None  # (width, height) of the last checked picture

    def set_road(self, mask) -> None:
        """Use a new road model result for this camera's on-road checks."""
        with self.lock:
            self.road = mask
            self.engine.road = mask

    def reset(self) -> bool:
        """Forget tracks and warnings (camera went away or was replaced). Returns True if a
        warning was showing, so viewers must be told."""
        with self.lock:
            self.tracker.reset()
            self.levels.clear()
            self.det_seq = None
            self.road = None
            self.lanes = LaneWatcher()
            was_warning = self.engine.state.level != "none"
            self.engine = WarningEngine(self.engine.camera, self.engine.settings)
            return was_warning


def zone_name(box) -> str:
    """Left, centre or right third of the picture (for the apps)."""
    x = (box[0] + box[2]) / 2
    return "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"


class Runtime:
    """Everything the server shares: cameras, pictures, models, warnings, database, recorder and video jobs."""
    def __init__(
        self,
        settings: Settings,
        enable_detector: bool = True,
        detector_factory: Callable[[Settings], Any] | None = None,
        db=None,
    ) -> None:
        """Create the shared parts; nothing runs until start()."""
        self.settings = settings
        self.db = db  # app.storage.db.Database
        self.enable_detector = enable_detector
        self.detector_factory = detector_factory or default_detector_factory
        self.detector = None
        self.detector_error = False
        self.road_segmenter = None  # app.core.road.RoadSegmenter, loaded by the inference thread
        self.road_factory: Callable[[str], Any] | None = None  # tests can replace the road model
        self.board_reader = None  # app.core.ocr.BoardReader (own thread), started by the inference thread
        self.ocr_factory: Callable[[], Any] | None = None  # tests can replace EasyOCR
        self.board = None  # latest confirmed sign board (front camera)
        self._announced_board = None  # (text, time, spoken phrase) last sent to the apps
        self.infer_heartbeat = 0.0  # time.monotonic() of the inference loop's last round
        self.infer_errors = 0
        self._power_cache: tuple[float, dict] | None = None  # (time, power_state())
        self.frame_store = FrameStore()
        self.cameras: dict[str, CameraConn | None] = {p: None for p in POSITIONS}
        self.stats = {p: CameraStats() for p in POSITIONS}
        self.pipelines = {p: CameraPipeline(p, settings) for p in POSITIONS}
        self.broadcaster = Broadcaster(self.camera_active)
        self.loop: asyncio.AbstractEventLoop | None = None
        self._infer = None
        self._stats_task: asyncio.Task | None = None
        self.file_sources = None  # set in start()
        from app.config import INCIDENTS_DIR
        from app.core.recorder import IncidentRecorder

        self.recorder = IncidentRecorder(self, INCIDENTS_DIR)

    # ---------------- lifecycle ----------------
    async def start(self) -> None:
        """Start the inference thread, the stats loop and (setting backup_on_start) the backup videos."""
        self.loop = asyncio.get_running_loop()
        from app.sources.file_source import FileSourceManager

        self.file_sources = FileSourceManager(self)
        if self.enable_detector:
            from app.core.scheduler import InferenceThread

            self._infer = InferenceThread(self)
            self._infer.start()
        self._stats_task = asyncio.create_task(self._stats_loop())
        log.info("runtime started (detector=%s)", self.enable_detector)
        # Only with the real models: tests (fake detector or none) never play the backup videos.
        if self.enable_detector and self.detector_factory is default_detector_factory and self.settings.backup_on_start:
            await self.start_backup()

    async def stop(self) -> None:
        """Stop videos and threads when the server stops."""
        if self.file_sources:
            self.file_sources.stop_all()
        if self._infer:
            self._infer.stop()
            self._infer.join(timeout=3)
        if self.board_reader:
            self.board_reader.stop()
        if self._stats_task:
            self._stats_task.cancel()
        log.info("runtime stopped")

    # ---------------- info ----------------
    def device_name(self) -> str:
        """Where detection runs, e.g. cuda:0 or cpu."""
        if self.detector is not None:
            return self.detector.device
        return self.settings.device

    def detector_state(self) -> str:
        """ready, loading, disabled, error or stalled."""
        if not self.enable_detector:
            return "disabled"
        if self.detector_error:
            return "error"
        if self.detector is None:
            return "loading"
        if time.monotonic() - self.infer_heartbeat > 5:
            return "stalled"  # the inference loop stopped running
        return "ready"

    def camera_status(self, position: str) -> str:
        """online: a phone or a backup video sends pictures; else offline."""
        return "online" if self.cameras[position] is not None else "offline"

    def camera_active(self, position: str) -> bool:
        """Does a viewer in "auto" mode get this camera's video? With show_all_cameras (default
        since 2026-12-13) every camera always plays; otherwise only while it warns (slides)."""
        return self.settings.show_all_cameras or self.pipelines[position].engine.state.level in ("caution", "danger")

    def status_json(self) -> dict:
        """The stats message: every camera's status and speeds, the GPU and the battery."""
        cams = {}
        for p in POSITIONS:
            c = self.cameras[p]
            d = {"status": self.camera_status(p), **self.stats[p].to_json()}
            d["source"] = c.source if c else None
            d["video_name"] = c.video_name if c else None
            d["sensors"] = bool(c and time.time() - c.motion_ts <= self.settings.sensors_max_age_s)  # phase B
            cams[p] = d
        return {
            "type": "stats",
            "cameras": cams,
            "gpu": self.device_name(),
            "detector": self.detector_state(),
            "errors": self.infer_errors,
            "power": self._power(),  # added 2026-12-10, optional: {"on_battery", "battery_percent"}
        }

    def _power(self) -> dict:
        """power_state(), read at most every 5 s; logs a warning when the charger is pulled."""
        now = time.monotonic()
        if self._power_cache is None or now - self._power_cache[0] >= 5.0:
            p = power_state()
            was = self._power_cache[1]["on_battery"] if self._power_cache else None
            if p["on_battery"] and not was:
                log.warning("the laptop is on battery (%s%%): detection will be 3-5x slower, plug in the charger",
                            p["battery_percent"])
            self._power_cache = (now, p)
        return self._power_cache[1]

    def warning_state_json(self) -> dict:
        """The warning_state message: every camera's warning now."""
        return {
            "type": "warning_state",
            "ts": int(time.time() * 1000),
            "cameras": {p: self.pipelines[p].engine.state.to_json() for p in POSITIONS},
        }

    def welcome_json(self) -> dict:
        """The first message an app gets: cameras and settings."""
        return {
            "type": "welcome",
            "protocol": protocol.PROTOCOL_VERSION,
            "server_version": protocol.SERVER_VERSION,
            "cameras": [{"position": p, "status": self.camera_status(p)} for p in POSITIONS],
            "settings": self.settings.model_dump(),
        }

    # ---------------- settings (event loop) ----------------
    def apply_settings(self, new: Settings) -> None:
        """Copy new values into the shared Settings object, so every part of the server
        (tracker, warnings, detector) sees them at once, then tell all viewers."""
        smoother_changed = any(
            getattr(new, f) != getattr(self.settings, f) for f in ("smoother_alpha", "smoother_max_predict_s", "smoother_drop_s")
        )
        stream_changed = any(getattr(new, f) != getattr(self.settings, f)
                             for f in ("camera_stream", "jpeg_quality", "adaptive_stream", "adaptive_rtt_ms"))
        for name in Settings.model_fields:
            setattr(self.settings, name, getattr(new, name))
        if stream_changed:
            self.send_configs()
        if smoother_changed:
            for pl in self.pipelines.values():
                pl.reset()
        self.broadcaster.publish_json({"type": "settings", "settings": self.settings.model_dump()})

    def config_msg(self, position: str) -> dict:
        """The config message for one camera: its frame rate, size, JPEG quality and adaptive rule."""
        from app.models.schemas import stream_for

        st, s = stream_for(self.settings, position), self.settings
        msg = protocol.msg_config(st.fps, s.jpeg_quality, st.width, st.height)
        msg["adaptive"] = {"on": s.adaptive_stream, "rtt_ms": s.adaptive_rtt_ms}
        return msg

    def send_configs(self) -> None:
        """Tell every connected phone its (new) frame rate and size. Any thread (PATCH /api/settings
        runs in a worker thread): the sending is handed to the event loop."""
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._send_configs_now)

    def _send_configs_now(self) -> None:
        """send_configs() on the event loop."""
        for pos, conn in self.cameras.items():
            if conn is not None and conn.send is not None:
                asyncio.ensure_future(self._send_safe(conn, self.config_msg(pos)))

    @staticmethod
    async def _send_safe(conn: "CameraConn", msg: dict) -> None:
        """Send to a phone; a closed socket is ignored (its own loop cleans up)."""
        try:
            await conn.send(msg)
        except Exception:
            pass

    def calibrate_distance(self, position: str, real_distance_m: float, track_id: int | None = None) -> dict:
        """Distance calibration: an object stands at a measured distance in this camera's view (a car
        5, 10 or 20 m ahead). Its box gives the view angle (hfov_deg) that makes it read exactly that
        distance. Uses the given track, else the biggest vehicle or person seen in the last second.
        Returns what was measured; nothing is changed here (the REST route applies it)."""
        from app.core.distance import hfov_from_known_distance

        pl = self.pipelines[position]
        s = self.settings
        now_t = None
        with pl.lock:
            if pl.frame_size is None:
                raise ValueError(f"the {position} camera has not been checked yet")
            w, h = pl.frame_size
            tracks = list(pl.tracker.tracks.values())
            if tracks:
                now_t = max(tr.last_det_t for tr in tracks)
            if track_id is not None:
                cand = [tr for tr in tracks if tr.track_id == track_id]
            else:
                cand = [tr for tr in tracks if tr.group in ("vehicles", "people") and now_t - tr.last_det_t <= 1.0]
            cand = [tr for tr in cand if tr.cls in s.real_heights_m]
            if not cand:
                raise ValueError("no car, motorcycle or person is seen on this camera now" if track_id is None
                                 else f"track {track_id} is not seen on this camera")
            tr = max(cand, key=lambda x: x.box[3] - x.box[1])
            box_px = (tr.box[3] - tr.box[1]) * h
            before = tr.distance_m
        hfov = hfov_from_known_distance(box_px, s.real_heights_m[tr.cls], real_distance_m, w, h)
        return {"camera": position, "track_id": tr.track_id, "cls": tr.cls, "box_height_px": round(box_px, 1),
                "frame": [w, h], "distance_before_m": None if before is None else round(before, 2),
                "real_distance_m": real_distance_m, "hfov_before_deg": s.hfov_deg, "hfov_deg": round(hfov, 2)}

    # ---------------- camera registry (event loop) ----------------
    async def register_camera(self, position: str, conn: CameraConn) -> None:
        """A camera came online (it replaces any older one on that position)."""
        old = self.cameras[position]
        self.cameras[position] = conn
        if old is not None and old.close is not None:
            try:
                await old.close(protocol.msg_replaced())
            except Exception:
                pass
        if old is not None and old.source == "file" and self.file_sources:
            self.file_sources.stop(position, notify=False)
        if self.pipelines[position].reset():
            self.broadcaster.publish_json(self.warning_state_json())
        self.broadcaster.publish_json(protocol.msg_camera_status(position, "online"))
        log.info("camera %s online (%s, %s)", position, conn.source, conn.video_name)

    def unregister_camera(self, position: str, session_id: str) -> None:
        """A camera went away: clear its picture and warning."""
        cur = self.cameras[position]
        if cur is None or cur.session_id != session_id:
            return  # already replaced
        self.cameras[position] = None
        self.frame_store.clear(position)
        had_warning = self.pipelines[position].reset()
        self.broadcaster.publish_json(protocol.msg_camera_status(position, self.camera_status(position)))
        if had_warning:
            self.broadcaster.publish_json(self.warning_state_json())
        log.info("camera %s offline", position)

    @staticmethod
    def new_session_id() -> str:
        """A short random id for a camera connection."""
        return uuid.uuid4().hex[:8]

    # ---------------- backup videos as live cameras (app/sources/file_source.py) ----------------
    async def start_backup(self) -> list[str]:
        """Play videos/backup/<camera>.mp4 as the cameras that have no phone: frame by frame, in
        real time, through the same live path as a phone (event loop)."""
        from app.sources.file_source import backup_videos

        free = {cam: path for cam, path in backup_videos().items() if self.cameras[cam] is None}
        if not free or self.file_sources is None:
            return []
        started = await self.file_sources.start(free)
        log.info("backup videos playing as live cameras: %s", ", ".join(started))
        return started

    # ---------------- display path (event loop) ----------------
    def ingest(self, position: str, seq: int, capture_ts_ms: float, jpeg: bytes) -> None:
        """A new camera picture: keep it for detection and the recorder, and send it with its boxes to the apps."""
        server_ts_ms = time.time() * 1000
        self.frame_store.put(position, StoredFrame(seq, capture_ts_ms, server_ts_ms, jpeg))
        self.stats[position].in_fps.tick()
        self.recorder.add(position, jpeg, server_ts_ms / 1000)  # last 90 s for incidents
        if self.broadcaster.viewers:
            frame = protocol.pack_viewer_frame(position, seq, capture_ts_ms, server_ts_ms, jpeg)
            try:
                overlay = self.overlay(position, seq, server_ts_ms / 1000)
            except Exception:
                # Never drop the camera because of a bad track: send the picture without boxes.
                log.exception("overlay for %s failed; sending the frame without boxes", position)
                overlay = {"type": "overlay", "camera": position, "seq": seq, "det_seq": None, "objects": [],
                           "warning": {"level": "none", "codes": [], "text": ""}}
            self.broadcaster.publish_frame(position, frame, overlay)

    def overlay(self, position: str, seq: int, T: float) -> dict:
        """The boxes and warning to draw on a camera's newest picture."""
        pl = self.pipelines[position]
        objects = []
        now = time.time()
        with pl.lock:
            tr = pl.tracker
            s = self.settings
            road = auto_road(s, position, pl.road, now)
            for t in tr.tracks.values():
                box = tr.smoother.predict(t.track_id, T) or t.box
                # Show only confident objects on the road: no boxes on buildings, fences or
                # things far off to the side (they never warn anyway). Vehicles on the front
                # and back cameras use the road model's area when it has a fresh result.
                vehicle_road = road if t.group in ROAD_MODEL_GROUPS else None
                if t.conf < s.conf or (t.group in ROAD_INFO_GROUPS and t.conf < s.road_info_min_conf):
                    continue
                # Traffic lights and signs stand above or beside the road: no road check.
                if t.group not in ROAD_INFO_GROUPS and not on_road(s, position, box, vehicle_road, now, t.group):
                    continue
                near = near_flag(s, t.cls, t.group, t.distance_m)
                if near is False and not s.show_far:
                    continue  # far away: no box at all
                objects.append(
                    {
                        "track_id": t.track_id,
                        "cls": t.cls,
                        "conf": round(t.conf, 2),
                        "box": [round(v, 4) for v in box],
                        "predicted": not (seq == pl.det_seq and tr.detected_now(t)),
                        "zone": zone_name(box),
                        "distance_m": round(t.distance_m, 1) if t.distance_m is not None else None,
                        "level": pl.levels.get(t.track_id, "none"),
                        "state": t.state,  # traffic lights: red / yellow / green, else null
                        "label": t.label,  # road signs: what the sign says, else null
                        "near": near,  # closer than its show distance: apps draw it red
                    }
                )
            st = pl.engine.state
            warning = {"level": st.level, "codes": list(st.codes), "text": st.text}
            det_seq = pl.det_seq
        b = self.board
        if position == "front" and b is not None and now - b.t <= s.board_show_s:
            objects.append({"track_id": -1, "cls": "sign board", "conf": b.conf, "box": list(b.box),
                            "predicted": False, "zone": zone_name(b.box), "distance_m": None, "level": "info",
                            "state": None, "text": b.text})
        return {"type": "overlay", "camera": position, "seq": seq, "det_seq": det_seq, "objects": objects,
                "warning": warning}

    # ---------------- detection path (inference thread) ----------------
    def process_detections(self, position: str, frame: StoredFrame, dets, w: int, h: int, infer_ms: float) -> None:
        """Turn one detection round into tracks and warnings (inference thread)."""
        t = frame.server_ts_ms / 1000
        pl = self.pipelines[position]
        with pl.lock:
            pl.frame_size = (w, h)
            tracks = pl.tracker.update(dets, t, w, h)
            levels, changed = pl.engine.update(tracks, time.time())
            pl.levels = levels
            pl.det_seq = frame.seq
        st = self.stats[position]
        st.det_fps.tick()
        st.latency_ms.add(time.time() * 1000 - frame.server_ts_ms)
        st.infer_ms.add(infer_ms)
        if changed:
            self._notify_warning_change()

    def update_lane(self, mask) -> str | None:
        """Lane change check, called from the inference thread with each front road model result.
        When the car moves into the left or right lane, that side's camera and the back camera are
        checked: orange "Car on left, stay in lane" if something is there, else (lane_say_clear)
        blue "Moving into left lane, left is clear". Returns the side, or None."""
        s = self.settings
        if not s.lane_check or mask is None or mask.lanes is None:
            return None
        mid = (s.lane_band_top + s.lane_band_bottom) / 2
        lane = _lane_at(s, "front", mid)
        ref = lane[0] if lane is not None else 0.5  # our car's middle in the front picture (Lane setup)
        pl = self.pipelines["front"]
        with pl.lock:
            side = pl.lanes.update(mask.t, *lane_edges(mask.lanes, ref, s), ref, s)
        if side is None:
            return None
        now = time.time()
        busy = self.lane_side_busy(side, now)
        if busy is not None:
            level, text = "danger", f"{busy} on {side}, stay in lane"
        elif s.lane_say_clear:
            level, text = "info", f"Moving into {side} lane, {side} is clear"
        else:
            return side
        with pl.lock:
            changed = pl.engine.add_warning(LANE_CODES[side], level, text, now)
        if changed:
            self._notify_warning_change()
        return side

    def lane_side_busy(self, side: str, now: float) -> str | None:
        """Is something in the lane we move into? A car or person within lane_side_m in that side's
        camera, or a car within lane_back_m behind us in that lane (back camera). Returns what it
        is ("Car", "Person", "Car behind"), or None when the side looks clear."""
        s = self.settings
        pl = self.pipelines[side]
        with pl.lock:
            tracks = list(pl.tracker.tracks.values())
        best = None
        for tr in tracks:
            if tr.group not in ("vehicles", "people") or tr.hits < s.confirm_detections:
                continue
            if now - tr.last_det_t > s.lane_side_max_age_s or tr.distance_m is None or tr.distance_m > s.lane_side_m:
                continue
            if not in_zone(s, side, tr.group, tr.box):
                continue
            if best is None or tr.distance_m < best.distance_m:
                best = tr
        if best is not None:
            return "Person" if best.group == "people" else "Car"
        back = self.pipelines["back"]
        with back.lock:
            tracks = list(back.tracker.tracks.values())
        for tr in tracks:
            if tr.group != "vehicles" or tr.hits < s.confirm_detections or tr.distance_m is None:
                continue
            if now - tr.last_det_t > s.lane_side_max_age_s or tr.distance_m > s.lane_back_m:
                continue
            pos = lane_position(s, "back", tr.box)  # -1 / +1 = edges of our lane in the back picture
            if pos is None:
                continue
            # The back camera looks backwards: the car's left side is on the right of its picture
            # (unless the picture is mirrored).
            picture_side = "right" if (side == "left") != s.back_picture_mirrored else "left"
            if (picture_side == "right" and pos > 1) or (picture_side == "left" and pos < -1):
                return "Car behind"
        return None

    def report_incident(self, cause: str, detail: dict | None = None) -> None:
        """Called from the inference thread on a sudden brake or hard jolt. The incident is saved
        incident_after_s later (so the videos show what followed), on the event loop."""
        log.info("%s detected (%s); saving in %.0f s", cause, detail, self.settings.incident_after_s)
        if self.loop is None:
            return
        self.loop.call_soon_threadsafe(
            lambda: self.loop.call_later(self.settings.incident_after_s, self._save_incident, cause, detail)
        )

    def on_motion(self, position: str, conn: "CameraConn", m: dict) -> bool:
        """A camera's `motion` message (phase B: phone sensors), on the event loop. Only the front
        phone's sensors are used. Broken messages are dropped quietly. True if it was used."""
        from app.core.incidents import parse_motion

        batch = parse_motion(m)
        if batch is None:
            return False
        conn.motion_ts = time.time()
        infer = getattr(self, "_infer", None)
        if position != "front" or infer is None or not self.settings.incident_auto:
            return False
        infer.motion.offer_sensors(batch)
        return True

    def _save_incident(self, cause: str, detail: dict | None) -> None:
        """Save an incident now (log why if it cannot be saved)."""
        if not self.recorder.save(cause, detail=detail):
            log.info("%s not saved: nothing recorded, saved a moment ago, or dropped (save in progress)", cause)

    def set_board(self, board) -> None:
        """Called from the OCR thread with a confirmed reading. New boards are announced."""
        from app.core.board_phrases import spoken_phrase
        from app.core.ocr import same_text

        self.board = board
        last = self._announced_board
        s = self.settings
        say = spoken_phrase(board.text, board.lang, s.ocr_fuzzy_max)
        # The same board (same words, or the same phrase from a slightly different reading) is not
        # announced again within board_repeat_s.
        if last is not None and board.t - last[1] < s.board_repeat_s and (
            same_text(board.text, last[0], s.ocr_same_ratio) or say == last[2]
        ):
            return
        self._announced_board = (board.text, board.t, say)
        msg = {"type": "board", "camera": "front", "text": board.text, "lang": board.lang, "say": say,
               "box": list(board.box), "conf": board.conf, "ts": int(board.t * 1000)}
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.broadcaster.publish_json, msg)

    def tick_warnings(self) -> None:
        """Let warnings end when their hold time is over, even without new pictures."""
        now = time.time()
        changed = False
        for pos, pl in self.pipelines.items():
            with pl.lock:
                changed |= pl.engine.tick(now)
        if changed:
            self._notify_warning_change()

    def _notify_warning_change(self) -> None:
        """Ask the event loop to send the new warnings (from another thread)."""
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._publish_warning_state)

    def _publish_warning_state(self) -> None:
        """Send the warnings to the apps and note them for incidents."""
        msg = self.warning_state_json()
        self.recorder.note_warnings(msg["cameras"])  # for "Warnings before it" (slide 47)
        self.broadcaster.publish_json(msg)

    # ---------------- periodic ----------------
    async def _stats_loop(self) -> None:
        """Send the stats message once a second."""
        while True:
            await asyncio.sleep(STATS_EVERY_S)
            self.broadcaster.publish_json(self.status_json())
