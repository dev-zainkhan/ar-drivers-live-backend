"""Sudden brake and hard jolt from the front camera's video (phase A, 2026-12-09).

The phones only send video (no accelerometer, no GPS), so the car's own movement is measured
from the front picture. The inference thread only makes a small grey copy of the picture it has
already decoded (about 0.15 ms) and hands it to MotionWorker, a thread of its own (newest
picture wins, like the sign board reader), which does the rest (about 0.6 ms per picture, 3 ms
when the optical flow runs), so the detection rounds are not slowed down:

- Jolt: how far the whole picture jumped up or down since the last picture
  (cv2.phaseCorrelate on a small grey copy, 160 x 90). A pothole or a crash shakes the camera.
- Speed: points on the road in the lower part of the picture move down as we drive over them
  (Lucas-Kanade optical flow on a 320 x 180 grey copy). On flat ground a point at picture row y
  is d = camera_height x focal / (y - horizon) away, so its downward speed is
  dy/dt = v x (y - horizon)^2 / (camera_height x focal). Fitting dy = a x (y - horizon)^2 + b over
  all points gives the speed v from a (b is the whole picture tilting, e.g. the nose dipping
  while braking). This uses horizon_y and camera_height_m (Settings); on a video whose camera
  is not measured the speed is only roughly right, so a brake also needs a relative drop.

IncidentDetector turns those numbers into incidents with the rules in its docstring. While the front
phone also sends its sensors (2026-12-18, incident_need_both), a hard jolt is saved only when the
picture and the phone both jolted within incident_agree_s; a crash-sized jolt is saved at once. Every
threshold is a setting. Nothing here touches the event loop.

Phase B (2026-12-09, code and tests only, not yet tried on a phone in a car): the front phone's
camera page may also send its motion sensors (`motion` message: devicemotion samples and GPS
speed; browsers give them only over HTTPS). parse_motion() checks them (bad values are dropped
quietly), MotionWorker hands them to IncidentDetector.update_sensors() in its own thread:
- hard jolt: the jerk along gravity (up/down) reaches jolt_g, or any jerk reaches crash_g;
- sudden brake: the GPS speed falls fast enough (like the video rule), or the acceleration
  along the car's length (the phone's screen axis, the front phone looks ahead) stays at
  brake_decel_mps2 for brake_min_s. This works without brake_auto (sensor_brake).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from app.core.distance import focal_px

SMALL = (160, 90)  # picture size for the jolt (phaseCorrelate)
FLOW = (320, 180)  # picture size for the optical flow
MIN_POINTS = 8  # fewer road points than this: no speed this time
MAX_GAP_S = 0.3  # a longer gap between pictures (camera stalled, reconnected): start again

log = logging.getLogger("da.incidents")
G = 9.81
MAX_SAMPLES = 200  # per motion message
MAX_ACC = 200.0  # m/s2 (about 20 g): anything larger is a broken reading


@dataclass(slots=True)
class SensorSample:
    """One reading of the phone's motion sensors."""
    t: float  # s, the phone's clock (same as the frames' capture_ts)
    acc: tuple[float, float, float]  # m/s2 without gravity, the phone's own axes (devicemotion.acceleration)
    grav: tuple[float, float, float] | None  # gravity in the phone's axes (accelerationIncludingGravity - acc)


@dataclass(slots=True)
class SensorBatch:
    """The sensor readings and GPS speed of one `motion` message."""
    samples: list[SensorSample]
    speed: float | None = None  # GPS speed m/s
    speed_t: float | None = None  # s, when the GPS speed was measured


def _num(v, lo: float, hi: float) -> float | None:
    """A finite number inside lo..hi, or None (bad sensor values are dropped)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        return None
    return float(v)


def parse_motion(m: dict) -> SensorBatch | None:
    """A camera's `motion` message -> SensorBatch, or None when nothing in it is usable.

    {"type": "motion", "samples": [[t_ms, ax, ay, az, gx, gy, gz], ...], "speed_mps": 12.3, "speed_t": t_ms}
    g* (acceleration including gravity) may be left out ([t_ms, ax, ay, az]). Broken samples are
    dropped quietly; the rest is used."""
    samples = []
    raw = m.get("samples")
    for row in (raw if isinstance(raw, list) else [])[:MAX_SAMPLES]:
        if not isinstance(row, list) or len(row) not in (4, 7):
            continue
        t = _num(row[0], 0, 1e15)
        vals = [_num(v, -MAX_ACC, MAX_ACC) for v in row[1:]]
        if t is None or any(v is None for v in vals[:3]):
            continue
        acc = (vals[0], vals[1], vals[2])
        incl = vals[3:] if len(vals) == 6 and all(v is not None for v in vals[3:]) else None
        grav = (incl[0] - acc[0], incl[1] - acc[1], incl[2] - acc[2]) if incl else None
        samples.append(SensorSample(t / 1000, acc, grav))
    samples.sort(key=lambda x: x.t)
    speed = _num(m.get("speed_mps"), 0, 100)
    speed_t = _num(m.get("speed_t"), 0, 1e15)
    if speed is not None and speed_t is None:
        speed_t = samples[-1].t * 1000 if samples else None
    if speed_t is None:
        speed = None
    if not samples and speed is None:
        return None
    return SensorBatch(samples, speed, None if speed_t is None else speed_t / 1000)


def flow_grey(img: np.ndarray) -> np.ndarray:
    """The 320 x 180 grey copy everything here works on (already one: returned as it is)."""
    if img.ndim == 2 and img.shape[1] == FLOW[0] and img.shape[0] == FLOW[1]:
        return img
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.resize(grey, FLOW, interpolation=cv2.INTER_AREA)


@dataclass(slots=True)
class Motion:
    """How the front picture moved: the jump (jolt) and the speed read from the road."""
    t: float  # time of the picture (s)
    shift: float  # vertical jump of the whole picture since the last one, share of its height (+ = down)
    response: float  # how sure phaseCorrelate is (0..1); very low = a different scene (video cut)
    speed: float | None  # m/s, None when there were too few road points
    cut: bool  # a different scene (video looped, camera changed): histories were reset
    points: int = 0  # road points used for the speed


class MotionEstimator:
    """Front picture -> Motion. One instance; keeps only the previous small pictures."""

    def __init__(self) -> None:
        """Start with no previous picture."""
        self.reset()

    def reset(self) -> None:
        """Forget the previous picture (new scene or camera)."""
        self._small = None
        self._t = None
        self._flow = None  # (grey 320 x 180, time) of the last picture the flow ran on
        self._n = 0
        self._win = cv2.createHanningWindow(SMALL, cv2.CV_32F)

    def update(self, img: np.ndarray, t: float, horizon_y: float, camera_h: float, hfov_deg: float,
               cut_response: float, road_grid: np.ndarray | None = None, every_n: int = 1) -> Motion | None:
        """img: BGR picture as decoded, or its flow_grey() copy. None for the first picture after a
        (re)start.

        The jolt (phaseCorrelate, about 0.5 ms) is measured on every picture; the speed (optical
        flow, about 2 ms) only on every `every_n`-th one, against the last picture it ran on."""
        flow = flow_grey(img)
        small = cv2.resize(flow, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        prev_small, prev_t = self._small, self._t
        self._small, self._t = small, t
        if prev_small is None or t - prev_t > MAX_GAP_S or t <= prev_t:
            self._flow, self._n = (flow, t), 0
            return None
        (dx, dy), response = cv2.phaseCorrelate(prev_small, small, self._win)
        cut = response < cut_response or abs(dx) > 0.25 * SMALL[0] or abs(dy) > 0.4 * SMALL[1]
        if cut:
            self._flow, self._n = (flow, t), 0
            return Motion(t, 0.0, float(response), None, True)
        self._n += 1
        speed, n = None, 0
        if every_n > 0 and self._n >= every_n:  # 0 = no speed (sudden brake is off)
            self._n = 0
            prev_flow, flow_t = self._flow
            self._flow = (flow, t)
            if t - flow_t <= MAX_GAP_S * every_n:
                speed, n = road_speed(prev_flow, flow, t - flow_t, horizon_y, camera_h, hfov_deg, road_grid)
        return Motion(t, float(dy) / SMALL[1], float(response), speed, False, n)


def road_speed(prev: np.ndarray, cur: np.ndarray, dt: float, horizon_y: float, camera_h: float,
               hfov_deg: float, road_grid: np.ndarray | None = None) -> tuple[float | None, int]:
    """Our forward speed (m/s) from road points moving down the picture. (None, n) if unsure."""
    h, w = prev.shape[:2]
    yh = horizon_y * h
    top = int(min(h - 2, yh + 0.08 * h))
    mask = np.zeros_like(prev)
    mask[top : int(0.97 * h), int(0.15 * w) : int(0.85 * w)] = 255
    if road_grid is not None and road_grid.any():
        mask &= cv2.resize(road_grid.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=100, qualityLevel=0.01, minDistance=5, mask=mask)
    if p0 is None or len(p0) < MIN_POINTS:
        return None, 0 if p0 is None else len(p0)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(15, 15), maxLevel=3)
    ok = st.ravel() == 1
    a0, a1 = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    if len(a0) < MIN_POINTS:
        return None, len(a0)
    ym = (a0[:, 1] + a1[:, 1]) / 2 - yh
    keep = ym > 0.05 * h
    ym, dy = ym[keep], (a1[:, 1] - a0[:, 1])[keep]
    if len(ym) < MIN_POINTS:
        return None, len(ym)
    x = np.stack([ym**2, np.ones_like(ym)], axis=1)  # dy = a (y - horizon)^2 + b (b: picture tilt)
    for _ in range(2):  # fit, drop points far off the line (cars, shadows), fit again
        coef, *_ = np.linalg.lstsq(x, dy, rcond=None)
        res = np.abs(x @ coef - dy)
        good = res <= max(3 * float(np.median(res)), 0.3)
        if good.sum() < MIN_POINTS:
            return None, int(good.sum())
        x, dy = x[good], dy[good]
    coef, *_ = np.linalg.lstsq(x, dy, rcond=None)
    focal = focal_px(w, hfov_deg, h)
    return float(coef[0]) * camera_h * focal / dt, len(dy)


class IncidentDetector:
    """Motion -> "sudden_brake" / "hard_jolt" (or None). Rules (all numbers are Settings):

    Sudden brake: speed readings from fewer than motion_min_points road points are ignored; the
    speed is the median of the last 7 readings (spikes from a car crossing the road area or sun
    glare are dropped). It must fall at brake_decel_mps2 or faster (straight-line fit over
    brake_window_s) for brake_min_s, from at least brake_min_speed_kmh (the median speed before
    the fall). A fall faster than brake_max_decel_mps2 is a measuring error (no car brakes that
    hard). Then, for brake_confirm_s, the speed must stay down by brake_drop_ratio: a misreading
    jumps back, a real brake does not. (The save waits incident_after_s anyway.)
    Hard jolt: the picture jumps by jolt_shift of its height or more in one step, and by
    jolt_factor times the usual shaking of the last 2 s (bad roads always shake). A jolt within
    jolt_pothole_window_s after a pothole or speed breaker came under the car (note_flat) is that
    pothole, not an incident, unless it is as big as jolt_crash_shift.
    A video cut or a gap resets everything. The same cause is not reported again within
    incident_cause_cooldown_s.
    """

    def __init__(self, settings) -> None:
        """Start with empty histories."""
        self.settings = settings
        self.reset()
        self._last_report: dict[str, float] = {}
        self.suppressed_jolts = 0  # jolts put down to a pothole / speed breaker (for reports)
        # Video and sensors agree: kept across video cuts (the sensors do not care about the picture).
        self._sensor_peaks: deque = deque(maxlen=600)  # (t, up/down jerk in g) of every sensor sample
        self._last_sensor_t = -1e9  # phone time of the newest sensor sample
        self._last_motion_t: float | None = None  # phone time of the newest measured front picture
        self._pending_sensor: tuple[float, tuple] | None = None  # a sensor jolt waiting for the video
        self.unconfirmed = 0  # jolts dropped because the other side did not feel them (for reports)

    def reset(self) -> None:
        """Forget speeds, jolts and pending brakes."""
        self._raw: deque = deque(maxlen=7)  # recent speeds, for the median
        self._speeds: deque = deque()  # (t, smoothed speed)
        self._shifts: deque = deque()  # (t, |shift|)
        self._brake_since: float | None = None
        self._pending: tuple[float, float, float, list] | None = None  # (time, speed before, decel, speeds after)
        self._flat_t = -1e9
        self._decel: deque = deque()  # (t, m/s2 along the car) from the accelerometer
        self._gps: deque = deque()  # (t, m/s) GPS speeds
        self._cut_speeds: deque = deque()  # (t, m/s) raw road speeds for the crash rule
        self._crash: tuple[float, float, list] | None = None  # (cut time, speed before, speeds after)
        self._pending_video: tuple[float, tuple] | None = None  # a video jolt waiting for the sensors

    def note_flat(self, t: float) -> None:
        """A pothole or speed breaker is right in front of / under the car now."""
        self._flat_t = t

    def _cooled(self, cause: str, t: float) -> bool:
        """Has enough time passed since this cause was last reported?"""
        return t - self._last_report.get(cause, -1e9) >= self.settings.incident_cause_cooldown_s

    def update(self, m: Motion | None) -> tuple[str, dict] | None:
        """Check one movement reading for a sudden brake or a hard jolt."""
        if m is None:
            return None
        s = self.settings
        self._last_motion_t = m.t
        if m.cut:
            flat_t, crash = self._flat_t, self._crash
            if crash is None and s.cut_brake:
                before = self._cut_before(m.t, s)
                if before is not None:
                    crash = (m.t, before, [])
            self.reset()
            self._flat_t, self._crash = flat_t, crash
            return None
        t = m.t
        out = self._agree_video(self._jolt(m, s), m, s) or self._confirm_pending_sensor(m, s)
        crash = self._after_cut(m, s) if self._crash is not None else None
        if s.cut_brake and m.speed is not None and m.points >= s.cut_brake_min_points:
            self._cut_speeds.append((t, m.speed))
            while self._cut_speeds and t - self._cut_speeds[0][0] > s.cut_brake_window_s:
                self._cut_speeds.popleft()
        brake = self._brake(m, s) if s.brake_auto else None  # off until phase B (see Settings)
        out = out or crash or brake
        if out is not None:
            if not self._cooled(out[0], t):
                return None
            self._last_report[out[0]] = t
        return out

    # ---------------- phase B: the phone's own sensors ----------------
    def update_sensors(self, batch: SensorBatch) -> tuple[str, dict] | None:
        """Motion sensor samples and GPS speed from the front phone. Returns the first incident."""
        s = self.settings
        hit = None
        for x in batch.samples:
            self._note_sensor(x, s)
            hit = hit or self._cooled_hit(self._confirm_pending_video(x.t, s), x.t)
            hit = hit or self._cooled_hit(self._agree_sensor(self._sensor_jolt(x, s), x.t, s), x.t)
            if s.sensor_brake:
                hit = hit or self._cooled_hit(self._accel_brake(x, s), x.t)
        if s.sensor_brake and batch.speed is not None:
            hit = hit or self._cooled_hit(self._gps_brake(batch.speed_t, batch.speed, s), batch.speed_t)
        return hit

    # ---------------- video and sensors must agree (2026-12-18) ----------------
    def _sensors_on(self, t: float, s) -> bool:
        """Is the front phone sending its sensors now (so the video alone must not decide)?"""
        return s.incident_need_both and t - self._last_sensor_t <= s.sensors_max_age_s

    def _video_on(self, t: float, s) -> bool:
        """Is the front picture being measured now (so the sensors alone must not decide)?"""
        return s.incident_need_both and self._last_motion_t is not None and abs(t - self._last_motion_t) <= 1.0

    def _note_sensor(self, x: SensorSample, s) -> None:
        """Remember this sample's up/down jerk, to confirm a jolt seen in the video."""
        vertical, _ = self._axes(x, s.sensor_axis_sign)
        g = abs(vertical) if vertical is not None else math.sqrt(sum(v * v for v in x.acc))
        self._sensor_peaks.append((x.t, g / G))
        self._last_sensor_t = max(self._last_sensor_t, x.t)

    def _agree_video(self, jolt, m: Motion, s):
        """A jolt seen in the video: report it if the sensors felt it too (or are off, or it is a
        crash); else wait up to incident_agree_s for the sensor samples (they come every 0.5 s)."""
        if self._pending_video is not None and m.t - self._pending_video[0] > s.incident_agree_s + s.sensors_max_age_s:
            self._pending_video = None  # the sensors never felt it
            self.unconfirmed += 1
        if jolt is None:
            return None
        if jolt[1]["shift"] >= s.jolt_crash_shift or not self._sensors_on(m.t, s):
            return jolt
        peak = max((g for t, g in self._sensor_peaks if abs(t - m.t) <= s.incident_agree_s), default=0.0)
        if peak >= s.incident_agree_g:
            return jolt[0], {**jolt[1], "accel_g": round(peak, 2), "source": "video+sensors"}
        self._pending_video = (m.t, jolt)
        return None

    def _confirm_pending_video(self, t: float, s):
        """A sensor sample: does it confirm the video jolt that is waiting?"""
        if self._pending_video is None:
            return None
        pt, jolt = self._pending_video
        if t - pt > s.incident_agree_s:  # the sensors are past the window and never felt it
            self._pending_video = None
            self.unconfirmed += 1
            return None
        if pt - t > s.incident_agree_s:
            return None
        g = self._sensor_peaks[-1][1] if self._sensor_peaks else 0.0
        if g < s.incident_agree_g:
            return None
        self._pending_video = None
        return jolt[0], {**jolt[1], "accel_g": round(g, 2), "source": "video+sensors"}

    def _agree_sensor(self, jolt, t: float, s):
        """A jolt the phone felt: report it if the picture jumped too (or the video is off, or it is
        a crash); else wait up to incident_agree_s for the next front pictures."""
        if jolt is None:
            return None
        if jolt[1].get("accel_g", 0) >= s.crash_g or not self._video_on(t, s):
            return jolt
        shift = max((a for ti, a in self._shifts if abs(ti - t) <= s.incident_agree_s), default=0.0)
        if shift >= s.incident_agree_shift:
            return jolt[0], {**jolt[1], "shift": round(shift, 3), "source": "video+sensors"}
        self._pending_sensor = (t, jolt)
        return None

    def _confirm_pending_sensor(self, m: Motion, s):
        """A measured picture: does it confirm the sensor jolt that is waiting?"""
        if self._pending_sensor is None:
            return None
        pt, jolt = self._pending_sensor
        if abs(m.shift) >= s.incident_agree_shift and abs(m.t - pt) <= s.incident_agree_s:
            self._pending_sensor = None
            return jolt[0], {**jolt[1], "shift": round(abs(m.shift), 3), "source": "video+sensors"}
        if m.t - pt > s.incident_agree_s:
            self._pending_sensor = None  # the picture never jumped: a knock on the phone holder
            self.unconfirmed += 1
        return None

    def _cooled_hit(self, out, t: float):
        """Report a found incident only if its cause is not in its cooldown."""
        if out is None or not self._cooled(out[0], t):
            return None
        self._last_report[out[0]] = t
        return out

    @staticmethod
    def _axes(x: SensorSample, sign: float) -> tuple[float | None, float | None]:
        """(up/down part, along-the-car part) of the acceleration, or None without gravity.
        The front phone looks ahead, so its screen axis (z) is the car's length; braking pushes
        towards the screen (+z). sensor_axis_sign flips it for phones that report the other way."""
        if x.grav is None:
            return None, None
        g = np.array(x.grav)
        gn = float(np.linalg.norm(g))
        if gn < 3:  # not a real gravity reading
            return None, None
        gu = g / gn
        a = np.array(x.acc)
        vertical = float(a @ gu)
        f = np.array([0.0, 0.0, 1.0]) - gu[2] * gu  # screen axis made level
        fn = float(np.linalg.norm(f))
        along = sign * float(a @ (f / fn)) if fn > 0.3 else None
        return vertical, along

    def _sensor_jolt(self, x: SensorSample, s) -> tuple[str, dict] | None:
        """A hard jolt from the phone's accelerometer (pothole, or a crash above crash_g)."""
        total = math.sqrt(sum(v * v for v in x.acc))
        if total >= s.crash_g * G:
            return "hard_jolt", {"accel_g": round(total / G, 2), "source": "accelerometer"}
        vertical, _ = self._axes(x, s.sensor_axis_sign)
        up_down = abs(vertical) if vertical is not None else total
        if up_down < s.jolt_g * G:
            return None
        if x.t - self._flat_t <= s.jolt_pothole_window_s:
            self.suppressed_jolts += 1
            return None
        return "hard_jolt", {"accel_g": round(up_down / G, 2), "source": "accelerometer"}

    def _accel_brake(self, x: SensorSample, s) -> tuple[str, dict] | None:
        """A sudden brake from the phone's accelerometer along the car."""
        _, along = self._axes(x, s.sensor_axis_sign)
        if along is None:
            return None
        d = self._decel
        d.append((x.t, along))
        while d and x.t - d[0][0] > s.brake_min_s:
            d.popleft()
        if len(d) < 3 or d[-1][0] - d[0][0] < 0.8 * s.brake_min_s:
            return None
        vals = [v for _, v in d]
        if float(np.mean(vals)) < s.brake_decel_mps2 or min(vals) < 0.5 * s.brake_decel_mps2:
            return None
        if float(np.mean(vals)) > s.brake_max_decel_mps2 * 2:  # a knock, not braking (that is a jolt)
            return None
        d.clear()
        return "sudden_brake", {"decel_mps2": round(float(np.mean(vals)), 1), "source": "accelerometer"}

    def _gps_brake(self, t: float, v: float, s) -> tuple[str, dict] | None:
        """A sudden brake from the GPS speed falling fast."""
        g = self._gps
        if g and t <= g[-1][0]:
            return None  # the same fix again
        g.append((t, v))
        while g and t - g[0][0] > s.gps_brake_window_s * 2:
            g.popleft()
        # the steepest fall from any fix at least 1 s back (GPS speed jitters within a second)
        best = None
        for ti, vi in g:
            if 1.0 <= t - ti <= s.gps_brake_window_s:
                d = (vi - v) / (t - ti)
                if best is None or d > best[0]:
                    best = (d, vi)
        if best is None:
            return None
        decel, before = best
        if (s.brake_decel_mps2 <= decel <= s.brake_max_decel_mps2 and before * 3.6 >= s.brake_min_speed_kmh
                and before - v >= s.brake_drop_ratio * before):
            g.clear()
            return "sudden_brake", {"decel_mps2": round(decel, 1), "speed_before_kmh": round(before * 3.6),
                                    "source": "gps"}
        return None

    def _jolt(self, m: Motion, s) -> tuple[str, dict] | None:
        """A hard jolt from the whole front picture jumping up or down."""
        t, a = m.t, abs(m.shift)
        hist = self._shifts
        while hist and t - hist[0][0] > 2.0:
            hist.popleft()
        usual = float(np.median([v for _, v in hist])) if len(hist) >= 10 else None
        hist.append((t, a))
        if usual is None or a < s.jolt_shift or a < s.jolt_factor * max(usual, 1e-4):
            return None
        if a < s.jolt_crash_shift and t - self._flat_t <= s.jolt_pothole_window_s:
            self.suppressed_jolts += 1
            return None
        return "hard_jolt", {"shift": round(a, 3), "usual_shift": round(usual, 4)}

    def _brake(self, m: Motion, s) -> tuple[str, dict] | None:
        """A sudden brake from the road speed read in the video (off by default: too many false alarms)."""
        t = m.t
        if m.speed is None or m.points < s.motion_min_points:
            return None
        self._raw.append(m.speed)
        v = float(np.median(self._raw))
        hist = self._speeds
        hist.append((t, v))
        while hist and t - hist[0][0] > 3.0:
            hist.popleft()
        if self._pending is not None:
            return self._confirm(t, v, s)
        pts = [(ti, vi) for ti, vi in hist if t - ti <= s.brake_window_s]
        if len(pts) < 4 or pts[-1][0] - pts[0][0] < s.brake_window_s * 0.6:
            return None
        ts = np.array([p[0] for p in pts])
        vs = np.array([p[1] for p in pts])
        decel = -float(np.polyfit(ts - ts[0], vs, 1)[0])  # m/s per s, + = slowing down
        if decel < s.brake_decel_mps2 or decel > s.brake_max_decel_mps2:
            self._brake_since = None
            return None
        if self._brake_since is None:
            self._brake_since = t
        older = [vi for ti, vi in hist if t - ti > s.brake_window_s + s.brake_min_s]
        if t - self._brake_since < s.brake_min_s or len(older) < 3:
            return None
        before = float(np.median(older))
        if before * 3.6 >= s.brake_min_speed_kmh and before - v >= s.brake_drop_ratio * before:
            self._pending = (t, before, decel, [])
            self._brake_since = None
        return None

    def _cut_before(self, t: float, s) -> float | None:
        """Our speed (m/s) just before a cut, if we were clearly moving (else None)."""
        vals = [v for ti, v in self._cut_speeds if t - ti <= s.cut_brake_window_s]
        if len(vals) < 3:
            return None
        v = float(np.median(vals))
        return v if v * 3.6 >= s.cut_brake_min_speed_kmh else None

    def _after_cut(self, m: Motion, s) -> tuple[str, dict] | None:
        """After a cut while moving: a crash (reported as sudden_brake) if the speed is now near 0."""
        t0, before, after = self._crash
        if m.speed is not None and m.points >= s.cut_brake_min_points:
            after.append(m.speed)
        if m.t - t0 < s.brake_confirm_s or len(after) < 3:
            if m.t - t0 > s.cut_brake_wait_s:
                self._crash = None
            return None
        self._crash = None
        v = float(np.median(after))
        if v <= s.cut_brake_stop_ratio * before:
            return "sudden_brake", {"speed_before_kmh": round(before * 3.6), "speed_after_kmh": round(max(v, 0) * 3.6),
                                    "source": "crash"}
        return None

    def _confirm(self, t: float, v: float, s) -> tuple[str, dict] | None:
        """Keep a possible brake only if the speed stays down (a misreading jumps back)."""
        t0, before, decel, after = self._pending
        after.append(v)
        if t - t0 < s.brake_confirm_s:
            return None
        self._pending = None
        if float(np.median(after)) <= (1 - s.brake_drop_ratio) * before:
            return "sudden_brake", {"decel_mps2": round(decel, 1), "speed_before_kmh": round(before * 3.6)}
        return None


class MotionWorker(threading.Thread):
    """Own thread: measures the front pictures it is given and reports incidents.

    offer() is called from the inference thread with the decoded picture; it makes the small grey
    copy and replaces any picture not measured yet (never a queue). handle() does the work."""

    def __init__(self, settings_fn, report_fn, horizon_fn) -> None:
        """Own thread for incident checks, so detection never waits for them."""
        super().__init__(name="motion", daemon=True)
        self._settings, self._report, self._horizon = settings_fn, report_fn, horizon_fn
        self.estimator = MotionEstimator()
        self.detector = IncidentDetector(settings_fn())
        self._slot = None
        self._sensors: deque = deque(maxlen=50)  # motion messages not handled yet (small, not frames)
        self._cv = threading.Condition()
        self._halt = False
        self.last_ms = 0.0  # time of the last handle()
        self.last_motion: Motion | None = None

    def offer(self, img: np.ndarray, t: float, road_grid: np.ndarray | None = None) -> None:
        """Hand over a small grey copy of the newest front picture (newest wins)."""
        grey = flow_grey(img)
        with self._cv:
            self._slot = (grey, t, road_grid)
            self._cv.notify()

    def note_flat(self, t: float) -> None:
        """A pothole or speed breaker is just ahead: the next jolt is that, not a crash."""
        self.detector.note_flat(t)

    def offer_sensors(self, batch: SensorBatch) -> None:
        """From the event loop: the front phone's motion sensors (phase B)."""
        with self._cv:
            self._sensors.append(batch)
            self._cv.notify()

    def handle_sensors(self, batch: SensorBatch):
        """Check one batch of phone sensor readings for incidents."""
        det = self.detector
        det.settings = self._settings()
        hit = det.update_sensors(batch)
        if hit is not None:
            self._report(*hit)
        return hit

    def stop(self) -> None:
        """Stop the thread when the server stops."""
        with self._cv:
            self._halt = True
            self._cv.notify()

    def run(self) -> None:
        """Wait for pictures and sensor batches and check them."""
        while True:
            with self._cv:
                while self._slot is None and not self._sensors and not self._halt:
                    self._cv.wait()
                if self._halt:
                    return
                item, self._slot = self._slot, None
                batches = list(self._sensors)
                self._sensors.clear()
            try:
                for b in batches:
                    self.handle_sensors(b)
                if item is not None:
                    self.handle(*item)
            except Exception:
                log.exception("measuring the car's movement failed; continuing")

    def handle(self, grey: np.ndarray, t: float, road_grid: np.ndarray | None = None):
        """Measure one picture's movement and report an incident if one is found."""
        s = self._settings()
        t0 = time.perf_counter()
        det = self.detector
        det.settings = s
        every_n = s.motion_every_n if (s.brake_auto or s.cut_brake) else 0  # the speed is only needed for brakes
        m = self.estimator.update(grey, t, self._horizon(), s.camera_height_m, s.hfov_deg, s.motion_cut_response,
                                  road_grid, every_n)
        self.last_motion = m  # for tests and debugging
        hit = det.update(m)
        self.last_ms = (time.perf_counter() - t0) * 1000
        if hit is not None:
            self._report(*hit)
        return hit
