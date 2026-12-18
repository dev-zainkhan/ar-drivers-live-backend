"""Measure the sudden brake / hard jolt rules (app/core/incidents.py) on videos.

Usage (from server/):
    ..\\.venv\\Scripts\\python.exe tools\\eval_incidents.py VIDEO [VIDEO ...] [options]

Every video is played the way the server sees the front camera: pictures at --det-fps
(default 20, by the video's own clock), made 640 x 360 like the phones send. For each video it
prints the incidents found (time, cause, what was measured) and the time the measuring took.

Kinds of video (--kind, one for all the videos given):
  normal   ordinary driving: every incident found is a false alarm (reported per hour)
  brake    clips with one hard brake each: found or missed
  pothole  clips driving over potholes / speed breakers: any incident is a false alarm
--labels FILE.csv instead gives one row per video: path,kind[,start_s,end_s].

--synthetic N adds N made-up events per normal video (clearly marked "synthetic" in the
report): a hard brake (the video is slowed to a stop at --brake-decel m/s2, default 6) and a
pothole-style jolt (the picture shaken down and back over 2 pictures). They test the rules, not
real driving; real brake and pothole clips are still needed.

--flat-model runs our road objects model (road_objects.pt) 6 times a second, so the pothole rule
works as on the server (needs the GPU, slower).

The horizon (--horizon, 0..1 from the top) and camera height must fit the video, or the speed
is wrong by a factor; the brake rule also needs the speed to fall by a share, so it still works
roughly. Writes nothing in the project. Use --json FILE to save the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.incidents import IncidentDetector, MotionEstimator, flow_grey  # noqa: E402
from app.models.schemas import Settings  # noqa: E402

SIZE = (640, 360)


def pictures(path: Path, det_fps: float, start_s: float = 0.0, end_s: float | None = None):
    """(time s, BGR 640 x 360) at det_fps by the video's clock."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(start_s * fps)
    last = n if end_s is None else min(n, int(end_s * fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    next_t = start_s
    for i in range(first, last):
        t = i / fps
        if t + 1e-6 < next_t:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        next_t += 1.0 / det_fps
        yield t, cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    cap.release()


class FlatModel:
    """road_objects.pt at 6 fps: calls note_flat when a pothole / speed breaker is near."""

    def __init__(self, settings: Settings, horizon: float) -> None:
        """Our road objects model, to know where potholes and speed breakers are."""
        from ultralytics import YOLO

        from app.core.road_objects import ground_distance_m, map_class

        self.model = YOLO(str(ROOT / "weights" / "road_objects.pt"))
        self.map, self.dist = map_class, ground_distance_m
        self.s, self.h, self.due = settings, horizon, -1.0
        self.seen = 0

    def check(self, t: float, img, det: IncidentDetector) -> None:
        """Look for potholes and speed breakers a few times per second."""
        if t < self.due:
            return
        self.due = t + 1 / 6
        r = self.model.predict(img, conf=self.s.conf, verbose=False)[0]
        for b, c in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            m = self.map(r.names[int(c)])
            if m and m[0] in ("pothole", "speed breaker"):
                d = self.dist(b, SIZE[0], SIZE[1], self.h, self.s.camera_height_m, self.s.hfov_deg)
                if d is not None and d <= self.s.jolt_flat_near_m:
                    det.note_flat(t)
                    self.seen += 1


def run(frames, s: Settings, horizon: float, flat: FlatModel | None = None) -> dict:
    """Run the incident rules over one video and collect what they found."""
    s = s.model_copy(update={"brake_auto": True})  # measure brakes too, although they are off in the car
    est, det = MotionEstimator(), IncidentDetector(s)
    hits, ms_prep, ms_jolt, ms_flow, speeds, n, t_first, t_last = [], [], [], [], [], 0, None, None
    for t, img in frames:
        t_first = t if t_first is None else t_first
        t_last = t
        if flat is not None:
            flat.check(t, img, det)
        t0 = time.perf_counter()
        grey = flow_grey(img)  # the inference thread's part (MotionWorker.offer)
        ms_prep.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        m = est.update(grey, t, horizon, s.camera_height_m, s.hfov_deg, s.motion_cut_response, None, s.motion_every_n)
        r = det.update(m)
        ms = (time.perf_counter() - t0) * 1000
        n += 1
        if m is not None and not m.cut:
            (ms_flow if m.points else ms_jolt).append(ms)
            if m.speed is not None:
                speeds.append(m.speed * 3.6)
        if r:
            hits.append({"t": round(t, 2), "cause": r[0], "peak": r[1]})
    length = 0.0 if t_first is None else t_last - t_first

    def stat(v):
        """Median and 95th percentile of a list."""
        return {"median": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)} if v else None

    return {"seconds": round(length, 1), "pictures": n, "incidents": hits, "suppressed_jolts": det.suppressed_jolts,
            "ms_inference_thread": stat(ms_prep), "ms_jolt_only": stat(ms_jolt), "ms_with_flow": stat(ms_flow),
            "speed_kmh": {"median": round(float(np.median(speeds))), "p90": round(float(np.percentile(speeds, 90)))} if speeds else None}


# ---- made-up events on normal driving (synthetic) -------------------------------------------

def braked(frames: list, at: int, det_fps: float, brake_s=1.5, end_factor=0.25, before_s=3.0, after_s=2.0):
    """Pictures around `at`, played at full speed, then slowed from 1 to end_factor over brake_s
    (constant slowing), then at end_factor. Picture times stay det_fps apart."""
    out, pos, dt = [], float(at - before_s * det_fps), 1.0 / det_fps
    k = 0
    total = int((before_s + brake_s + after_s) * det_fps)
    for k in range(total):
        tk = k * dt
        if tk < before_s:
            r = 1.0
        elif tk < before_s + brake_s:
            r = 1.0 - (1.0 - end_factor) * (tk - before_s) / brake_s
        else:
            r = end_factor
        i = int(round(pos))
        if i < 0 or i >= len(frames):
            return None
        out.append((frames[0][0] + (at - before_s * det_fps) * dt + tk, frames[i][1]))
        pos += r
    return out


def jolted(frames: list, at: int, det_fps: float, size=0.06, around_s=3.0):
    """Pictures around `at` with the picture pushed down by `size` of its height and back
    over 3 pictures (down, half, back), like the camera hitting a pothole."""
    a, b = int(at - around_s * det_fps), int(at + around_s * det_fps)
    if a < 0 or b >= len(frames):
        return None
    out = []
    for i in range(a, b):
        t, img = frames[i]
        k = {at: size, at + 1: size / 2}.get(i, 0.0)
        if k:
            img = np.roll(img, int(k * SIZE[1]), axis=0)
            img[: int(k * SIZE[1])] = img[int(k * SIZE[1])]
        out.append((t, img))
    return out


def synthetic(path: Path, seconds: float, a, s: Settings, horizon: float, report: dict) -> None:
    """Made-up brakes and jolts at random places of a normal video. Only the 10 s around each
    place are read (a long video does not fit in memory). A brake only counts where the car
    was driving at 20 km/h or more before it (a parked car cannot brake)."""
    rng = np.random.default_rng(0)
    pad = 4.0
    for kind_s, make in (("brake", braked), ("jolt", jolted)):
        found = tried = 0
        for at_s in rng.uniform(pad + 1, max(pad + 2, seconds - 7), a.synthetic):
            frames = list(pictures(path, a.det_fps, at_s - pad, at_s + 6))
            at = int(pad * a.det_fps)
            clip = make(frames, at, a.det_fps)
            if clip is None:
                continue
            want = "sudden_brake" if kind_s == "brake" else "hard_jolt"
            if kind_s == "brake":
                before = run(iter(frames[:at]), s, horizon)["speed_kmh"]
                if before is None or before["median"] < 20:
                    continue
                # brake to a stop at a.brake_decel m/s2 (as measured with this horizon). Slowed
                # pictures repeat the video's frames; a stopped car repeats one frame.
                brake_s = before["median"] / 3.6 / a.brake_decel
                clip = braked(frames, at, a.det_fps, brake_s=brake_s, end_factor=0.0)
                if clip is None:
                    continue
            tried += 1
            r = run(iter(clip), s, horizon)
            ok = any(h["cause"] == want for h in r["incidents"])
            found += ok
            report["synthetic"].append({"video": path.name, "event": kind_s, "at_s": round(float(at_s), 1),
                                        "found": ok, "incidents": r["incidents"], "speed_kmh": r["speed_kmh"]})
        print(f"  synthetic {kind_s}: found {found} of {tried}")


def main() -> None:
    """Measure the sudden brake and hard jolt rules on videos."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--kind", choices=["normal", "brake", "pothole"], default="normal")
    ap.add_argument("--labels", type=Path, help="CSV: path,kind[,start_s,end_s]")
    ap.add_argument("--horizon", type=float, default=None, help="horizon 0..1 (default: the setting, 0.45)")
    ap.add_argument("--camera-height", type=float, default=None)
    ap.add_argument("--det-fps", type=float, default=20)
    ap.add_argument("--every-n", type=int, default=None, help="optical flow on every n-th picture")
    ap.add_argument("--synthetic", type=int, default=0, help="made-up brakes and jolts per normal video")
    ap.add_argument("--brake-decel", type=float, default=6.0, help="m/s2 of the made-up brakes (a hard brake: 6)")
    ap.add_argument("--flat-model", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    s = Settings()
    if a.camera_height is not None:
        s.camera_height_m = a.camera_height
    if a.every_n is not None:
        s.motion_every_n = a.every_n
    horizon = a.horizon if a.horizon is not None else s.horizon_y["front"]
    jobs = [(v, a.kind, 0.0, None) for v in a.videos]
    if a.labels:
        with open(a.labels, newline="", encoding="utf8") as f:
            for row in csv.reader(f):
                if row and not row[0].startswith("#"):
                    jobs.append((Path(row[0]), row[1], float(row[2]) if len(row) > 2 and row[2] else 0.0,
                                 float(row[3]) if len(row) > 3 and row[3] else None))
    flat = FlatModel(s, horizon) if a.flat_model else None
    report = {"settings": {"horizon": horizon, "camera_height_m": s.camera_height_m, "det_fps": a.det_fps,
                           "motion_every_n": s.motion_every_n}, "videos": [], "synthetic": []}
    for path, kind, start, end in jobs:
        res = run(pictures(path, a.det_fps, start, end), s, horizon, flat)
        res.update(video=str(path), kind=kind)
        report["videos"].append(res)
        per_h = len(res["incidents"]) / max(res["seconds"], 1) * 3600
        print(f"\n[{kind}] {path.name}  {res['seconds']} s, {res['pictures']} pictures, speed {res['speed_kmh']}")
        print(f"  incidents: {len(res['incidents'])} ({per_h:.1f} per hour)  pothole jolts ignored: {res['suppressed_jolts']}")
        for h in res["incidents"]:
            print(f"    {h['t']:8.2f} s  {h['cause']}  {h['peak']}")
        print(f"  ms per picture: inference thread {res['ms_inference_thread']}; motion thread: jolt only "
              f"{res['ms_jolt_only']}, with optical flow {res['ms_with_flow']}")
        if kind == "normal" and a.synthetic:
            synthetic(path, res["seconds"], a, s, horizon, report)
    if a.json:
        a.json.write_text(json.dumps(report, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
