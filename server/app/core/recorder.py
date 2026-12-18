"""Incident recorder (slides 45-47): always keep the last 90 s of every camera; on an incident
save them as one video per camera, plus the warnings given in that time.

- add() runs on the event loop for every incoming frame. It only keeps a reference to the
  phone's JPEG bytes (no copy, no decoding), at record_fps, and drops frames older than
  record_seconds. Memory: 4 cameras x 90 s x 10 fps x ~40 KB = about 150 MB.
- save() takes a snapshot of the buffers on the event loop (fast: a new list per camera; the
  JPEG bytes are shared, not copied, because they never change) and writes the files in one
  writer thread, so live video is never slowed down. Writing a video needs decoded pictures,
  so that thread decodes the saved JPEGs; this is the only decoding outside the inference
  thread and it happens only when an incident is saved.
- The writer encodes one camera after the other at the lowest thread priority (2026-12-09):
  four cameras at once took 4 CPU cores and the front camera fell from 19 to ~8 checks per
  second for ~70 s. One at a time keeps the front camera at ~19; a save takes ~3 minutes.
- An incident that comes while a save is running waits (at most one waits); a further one is
  dropped ("dropped, save in progress"). Every save() sends `incident_detected` at once
  (status saving / queued / dropped); `incident` follows when the files are written.
- Videos are WebM (VP8): browsers can play them, and OpenCV writes VP8 without extra libraries.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.protocol import POSITIONS
from app.models.schemas import IncidentWarning

if TYPE_CHECKING:
    from app.core.runtime import Runtime

log = logging.getLogger("da.recorder")


class IncidentRecorder:
    """Keeps the last 90 seconds of every camera and writes them as videos when an incident is saved."""
    def __init__(self, rt: "Runtime", folder: Path) -> None:
        """Empty picture buffers and one writer thread."""
        self.rt = rt
        self.folder = folder
        self._frames: dict[str, deque] = {p: deque() for p in POSITIONS}  # (time s, jpeg bytes)
        self._last_kept: dict[str, float] = {p: 0.0 for p in POSITIONS}
        self._warnings: deque = deque()  # (time s, camera, code, level, text, distance_m)
        self._last_codes: dict[str, set] = {p: set() for p in POSITIONS}
        self._lock = threading.Lock()
        self._busy = False  # the writer thread is working
        self._pending: tuple | None = None  # one incident waiting for the writer
        self._last_save = 0.0
        self.last_snapshot_bytes = 0  # JPEG bytes held by the last snapshot (for reports)
        self.dropped = 0  # incidents dropped because a save was running and one was waiting
        self.refused = ""  # why the last save() returned False

    # ---------------- collecting (event loop) ----------------
    def add(self, position: str, jpeg: bytes, now: float | None = None) -> None:
        """Keep a camera picture in the last-90-seconds buffer (only record_fps of them)."""
        now = time.time() if now is None else now
        s = self.rt.settings
        if now - self._last_kept[position] < 1.0 / max(1.0, s.record_fps) - 1e-3:
            return
        self._last_kept[position] = now
        buf = self._frames[position]
        buf.append((now, jpeg))
        while buf and now - buf[0][0] > s.record_seconds:
            buf.popleft()

    def note_warnings(self, cameras: dict, now: float | None = None) -> None:
        """Remember each new warning (camera, code) as it starts, for "Warnings before it"."""
        now = time.time() if now is None else now
        for cam, w in cameras.items():
            codes = set(w["codes"]) if w["level"] in ("caution", "danger") else set()
            for code in codes - self._last_codes[cam]:
                dist = None
                text = w["text"]
                if "," in text and text.rstrip().endswith("m"):
                    try:
                        dist = int(round(float(text.rsplit(",", 1)[1].strip().rstrip("m").strip())))
                    except ValueError:
                        dist = None
                self._warnings.append((now, cam, code, w["level"], text.split(",")[0], dist))
            self._last_codes[cam] = codes
        limit = self.rt.settings.record_seconds
        while self._warnings and now - self._warnings[0][0] > limit:
            self._warnings.popleft()

    # ---------------- saving ----------------
    def save(self, cause: str, now: float | None = None, detail: dict | None = None) -> bool:
        """Start saving the buffered seconds as an incident (call it on the event loop). False if
        one was saved just before (cooldown), nothing is recorded, or a save is running and
        another incident is already waiting (that one is dropped)."""
        now = time.time() if now is None else now
        s = self.rt.settings
        if now - self._last_save < s.incident_cooldown_s:
            self.refused = "an incident was saved a moment ago"
            return False
        # snapshot: new lists, only the last record_seconds (a camera that went offline keeps its
        # old pictures in its buffer; they must not stretch the videos, found 2026-12-10)
        frames = {p: [x for x in buf if now - x[0] <= s.record_seconds] for p, buf in self._frames.items()}
        frames = {p: f for p, f in frames.items() if f}
        if not frames:
            self.refused = "nothing recorded yet"
            return False
        job = (cause, now, frames, list(self._warnings), detail)
        with self._lock:
            if not self._busy:
                self._busy, status = True, "saving"
                threading.Thread(target=self._writer, args=(job,), name="incident-writer", daemon=True).start()
            elif self._pending is None:
                self._pending, status = job, "queued"
            else:
                status = "dropped"
        if status == "dropped":
            self.dropped += 1
            self.refused = "dropped, save in progress"
            log.warning("%s dropped, save in progress (and one more is waiting)", cause)
        else:
            self._last_save = now
            self.last_snapshot_bytes = sum(len(j) for buf in frames.values() for _, j in buf)
            log.info("%s: %s, snapshot %d pictures, %.1f MB", cause, status,
                     sum(len(b) for b in frames.values()), self.last_snapshot_bytes / 1e6)
        msg = {"type": "incident_detected", "cause": cause, "status": status, "ts": int(now * 1000)}
        if detail:
            msg["peak"] = detail
        self._publish(msg)
        return status != "dropped"

    def _publish(self, msg: dict) -> None:
        """Send an incident message to the apps from the writer thread."""
        if self.rt.loop is not None:
            self.rt.loop.call_soon_threadsafe(self.rt.broadcaster.publish_json, msg)

    def _writer(self, job: tuple) -> None:
        """The writer thread: this job, then the waiting one if any."""
        low_priority()
        while job is not None:
            self._write(*job)
            with self._lock:
                job, self._pending = self._pending, None
                if job is None:
                    self._busy = False

    @property
    def saving(self) -> bool:
        """Is an incident being written now?"""
        return self._busy

    @staticmethod
    def _write_video(out: Path, cam: str, buf: list, start: float, now: float, fps: float) -> bool:
        """One camera's frames as a WebM file, each frame placed at its real time."""
        import cv2
        import numpy as np

        first = cv2.imdecode(np.frombuffer(buf[0][1], np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            return False
        h, w = first.shape[:2]
        vw = cv2.VideoWriter(str(out / f"{cam}.webm"), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
        k, last_k, img = 0, -1, first
        for i in range(int((now - start) * fps)):
            t = start + i / fps
            while k + 1 < len(buf) and buf[k + 1][0] <= t:
                k += 1
            if k != last_k:  # decode each saved JPEG only once
                dec = cv2.imdecode(np.frombuffer(buf[k][1], np.uint8), cv2.IMREAD_COLOR)
                if dec is not None and dec.shape[:2] == (h, w):
                    img = dec
                last_k = k
            vw.write(img)
        vw.release()
        return True

    def _write(self, cause: str, now: float, frames: dict, warnings: list, detail: dict | None = None) -> None:
        """Write one incident's videos, front picture and warnings, then tell the apps."""
        try:
            start = min(buf[0][0] for buf in frames.values())
            length = max(1, round(now - start))
            warn_rows = [
                IncidentWarning(camera=cam, time_in_video_s=max(0, round(t - start)), message=msg, distance_m=dist,
                                colour="orange" if level == "danger" else "yellow", was_spoken=level == "danger")
                for t, cam, code, level, msg, dist in warnings
                if t >= start
            ]
            iid = self.rt.db.add_incident(cause, datetime.fromtimestamp(now), length_s=length, warnings=warn_rows)
            out = self.folder / str(iid)
            out.mkdir(parents=True, exist_ok=True)
            fps = self.rt.settings.record_fps
            # one camera after the other (four at once slowed detection down, see the top)
            videos = {cam: f"{iid}/{cam}.webm" for cam, buf in frames.items()
                      if self._write_video(out, cam, buf, start, now, fps)}
            picture = None
            if "front" in frames:
                (out / "front.jpg").write_bytes(frames["front"][-1][1])  # the phone's own JPEG
                picture = f"{iid}/front.jpg"
            with self.rt.db.connect() as con:
                for cam, rel in videos.items():
                    con.execute("INSERT INTO incident_videos (incident, camera, video_file) VALUES (?, ?, ?)", (iid, cam, rel))
                con.execute("UPDATE incidents SET front_picture = ? WHERE id = ?", (picture, iid))
            log.info("incident %s saved (%s, %d s, %d cameras)", iid, cause, length, len(videos))
            msg = {"type": "incident", "id": iid, "cause": cause, "camera": None, "codes": [], "ts": int(now * 1000)}
            if detail:
                msg["peak"] = detail  # what was measured, e.g. {"decel_mps2": 5.2} (optional field)
            self._publish(msg)
        except Exception:
            log.exception("saving the incident failed")


def low_priority() -> None:
    """Run the calling thread at the lowest priority (Windows: THREAD_PRIORITY_IDLE)."""
    try:
        if sys.platform == "win32":
            k = ctypes.windll.kernel32
            k.SetThreadPriority(k.GetCurrentThread(), -15)
        else:
            import os

            os.nice(19)  # per thread on Linux
    except Exception:
        log.debug("could not lower the writer's priority", exc_info=True)
