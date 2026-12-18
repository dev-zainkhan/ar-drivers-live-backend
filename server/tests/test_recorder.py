"""Incident recorder (2026-12-09): one camera at a time in one low-priority writer thread, at
most one incident waiting, and `incident_detected` sent at once."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from app.core.recorder import IncidentRecorder
from app.models.schemas import Settings
from app.storage.db import Database

JPEG = cv2.imencode(".jpg", np.full((90, 160, 3), 128, np.uint8))[1].tobytes()


class NowLoop:
    """Stands in for the event loop: runs what is handed over at once."""

    def call_soon_threadsafe(self, fn, *args):
        fn(*args)


def make(tmp_path, write_s=0.0):
    db = Database(tmp_path / "t.db")
    db.init()
    sent = []
    rt = SimpleNamespace(settings=Settings(incident_cooldown_s=0), db=db, loop=NowLoop(),
                         broadcaster=SimpleNamespace(publish_json=sent.append))
    rec = IncidentRecorder(rt, tmp_path / "incidents")
    calls = []  # (camera, thread, start, end)
    real = IncidentRecorder._write_video

    def slow_write(out, cam, buf, start, now, fps):
        t0 = time.time()
        time.sleep(write_s)
        ok = real(out, cam, buf, start, now, fps)
        calls.append((cam, threading.current_thread().name, t0, time.time()))
        return ok

    rec._write_video = slow_write
    t = 1000.0
    for i in range(20):
        for cam in ("front", "left", "right", "back"):
            rec.add(cam, JPEG, now=t + i * 0.1)
    return rec, sent, calls


def wait_idle(rec, limit=20):
    end = time.time() + limit
    while rec.saving and time.time() < end:
        time.sleep(0.02)
    assert not rec.saving


def test_cameras_are_written_one_after_the_other(tmp_path):
    rec, sent, calls = make(tmp_path, write_s=0.05)
    assert rec.save("saved_by_driver", now=1002.0)
    wait_idle(rec)
    assert sorted(c[0] for c in calls) == ["back", "front", "left", "right"]
    assert {c[1] for c in calls} == {"incident-writer"}
    spans = sorted((c[2], c[3]) for c in calls)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))  # never at the same time
    assert [m["type"] for m in sent] == ["incident_detected", "incident"]
    assert sent[0]["status"] == "saving" and sent[0]["cause"] == "saved_by_driver"


def test_one_incident_waits_and_a_third_is_dropped(tmp_path):
    rec, sent, calls = make(tmp_path, write_s=0.1)
    assert rec.save("hard_jolt", now=1002.0, detail={"shift": 0.07})
    assert rec.save("saved_by_driver", now=1002.5)  # waits for the first
    assert not rec.save("hard_jolt", now=1003.0)  # one is already waiting: dropped
    assert rec.refused == "dropped, save in progress" and rec.dropped == 1
    detected = [m for m in sent if m["type"] == "incident_detected"]
    assert [m["status"] for m in detected] == ["saving", "queued", "dropped"]
    assert detected[0]["peak"] == {"shift": 0.07}
    wait_idle(rec)
    saved = [m for m in sent if m["type"] == "incident"]
    assert [m["cause"] for m in saved] == ["hard_jolt", "saved_by_driver"]
    assert len(calls) == 8  # 4 cameras x 2 incidents, all in the one writer thread


def test_snapshot_is_taken_at_save_time(tmp_path):
    rec, sent, calls = make(tmp_path, write_s=0.1)
    assert rec.save("saved_by_driver", now=1002.0)
    n = len(rec._frames["front"])
    rec.add("front", JPEG, now=1005.0)  # comes in while the videos are being written
    assert len(rec._frames["front"]) == n + 1
    assert rec.last_snapshot_bytes == 80 * len(JPEG)  # 4 cameras x 20 pictures
    wait_idle(rec)


def test_refusals_say_why(tmp_path):
    rec, sent, _ = make(tmp_path)
    empty = IncidentRecorder(rec.rt, tmp_path / "x")
    assert not empty.save("saved_by_driver", now=1.0) and empty.refused == "nothing recorded yet"
    rec.rt.settings.incident_cooldown_s = 10
    assert rec.save("saved_by_driver", now=1002.0)
    assert not rec.save("saved_by_driver", now=1003.0)
    assert rec.refused == "an incident was saved a moment ago"
    wait_idle(rec)


def test_a_camera_that_went_offline_does_not_stretch_the_videos(tmp_path):
    rec, sent, calls = make(tmp_path)
    t = 1000.0 + 600  # ten minutes later only the front camera still sends
    for i in range(20):
        rec.add("front", JPEG, now=t + i * 0.1)
    assert rec.save("saved_by_driver", now=t + 2)
    wait_idle(rec)
    assert [c[0] for c in calls] == ["front"]  # the old left/right/back pictures are not saved
    assert rec.last_snapshot_bytes == 20 * len(JPEG)
    inc = rec.rt.db.list_incidents()[0] if hasattr(rec.rt.db, "list_incidents") else None
    if inc is not None:
        assert inc.length_s <= rec.rt.settings.record_seconds
