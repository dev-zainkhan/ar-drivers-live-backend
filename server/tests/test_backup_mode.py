"""Backup mode: video files play as live cameras, frame by frame, through the same path as a phone."""
import time

from fastapi.testclient import TestClient

from app.main import create_app


def test_backup_videos_play_as_live_cameras_and_stop():
    app = create_app(enable_detector=False)
    with TestClient(app) as c:
        listed = c.get("/api/sources/videos").json()
        assert set(listed["backup"]) == {"front", "back", "left", "right"}
        assert any(v["path"] == "videos/backup/front.mp4" for v in listed["videos"])

        assert set(c.post("/api/sources/files", json={}).json()["started"]) == {"front", "back", "left", "right"}
        time.sleep(1.5)
        cams = c.get("/api/status").json()["cameras"]
        for cam in ("front", "back", "left", "right"):
            assert cams[cam]["status"] == "online" and cams[cam]["source"] == "file", cams[cam]
            assert cams[cam]["in_fps"] > 5, cams[cam]  # pictures arrive one by one, in real time
        assert c.get("/api/sources/files").json()["running"]["back"] == "videos/backup/back.mp4"

        assert c.delete("/api/sources/files?camera=front").json()["positions"] == ["front"]
        assert c.get("/api/status").json()["cameras"]["front"]["status"] == "offline"
        assert set(c.delete("/api/sources/files").json()["positions"]) == {"back", "left", "right"}


def test_only_videos_in_the_videos_folder_can_play():
    with TestClient(create_app(enable_detector=False)) as c:
        r = c.post("/api/sources/files", json={"front": "server/app/main.py"})
        assert r.status_code == 400 and r.json()["error"]["code"] == "BAD_PATH"
        r = c.post("/api/sources/files", json={"front": "../outside.mp4"})
        assert r.status_code == 400
        r = c.post("/api/sources/files", json={"front": "videos/backup/none.mp4"})
        assert r.status_code == 404
        r = c.post("/api/sources/files", json={"middle": "videos/backup/front.mp4"})
        assert r.json()["error"]["code"] == "BAD_POSITION"


def test_a_phone_replaces_the_backup_video_on_its_position():
    app = create_app(enable_detector=False)
    with TestClient(app) as c:
        c.post("/api/sources/files", json={"left": "videos/backup/left.mp4"})
        with c.websocket_connect("/ws/camera/left") as ws:
            ws.send_json({"type": "hello", "position": "left", "client": "test"})
            assert ws.receive_json()["type"] == "ack"
            cam = c.get("/api/status").json()["cameras"]["left"]
            assert cam["source"] == "phone"
            assert "left" not in c.get("/api/sources/files").json()["running"]


def test_welcome_has_no_processed_video_list():
    with TestClient(create_app(enable_detector=False)) as c, c.websocket_connect("/ws/viewer") as ws:
        w = ws.receive_json()
        assert w["type"] == "welcome" and "playlist" not in w
        assert w["settings"]["backup_on_start"] is True and "replay_uploads" not in w["settings"]
