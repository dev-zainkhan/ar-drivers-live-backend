"""server.bat helper: links and what each camera is (no server needed)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("server_helper", Path(__file__).parents[1] / "tools" / "server_helper.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def test_links_show_every_page_on_the_laptop_and_the_wifi(capsys, monkeypatch):
    monkeypatch.setattr(helper, "wifi_ip", lambda: "192.168.1.5")
    helper.links()
    out = capsys.readouterr().out
    for path in ("", "/camera", "/camera/live.html", "/docs"):
        assert f"http://localhost:8000{path}\n" in out and f"http://192.168.1.5:8000{path}\n" in out
    assert "In the phone apps type: 192.168.1.5:8000" in out


def test_cameras_in_plain_words():
    status = {"cameras": {"front": {"status": "online", "source": "phone"},
                          "back": {"status": "online", "source": "file", "video_name": "back.mp4"},
                          "left": {"status": "offline", "source": None}, "right": {"status": "online", "source": "file"}}}
    lines = helper.camera_lines(status)
    assert lines == ["front: phone (live)", " back: backup video back.mp4", " left: offline (no phone, no video)",
                     "right: backup video"]
