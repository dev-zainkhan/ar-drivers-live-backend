"""Helper for run_server.bat: prints the addresses to type, then says which camera sends pictures (phone or backup video).

    python server/tools/server_helper.py links      the addresses (this laptop and the Wi-Fi)
    python server/tools/server_helper.py announce   waits for the server, prints them again and the cameras
    .venv/Scripts/python server/tools/server_helper.py save-team-settings
                                                   this laptop's settings -> server/team_settings.json

links and announce use only the standard library: they run before the server is up and do not load torch.
"""

from __future__ import annotations

import json
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = 8000
BASE = f"http://localhost:{PORT}"
CAMERAS = ("front", "back", "left", "right")


def wifi_ip() -> str | None:
    """The laptop's address on the network (the one with the default route). Sends nothing."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def links() -> None:
    """Print the addresses to type on phones and in the apps."""
    ip = wifi_ip()
    far = f"http://{ip}:{PORT}" if ip else None
    line = "  " + "=" * 66
    print()
    print(line)
    print("  DRIVING ASSISTANT SERVER")
    print(line)
    for title, path in (("Server (type this in the apps)", ""),
                        ("Backup videos as live cameras (choose, start, stop)", "/camera"),
                        ("A phone as a live camera", "/camera/live.html"),
                        ("API page", "/docs")):
        print(f"  {title}")
        print(f"    This laptop : http://localhost:{PORT}{path}")
        print(f"    Same Wi-Fi  : {far}{path}" if far else "    Same Wi-Fi  : not connected to a network")
        print()
    print(f"  In the phone apps type: {ip}:{PORT}" if ip else f"  In the apps on this laptop type: localhost:{PORT}")
    print("  Stop: close this window or press Ctrl+C")
    print(line)
    print()


def _get(path: str) -> dict:
    """GET a JSON route of the local server."""
    with urllib.request.urlopen(BASE + path, timeout=3) as r:
        return json.load(r)


def camera_lines(status: dict) -> list[str]:
    """GET /api/status in plain words, one line per camera: phone, backup video or offline."""
    out = []
    for cam in CAMERAS:
        c = status.get("cameras", {}).get(cam) or {}
        if c.get("status") != "online":
            what = "offline (no phone, no video)"
        elif c.get("source") == "file":
            what = f"backup video {c.get('video_name') or ''}".rstrip()
        else:
            what = "phone (live)"
        out.append(f"{cam:>5}: {what}")
    return out


def announce(timeout_s: float = 240) -> int:
    """Wait until the detector is ready, print the addresses again and what each camera is."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            if _get("/api/health").get("detector") in ("ready", "disabled"):
                break
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(2)
    else:
        print("[server] did not get ready; read the messages above")
        return 1
    links()
    time.sleep(1)  # the backup videos start right after the detector
    try:
        status = _get("/api/status")
    except (urllib.error.URLError, OSError, ValueError):
        return 0
    print("  Cameras (a phone on a position replaces its backup video; change them on /camera):")
    for line in camera_lines(status):
        print(f"    {line}")
    print()
    return 0


def save_team_settings() -> int:
    """Write this laptop's settings to server/team_settings.json (commit it, and every laptop gets them)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.storage.db import Database

    print("written", Database().export_team_settings())
    return 0


def main(argv: list[str]) -> int:
    """Command line: links, announce or save-team-settings."""
    if argv[:1] == ["links"]:
        links()
        return 0
    if argv[:1] == ["announce"]:
        return announce()
    if argv[:1] == ["save-team-settings"]:
        return save_team_settings()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
