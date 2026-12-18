from fastapi.testclient import TestClient

from app.main import create_app


def make_client():
    return TestClient(create_app(enable_detector=False))


def test_health():
    with make_client() as c:
        r = c.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model"] == "yolov8n.pt"
        assert body["detector"] == "disabled"


def test_unused_routes_are_gone():
    """2026-12-13: /api/meta and /api/database were removed (no app used them)."""
    with make_client() as c:
        assert c.get("/api/meta").status_code == 404
        assert c.get("/api/database").status_code == 404


def test_settings_defaults():
    with make_client() as c:
        s = c.get("/api/settings").json()
        assert s["det_fps"] == {"front": 20, "back": 10, "left": 8, "right": 8}
        assert s["alerts"]["vehicles"]["alert_at_m"] == 20
        assert s["alerts"]["people"]["alert_at_m"] == 6


def test_openapi_lists_routes():
    with make_client() as c:
        paths = c.get("/openapi.json").json()["paths"]
        assert "/api/health" in paths and "/api/sources/files" in paths and "/api/playlist" not in paths
        assert not any(p.startswith("/api/videos/jobs") or p.startswith("/api/processed") for p in paths)


def test_pages_are_not_cached_but_api_is_untouched():
    with make_client() as c:
        assert c.get("/camera/").headers.get("cache-control") == "no-cache"
        assert c.get("/camera/camera.js").headers.get("cache-control") == "no-cache"
        assert "cache-control" not in c.get("/api/health").headers



def test_health_and_stats_say_if_the_laptop_is_on_battery(monkeypatch):
    from types import SimpleNamespace

    import psutil
    from fastapi.testclient import TestClient

    from app.core import runtime as rtmod
    from app.main import create_app

    monkeypatch.setattr(psutil, "sensors_battery", lambda: SimpleNamespace(percent=86.4, power_plugged=False))
    assert rtmod.power_state() == {"on_battery": True, "battery_percent": 86}
    with TestClient(create_app(enable_detector=False)) as c:
        assert c.get("/api/health").json()["power"] == {"on_battery": True, "battery_percent": 86}
        assert c.get("/api/status").json()["power"]["on_battery"] is True
    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)  # a desktop: unknown
    assert rtmod.power_state() == {"on_battery": None, "battery_percent": None}
