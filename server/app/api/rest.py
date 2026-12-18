"""REST API: /api/* (docs/protocol.md section 2)."""
from __future__ import annotations

from typing import Any

from datetime import datetime

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.config import INCIDENTS_DIR, REPO_DIR, VIDEOS_DIR
from app.models.schemas import Settings
from app.core import protocol
from app.core.protocol import POSITIONS

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

router = APIRouter(prefix="/api")


def _rt(request: Request):
    """The shared Runtime (cameras, models, database) of the app that got this request."""
    return request.app.state.runtime


@router.get("/health")
def health(request: Request) -> dict:
    """GET /api/health: is the server up, is the GPU used, is the detector ready, is the laptop on battery. Every app's start screen calls it before connecting."""
    rt = _rt(request)
    return {
        "status": "ok",
        "device": rt.device_name(),
        "model": rt.settings.model,
        "detector": rt.detector_state(),
        "protocol": protocol.PROTOCOL_VERSION,
        "power": rt._power(),  # added 2026-12-10, optional: laptop on battery = slow detection
    }


@router.get("/status")
def status(request: Request) -> dict:
    """GET /api/status: each camera online or offline with its pictures per second, checks per second and delay (System status, phone camera page)."""
    return _rt(request).status_json()


@router.get("/settings")
def get_settings(request: Request) -> dict:
    """GET /api/settings: every setting as one JSON object (the apps load it when they open)."""
    return _rt(request).settings.model_dump()


# Values that belong to the laptop setup, not to the app screens.
NOT_EDITABLE = {"model", "device"}


def deep_merge(base: dict, patch: dict) -> dict:
    """Merge a partial settings change into the full settings, nested objects included."""
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _bad(code: str, message: str, status: int = 400) -> HTTPException:
    """An API error in the one shape every app understands: {"error": {"code", "message"}}."""
    return HTTPException(status, detail={"code": code, "message": message})


@router.patch("/settings")
def patch_settings(request: Request, body: dict[str, Any]) -> dict:
    """Change some settings, e.g. {"volume": 0.6} or {"alerts": {"people": {"alert_at_m": 8}}}.
    The new values are checked, saved in the database and sent to every connected app."""
    rt = _rt(request)
    unknown = sorted(set(body) - set(Settings.model_fields))
    if unknown:
        raise _bad("UNKNOWN_SETTING", f"unknown settings: {unknown}")
    locked = sorted(set(body) & NOT_EDITABLE)
    if locked:
        raise _bad("NOT_EDITABLE", f"these settings can't be changed from the app: {locked}")
    from app.storage.db import ADVANCED_UI

    for name, value in body.items():
        if name in ADVANCED_UI and isinstance(value, (int, float)) and not isinstance(value, bool):
            lo, hi = ADVANCED_UI[name][2], ADVANCED_UI[name][3]
            if not lo <= value <= hi:
                raise _bad("INVALID_SETTING", f"{name} must be between {lo} and {hi}")
    current = rt.settings.model_dump()
    for name, a in (body.get("alerts") or {}).items():
        if name not in current["alerts"]:
            raise _bad("UNKNOWN_OBJECT", f"unknown object: {name}")
    try:
        new = Settings.model_validate(deep_merge(current, body))
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(x) for x in first.get("loc", ()))
        raise _bad("INVALID_SETTING", f"{where}: {first.get('msg')}".strip(": "))
    rt.db.save_settings(new)
    rt.apply_settings(new)
    return rt.settings.model_dump()


@router.post("/calibrate/distance")
def calibrate_distance(request: Request, body: dict[str, Any]) -> dict:
    """Distance calibration: {"camera": "front", "real_distance_m": 10, "track_id": 7 (optional),
    "apply": true}. Put a car (or a person) at a measured distance in front of the camera, then call
    this: the server works out the camera's view angle (hfov_deg) that makes it read that distance.
    With "apply" it is saved and used at once. Do it at 5, 10 and 20 m and keep the middle value."""
    rt = _rt(request)
    cam = body.get("camera", "front")
    if cam not in POSITIONS:
        raise _bad("BAD_POSITION", "camera must be front, back, left or right")
    dist = body.get("real_distance_m")
    if isinstance(dist, bool) or not isinstance(dist, (int, float)) or not 1 <= dist <= 100:
        raise _bad("BAD_DISTANCE", "real_distance_m must be a number from 1 to 100")
    tid = body.get("track_id")
    if tid is not None and (isinstance(tid, bool) or not isinstance(tid, int)):
        raise _bad("BAD_TRACK", "track_id must be a number from an overlay")
    try:
        result = rt.calibrate_distance(cam, float(dist), tid)
    except ValueError as e:
        raise _bad("NOTHING_TO_MEASURE", str(e), 409)
    from app.storage.db import ADVANCED_UI

    lo, hi = ADVANCED_UI["hfov_deg"][2], ADVANCED_UI["hfov_deg"][3]
    result["ok"] = lo <= result["hfov_deg"] <= hi
    if not result["ok"]:
        result["message"] = f"{result['hfov_deg']} degrees is outside {lo} to {hi}: check the distance and that the whole object is in view"
    result["applied"] = False
    if body.get("apply") and result["ok"]:
        new = Settings.model_validate({**rt.settings.model_dump(), "hfov_deg": result["hfov_deg"]})
        rt.db.save_settings(new)
        rt.apply_settings(new)
        result["applied"] = True
    return result


@router.post("/settings/alerts/reset")
def reset_alerts(request: Request) -> dict:
    """'Reset to recommended' on the Detection and alerts screen (slide 35)."""
    rt = _rt(request)
    rt.db.reset_alerts()
    rt.apply_settings(rt.db.load_settings(base=rt.settings))
    return rt.settings.model_dump()


@router.get("/settings/advanced")
def advanced_settings(request: Request, all: bool = False) -> list[dict]:
    """GET /api/settings/advanced: the options of the Advanced settings screen (a few plain ones,
    SIMPLE_UI) with value, default, range, unit, group and description. ?all=true lists every
    fine-tuning number instead (for the team; no app screen shows them)."""
    from app.storage.db import ADVANCED, ADVANCED_UI, SIMPLE_UI

    s = _rt(request).settings
    d = Settings()
    out = []
    names = ADVANCED_UI if all else SIMPLE_UI
    for name in names:
        group, title, lo, hi, step = ADVANCED_UI[name]
        unit, desc = ADVANCED[name]
        if not all:
            group, title, desc = SIMPLE_UI[name]
        out.append({"name": name, "group": group, "title": title, "value": getattr(s, name), "default": getattr(d, name),
                    "min": lo, "max": hi, "step": step, "unit": unit, "description": desc})
    return out


@router.post("/settings/advanced/reset")
def reset_advanced(request: Request) -> dict:
    """Put every fine-tuning number back to its default."""
    from app.storage.db import ADVANCED_UI

    rt = _rt(request)
    d = Settings()
    new = rt.settings.model_copy(update={name: getattr(d, name) for name in ADVANCED_UI})
    rt.db.save_settings(new)
    rt.apply_settings(new)
    return rt.settings.model_dump()


# ---------------- saved incidents (slides 45-47) ----------------
@router.get("/incidents")
def list_incidents(request: Request, limit: int = 100) -> dict:
    """GET /api/incidents: saved incidents, newest first, and how many there are (Saved incidents screen)."""
    db = _rt(request).db
    items = db.list_incidents(limit=max(1, min(limit, 1000)))
    return {"count": db.count_incidents(), "incidents": [i.model_dump(mode="json") for i in items]}


@router.post("/incidents", status_code=202)
async def save_incident(request: Request, body: dict[str, Any] | None = None) -> dict:
    """Save the last record_seconds of every camera as an incident (slide 45), e.g. when the
    driver holds the screen. The videos are written in the background; `incident_detected` is
    sent at once and an `incident` message when it is ready. async on purpose: the snapshot of
    the buffers must be taken on the event loop, where add() changes them."""
    cause = (body or {}).get("cause", "saved_by_driver")
    if cause not in ("sudden_brake", "hard_jolt", "saved_by_driver"):
        raise _bad("INVALID_CAUSE", "cause must be sudden_brake, hard_jolt or saved_by_driver")
    rec = _rt(request).recorder
    if not rec.save(cause):
        raise _bad("NOT_SAVED", rec.refused, 409)
    return {"saving": True, "cause": cause}


@router.get("/incidents/{incident_id}")
def get_incident(request: Request, incident_id: int) -> dict:
    """GET /api/incidents/{id}: one incident with its four videos and the warnings before it (playback screen)."""
    inc = _rt(request).db.get_incident(incident_id)
    if inc is None:
        raise _bad("NOT_FOUND", f"incident {incident_id} not found", 404)
    return inc.model_dump(mode="json")


@router.delete("/incidents/{incident_id}", status_code=204)
def delete_incident(request: Request, incident_id: int) -> Response:
    """DELETE /api/incidents/{id}: remove an incident with its videos and warnings."""
    if not _rt(request).db.delete_incident(incident_id, files_root=INCIDENTS_DIR):
        raise _bad("NOT_FOUND", f"incident {incident_id} not found", 404)
    return Response(status_code=204)


def _incident_file(request: Request, incident_id: int, rel: str | None):
    """Send one file of an incident's folder, never a file outside it."""
    if not rel:
        raise _bad("NOT_FOUND", "file not found", 404)
    path = (INCIDENTS_DIR / rel).resolve()
    if INCIDENTS_DIR.resolve() not in path.parents or not path.is_file():
        raise _bad("NOT_FOUND", "file not found", 404)
    return FileResponse(path)


@router.get("/incidents/{incident_id}/video/{camera}")
def incident_video(request: Request, incident_id: int, camera: str):
    """One camera's video of an incident (slide 47 plays all four together)."""
    inc = _rt(request).db.get_incident(incident_id)
    if inc is None:
        raise _bad("NOT_FOUND", f"incident {incident_id} not found", 404)
    return _incident_file(request, incident_id, inc.videos.get(camera))


@router.get("/incidents/{incident_id}/picture")
def incident_picture(request: Request, incident_id: int):
    """Front camera picture shown in the incident list (slide 46)."""
    inc = _rt(request).db.get_incident(incident_id)
    if inc is None:
        raise _bad("NOT_FOUND", f"incident {incident_id} not found", 404)
    return _incident_file(request, incident_id, inc.front_picture)


# ---------------- backup mode: video files as live cameras (app/sources/file_source.py) ----------------
UPLOADS_DIR = VIDEOS_DIR / "uploads"
UPLOAD_MAX_MB = 500


@router.get("/sources/videos")
def list_videos() -> dict:
    """GET /api/sources/videos: every video in the videos/ folder (backup videos and uploads), and
    the backup video of each camera."""
    from app.sources.file_source import backup_videos, list_videos as videos

    return {"folder": VIDEOS_DIR.relative_to(REPO_DIR).as_posix(), "videos": videos(), "backup": backup_videos()}


@router.get("/sources/files")
def file_sources_status(request: Request) -> dict:
    """GET /api/sources/files: which video plays as which camera now."""
    fs = _rt(request).file_sources
    return {"running": {pos: src.path.relative_to(REPO_DIR).as_posix() if src.path.is_relative_to(REPO_DIR) else src.path.name
                        for pos, (src, _) in (fs.sources.items() if fs else [])}}


@router.post("/sources/files")
async def start_file_sources(request: Request, body: dict[str, str]) -> dict:
    """POST /api/sources/files {"front": "videos/backup/front.mp4", ...}: play videos as live cameras,
    frame by frame in real time, through the same path as a phone. {} = every camera's backup video."""
    from app.sources.file_source import backup_videos

    rt = _rt(request)
    bad = [k for k in body if k not in POSITIONS]
    if bad:
        raise _bad("BAD_POSITION", f"unknown cameras: {bad}")
    mapping = body or backup_videos()
    if not mapping:
        raise _bad("EMPTY", "no videos given and no backup videos in videos/backup/")
    for path in mapping.values():
        if not isinstance(path, str) or not path:
            raise _bad("BAD_PATH", "give a video path from the videos folder")
        full = (REPO_DIR / path).resolve()
        if not full.is_relative_to(VIDEOS_DIR.resolve()) or full.suffix.lower() not in VIDEO_EXTS:
            raise _bad("BAD_PATH", f"not a video in the videos folder: {path}")
    try:
        started = await rt.file_sources.start(mapping)
    except FileNotFoundError as e:
        raise _bad("NOT_FOUND", str(e), 404)
    return {"started": started}


@router.delete("/sources/files")
def stop_file_sources(request: Request, camera: str | None = None) -> dict:
    """DELETE /api/sources/files[?camera=front]: stop one camera's video, or all of them."""
    fs = _rt(request).file_sources
    if camera is not None:
        if camera not in POSITIONS:
            raise _bad("BAD_POSITION", "camera must be front, back, left or right")
        playing = camera in fs.sources
        fs.stop(camera)
        return {"stopped": True, "positions": [camera] if playing else []}
    return {"stopped": True, "positions": fs.stop_all()}


def _safe_video_name(name: str, camera: str | None = None) -> str:
    """A safe file name for an uploaded video: letters, digits, dot, dash and underscore only.
    With a camera it goes after the time: 2026-12-13_140909_back_clip.mp4 ."""
    base = "".join(c if c.isalnum() or c in "._-" else "_" for c in (name or "").strip())[-60:].lstrip(".")
    suffix = "." + base.rsplit(".", 1)[-1].lower() if "." in base else ""
    if suffix not in VIDEO_EXTS:
        raise _bad("BAD_VIDEO", f"not a video file (use one of {', '.join(sorted(VIDEO_EXTS))})")
    return f"{datetime.now():%Y-%m-%d_%H%M%S}_{camera + '_' if camera else ''}{base}"


@router.put("/videos/upload", status_code=201)
async def upload_video(request: Request, name: str, camera: str | None = None) -> dict:
    """The raw video file is the request body (no form encoding). Saved in videos/uploads/; play it
    as a live camera with POST /api/sources/files. `camera`: which camera filmed it (in the name)."""
    import anyio

    if camera is not None and camera not in POSITIONS:
        raise _bad("BAD_POSITION", "camera must be front, back, left or right")
    limit = UPLOAD_MAX_MB * 1e6
    target = UPLOADS_DIR / _safe_video_name(name, camera)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    size = 0
    try:
        async with await anyio.open_file(tmp, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise _bad("TOO_BIG", f"the video is bigger than {limit / 1e6:.0f} MB", 413)
                await f.write(chunk)
        if size == 0:
            raise _bad("EMPTY", "no video data was sent")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": target.relative_to(REPO_DIR).as_posix(), "name": target.name, "size_mb": round(size / 1e6, 1),
            "camera": camera}
