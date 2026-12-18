"""WebSocket protocol v1 (docs/protocol.md is the contract).

Binary headers are little-endian. Camera index: 0 front, 1 left, 2 right, 3 back.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

PROTOCOL_VERSION = 1
SERVER_VERSION = "0.1.0"

MSG_FRAME = 1

POSITIONS = ("front", "left", "right", "back")
POSITION_INDEX = {p: i for i, p in enumerate(POSITIONS)}

# Classes reported to clients (phase 1: people and vehicles; phase 3 part 1: traffic lights
# and stop signs, which the COCO model already knows).
CLASSES = ("person", "car", "bus", "truck", "motorcycle", "bicycle", "traffic light", "stop sign",
           "road sign", "pothole", "speed breaker", "rickshaw")  # the last four come from our own model
# (rickshaw: added 2026-12-09 for the Pakistani frames; found once road_objects.pt is retrained with it)
# COCO ids for the classes above.
COCO_IDS = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7, "traffic light": 9, "stop sign": 11}
VEHICLE_CLASSES = frozenset({"car", "bus", "truck", "motorcycle", "bicycle", "rickshaw"})
# Which row of "Detection & alerts" (object_settings) a class belongs to.
CLASS_GROUP = {"person": "people", "traffic light": "traffic_lights", "stop sign": "traffic_signs",
               "road sign": "traffic_signs", "pothole": "potholes", "speed breaker": "speed_breakers"}


def group_of(cls: str) -> str:
    """The Detection and alerts row of a class (car -> vehicles)."""
    return "vehicles" if cls in VEHICLE_CLASSES else CLASS_GROUP.get(cls, "people")

# Camera -> server frame header: version u8, msg_type u8, seq u32, capture_ts f64, reserved u16
CAMERA_HEADER = struct.Struct("<BBIdH")
CAMERA_HEADER_SIZE = CAMERA_HEADER.size  # 16
# Server -> viewer frame header: version u8, msg_type u8, camera u8, reserved u8,
# seq u32, capture_ts f64, server_ts f64
VIEWER_HEADER = struct.Struct("<BBBBIdd")
VIEWER_HEADER_SIZE = VIEWER_HEADER.size  # 24

assert CAMERA_HEADER_SIZE == 16
assert VIEWER_HEADER_SIZE == 24


class ProtocolError(ValueError):
    """A binary frame that does not follow the protocol."""
    pass


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """A phone picture after its 16-byte header was read."""
    seq: int
    capture_ts_ms: float
    jpeg: bytes


def pack_camera_frame(seq: int, capture_ts_ms: float, jpeg: bytes) -> bytes:
    """Build a phone picture message (header + JPEG); used by tests and the protocol fixtures."""
    return CAMERA_HEADER.pack(PROTOCOL_VERSION, MSG_FRAME, seq & 0xFFFFFFFF, capture_ts_ms, 0) + jpeg


def unpack_camera_frame(data: bytes) -> CameraFrame:
    """Read a phone picture message (header + JPEG)."""
    if len(data) < CAMERA_HEADER_SIZE:
        raise ProtocolError("frame shorter than header")
    version, msg_type, seq, ts, _ = CAMERA_HEADER.unpack_from(data, 0)
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported version {version}")
    if msg_type != MSG_FRAME:
        raise ProtocolError(f"unknown msg_type {msg_type}")
    return CameraFrame(seq=seq, capture_ts_ms=ts, jpeg=bytes(data[CAMERA_HEADER_SIZE:]))


def pack_viewer_frame(position: str, seq: int, capture_ts_ms: float, server_ts_ms: float, jpeg: bytes) -> bytes:
    """Build the picture message sent to the apps (camera, numbers, times + the same JPEG)."""
    return (
        VIEWER_HEADER.pack(
            PROTOCOL_VERSION, MSG_FRAME, POSITION_INDEX[position], 0, seq & 0xFFFFFFFF, capture_ts_ms, server_ts_ms
        )
        + jpeg
    )


def unpack_viewer_frame(data: bytes) -> tuple[str, int, float, float, bytes]:
    """Read a picture message sent to the apps (tests)."""
    if len(data) < VIEWER_HEADER_SIZE:
        raise ProtocolError("frame shorter than header")
    version, msg_type, cam, _, seq, cts, sts = VIEWER_HEADER.unpack_from(data, 0)
    if version != PROTOCOL_VERSION or msg_type != MSG_FRAME:
        raise ProtocolError("bad viewer frame header")
    return POSITIONS[cam], seq, cts, sts, bytes(data[VIEWER_HEADER_SIZE:])


# ---- JSON message builders -------------------------------------------------

def msg_ack(position: str, session_id: str, server_time_ms: float) -> dict:
    """The answer to a phone's hello."""
    return {"type": "ack", "position": position, "session_id": session_id, "server_time_ms": server_time_ms}


def msg_config(fps: int, jpeg_quality: float, width: int, height: int) -> dict:
    """The picture size, speed and quality a phone should send."""
    return {"type": "config", "fps": fps, "jpeg_quality": jpeg_quality, "width": width, "height": height}


def msg_replaced() -> dict:
    """Tells an old phone that another one took its position."""
    return {"type": "replaced", "reason": "another node took this position"}


def msg_error(code: str, message: str) -> dict:
    """An error message for a phone (e.g. a wrong position)."""
    return {"type": "error", "code": code, "message": message}


def msg_camera_status(position: str, status: str) -> dict:
    """Tells the apps a camera came online or went offline."""
    return {"type": "camera_status", "position": position, "status": status}
