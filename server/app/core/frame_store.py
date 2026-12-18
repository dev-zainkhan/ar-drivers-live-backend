"""One slot per camera: the newest frame wins, older ones are dropped (never queued)."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from app.core.protocol import POSITIONS


@dataclass(slots=True)
class StoredFrame:
    """A camera picture as the phone sent it (JPEG) with its numbers and times."""
    seq: int
    capture_ts_ms: float
    server_ts_ms: float
    jpeg: bytes


class FrameStore:
    """One slot per camera holding only the newest picture (never a queue: old pictures are dropped)."""
    def __init__(self) -> None:
        """Empty slots for the four cameras."""
        self._lock = threading.Lock()
        self._slots: dict[str, StoredFrame | None] = {p: None for p in POSITIONS}
        self._version: dict[str, int] = {p: 0 for p in POSITIONS}  # bumps on every put

    def put(self, position: str, frame: StoredFrame) -> None:
        """Replace a camera's picture with a newer one."""
        with self._lock:
            self._slots[position] = frame
            self._version[position] += 1

    def get(self, position: str) -> tuple[StoredFrame | None, int]:
        """The newest picture of a camera and its version (to know if it was already checked)."""
        with self._lock:
            return self._slots[position], self._version[position]

    def clear(self, position: str) -> None:
        """Empty a camera's slot when it goes offline."""
        with self._lock:
            self._slots[position] = None
