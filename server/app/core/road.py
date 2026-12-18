"""Automatic road area (drivable area) for the front and back cameras.

TwinLiteNet (app/vision/twinlite.py, MIT) looks at a 640x360 picture and marks every pixel
of road the car could drive on, plus lane lines. We clean that mask a little and use it to:
- decide which vehicles are on the road (only those get boxes and warnings),
- send the road outline to the apps, which draw it as a light green area, and
- (front camera, 2026-12-10) find the lane lines for the lane change check (app/core/lanes.py).

The model runs in the inference thread only, a few times per second (the road changes
slowly), never on the event loop. Without the model (no weights, CPU too slow, or the
setting off) the hand-drawn Lane setup area is used instead, as before.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.config import WEIGHTS_DIR

log = logging.getLogger("da.road")

MODEL_W, MODEL_H = 640, 360  # TwinLiteNet's input size, the same as the phones send
GRID_W, GRID_H = 160, 90  # the mask is kept at this size for quick look-ups
LANE_W, LANE_H = 320, 180  # lane lines are thin: kept at half size (a pixel is lane if any of its 2x2 was)
ROAD_WEIGHTS = "twinlitenet.pth"


@dataclass
class RoadMask:
    """Where the road is in one camera's picture (a small boolean grid), when it was made,
    and its outline as polygons in 0..1 picture coordinates (for drawing)."""

    grid: np.ndarray  # bool, GRID_H x GRID_W
    t: float  # time.time() when the picture was taken
    polygons: list[list[list[float]]] = field(default_factory=list)
    lanes: np.ndarray | None = None  # bool, LANE_H x LANE_W: painted lane lines (for app/core/lanes.py)

    def contains(self, x: float, y: float, side: float, below: float) -> bool:
        """Is the point (x, y) on the road? A vehicle's bottom-centre covers the road under
        itself, so we look in a small window around it: `side` to the left and right and
        `below` under it (fractions of the picture)."""
        gx0 = int(np.clip((x - side) * GRID_W, 0, GRID_W - 1))
        gx1 = int(np.clip((x + side) * GRID_W, 0, GRID_W - 1))
        gy0 = int(np.clip((y - 0.01) * GRID_H, 0, GRID_H - 1))
        gy1 = int(np.clip((y + below) * GRID_H, 0, GRID_H - 1))
        return bool(self.grid[gy0 : gy1 + 1, gx0 : gx1 + 1].any())

    def fresh(self, now: float, max_age_s: float) -> bool:
        """Is this road result recent enough to use?"""
        return now - self.t <= max_age_s

    @property
    def area(self) -> float:
        """Share of the picture that is road (0..1)."""
        return float(self.grid.mean())


def clean_mask(raw: np.ndarray, min_area: float) -> np.ndarray:
    """Fill small holes (cars standing on the road leave gaps), drop tiny specks, and return
    the mask at GRID size."""
    m = raw.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    total = m.shape[0] * m.shape[1]
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area * total:
            keep[labels == i] = 1
    # A car standing in the middle of the road leaves a hole in the road: fill every hole
    # that is closed in by road on all sides.
    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(keep, contours, -1, 1, thickness=cv2.FILLED)
    return cv2.resize(keep, (GRID_W, GRID_H), interpolation=cv2.INTER_NEAREST).astype(bool)


def outline(grid: np.ndarray, max_points: int = 40) -> list[list[list[float]]]:
    """The road as simple polygons in 0..1 coordinates (largest first, at most 3)."""
    contours, _ = cv2.findContours(grid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
    polys = []
    for c in contours:
        if cv2.contourArea(c) < 4:
            continue
        eps = 0.004 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        while len(approx) > max_points:
            eps *= 1.5
            approx = cv2.approxPolyDP(c, eps, True)
        pts = [[round(float(p[0][0]) / (GRID_W - 1), 3), round(float(p[0][1]) / (GRID_H - 1), 3)] for p in approx]
        if len(pts) >= 3:
            polys.append(pts)
    return polys


class RoadSegmenter:
    """Loads TwinLiteNet once and turns a BGR picture into a RoadMask."""

    def __init__(self, device: str) -> None:
        """Load TwinLiteNet on the GPU (or CPU)."""
        import torch

        from app.vision.twinlite import TwinLiteNet

        path = WEIGHTS_DIR / ROAD_WEIGHTS
        if not path.exists():
            raise FileNotFoundError(f"road model weights not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}  # saved from DataParallel
        model = TwinLiteNet()
        model.load_state_dict(state)
        self.device = device
        self.model = model.to(device).eval()
        self.torch = torch
        self.last_ms = 0.0
        log.info("road model loaded on %s", device)

    def predict(self, img_bgr: np.ndarray, t: float | None = None, min_area: float = 0.01) -> RoadMask:
        """Find the drivable road in one picture."""
        torch = self.torch
        t0 = time.perf_counter()
        img = cv2.resize(img_bgr, (MODEL_W, MODEL_H)) if img_bgr.shape[:2] != (MODEL_H, MODEL_W) else img_bgr
        x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).unsqueeze(0)
        x = x.to(self.device).float() / 255.0
        with torch.inference_mode():
            drivable, lane_out = self.model(x)
        raw = drivable.argmax(1)[0].to("cpu").numpy().astype(bool)
        lanes = lane_out.argmax(1)[0].to("cpu").numpy().astype(bool)
        lanes = lanes.reshape(LANE_H, MODEL_H // LANE_H, LANE_W, MODEL_W // LANE_W).any(axis=(1, 3))
        grid = clean_mask(raw, min_area)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return RoadMask(grid=grid, t=time.time() if t is None else t, polygons=outline(grid), lanes=lanes)

    def warmup(self) -> None:
        """Run the model once on a black picture so the first real one is not slow."""
        self.predict(np.zeros((MODEL_H, MODEL_W, 3), dtype=np.uint8))
