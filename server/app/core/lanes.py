"""Lane change check (2026-12-10): is our car moving into the left or right lane?

The road model (TwinLiteNet, app/core/road.py) also marks the painted lane lines in the front
picture. Near the bottom of the picture we find the nearest line left and right of our car's
own middle (the middle of the front Lane setup area) and measure where the car sits between
them: offset 0 = in the middle, -0.5 = on the left line, +0.5 = on the right line.

The phone is rarely mounted exactly in the middle of the car, so we do not compare with 0 but
with the car's usual offset (a slow average, the "baseline"). Moving into a lane is:
  - drifting: the offset stays at least lane_drift away from the baseline for lane_drift_s, or
  - crossing: the offset jumps by more than lane_jump between two readings, from near one line
    to near the other (the line passed under the car's middle: the old left line is now the right one).
Readings whose lane width does not fit the usual width are ignored: at junctions one line moves
away while the other stays, which looked like a lane change (3 false alarms on one dashcam video).
The runtime then looks at that side's camera and the back camera (Runtime.lane_side_busy) and
warns "Car on left, stay in lane" or says "Moving into left lane, left is clear".

Pure Python + numpy, runs in the inference thread with the road model (a few times a second).
Every number is a setting. Where the road has no painted lines nothing is said.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from app.models.schemas import Settings


def lane_edges(lanes: np.ndarray, ref_x: float, s: Settings) -> tuple[float | None, float | None]:
    """The nearest lane line left and right of ref_x (0..1), as x in 0..1, measured in the rows
    lane_band_top..lane_band_bottom (median over the rows). None when a side has no line in at
    least lane_min_rows rows."""
    h, w = lanes.shape
    ref = ref_x * (w - 1)
    y0 = int(s.lane_band_top * (h - 1))
    y1 = int(s.lane_band_bottom * (h - 1))
    step = max(1, (y1 - y0) // 16)  # about 16 rows are enough
    ls, rs = [], []
    for y in range(y0, y1 + 1, step):
        xs = np.flatnonzero(lanes[y])
        if not len(xs):
            continue
        left = xs[xs < ref]
        right = xs[xs >= ref]
        if len(left):
            ls.append(left.max())
        if len(right):
            rs.append(right.min())
    lx = float(np.median(ls)) / (w - 1) if len(ls) >= s.lane_min_rows else None
    rx = float(np.median(rs)) / (w - 1) if len(rs) >= s.lane_min_rows else None
    if lx is not None and rx is not None and rx - lx < s.lane_min_width:
        return None, None  # two pieces of one line, or a road arrow: not a lane
    return lx, rx


class LaneWatcher:
    """Follows the car's place in its lane over time (front camera only). Call update() with every
    road model result; it says which lane the car is moving into, or None."""

    def __init__(self) -> None:
        """Start with nothing learned about the lane."""
        self.reset()

    def reset(self) -> None:
        """Forget everything (a new front camera)."""
        self.width: float | None = None  # lane width in the picture (0..1), averaged
        self.width_rejects = 0  # readings in a row whose width did not fit
        self.baseline: float | None = None  # the car's usual offset in its lane (the phone's mounting)
        self.samples = 0
        self._lost()

    def _lost(self) -> None:
        """No lines for a while: forget the moment, keep what belongs to the mounting (baseline, width)."""
        self.last_t: float | None = None  # last reading with a usable line
        self.last_raw_t: float | None = None  # last reading used for drifting
        self.last_cross: tuple[float, float] | None = None  # (time, offset) of the last reading for crossings
        self.recent: deque[float] = deque(maxlen=3)  # last offsets, for a median (one bad reading is ignored)
        self.drift_since: dict[str, float | None] = {"left": None, "right": None}
        self.crossed: tuple[str, float] | None = None  # (side, time) of the last line crossing

    def _offsets(self, lx: float | None, rx: float | None, ref: float, s: Settings) -> tuple[float | None, float | None]:
        """(offset from both lines, offset from one line). The one-line offset uses the remembered
        lane width; it is used for crossings (after a crossing often only one line shows), and
        for drifting only with lane_one_line."""
        if lx is not None and rx is not None:
            w = rx - lx
            if self.width is not None and abs(w - self.width) > s.lane_width_change * self.width:
                # The lane looks much wider or narrower than usual: the road widens at a junction or
                # one "line" is a kerb (seen 2026-12-10: one line moved away, the other stayed). In
                # a real lane change both lines move together and the width stays. Ignored, unless
                # it stays like that: then the road really changed.
                self.width_rejects += 1
                if self.width_rejects < s.lane_width_reset:
                    return None, None
                self.width = None
            self.width_rejects = 0
            self.width = w if self.width is None else self.width + (w - self.width) * s.lane_width_alpha
            return (ref - (lx + rx) / 2) / w, None
        if self.width is None:
            return None, None
        if lx is not None:  # only the left line: the right one is about one lane width further
            return None, (ref - (lx + self.width / 2)) / self.width
        if rx is not None:
            return None, (ref - (rx - self.width / 2)) / self.width
        return None, None

    def update(self, t: float, lx: float | None, rx: float | None, ref: float, s: Settings) -> str | None:
        """t: picture time (s); lx, rx: lane_edges(); ref: the car's middle (0..1).
        Returns "left" / "right" while the car moves into that lane, else None."""
        if self.last_t is not None and t - self.last_t > s.lane_lost_s:
            self._lost()  # no lines for a while
        both, one = self._offsets(lx, rx, ref, s)
        if both is not None and abs(both) > s.lane_max_offset:
            both = None
        if one is not None and abs(one) > s.lane_max_offset:
            one = None
        any_off = both if both is not None else one
        if any_off is None:
            return self._still_crossing(t, s)
        prev_t = self.last_t
        self.last_t = t
        # A crossing: the line passed under the car's middle (the left line became the right one).
        prev = self.last_cross
        self.last_cross = (t, any_off)
        if prev is not None and t - prev[0] <= s.lane_lost_s:
            jump = any_off - prev[1]
            # from near one line to near the other (not just one bad reading in the middle)
            if abs(jump) >= s.lane_jump and prev[1] * any_off < 0 and min(abs(prev[1]), abs(any_off)) >= s.lane_cross_edge:
                self.crossed = ("left" if jump > 0 else "right", t)
                self.recent.clear()  # the old readings belong to the old lane
                self.drift_since = {"left": None, "right": None}
        raw = both if both is not None else (one if s.lane_one_line else None)
        if raw is None:
            return self._still_crossing(t, s)
        if self.last_raw_t is not None and t - self.last_raw_t > s.lane_drift_s:
            # a gap without a usable reading: a drift must be seen again from the start
            self.recent.clear()
            self.drift_since = {"left": None, "right": None}
        self.last_raw_t = t
        self.recent.append(raw)
        off = float(np.median(self.recent))
        self.samples += 1
        if self.baseline is None:
            self.baseline = off
            return self._still_crossing(t, s)
        settling = self.crossed is not None and t - self.crossed[1] < s.lane_settle_s
        d = off - self.baseline
        # The baseline follows slowly, only while the car is in its usual place.
        if not settling and abs(d) < s.lane_drift / 2 and prev_t is not None:
            self.baseline += d * min(1.0, max(0.0, t - prev_t) / s.lane_baseline_s)
        crossing = self._still_crossing(t, s)
        if crossing is not None:
            return crossing
        if self.samples < s.lane_warmup or settling:
            # just started (the baseline is not known yet), or the car is still settling in its new
            # lane after a crossing (moving back to its usual place is not a lane change)
            self.drift_since = {"left": None, "right": None}
            return None
        for side, moving in (("left", d <= -s.lane_drift), ("right", d >= s.lane_drift)):
            if not moving:
                self.drift_since[side] = None
            elif self.drift_since[side] is None:
                self.drift_since[side] = t
        for side in ("left", "right"):
            since = self.drift_since[side]
            if since is not None and t - since >= s.lane_drift_s:
                return side
        return None

    def _still_crossing(self, t: float, s: Settings) -> str | None:
        """The side of a lane crossing that just happened, while it still counts."""
        if self.crossed is not None and t - self.crossed[1] <= s.lane_after_cross_s:
            return self.crossed[0]
        return None
