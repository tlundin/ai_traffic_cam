"""Per-track speed from operator P1–P4 marks.

Pixel bottom-centre → metres along the P1–P4 chain, then:

    mph = |Δmetres| / Δseconds × 2.2369363

No blending, EMA, or direction scales.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

from app.marks_ruler import MarksRuler

MPS_TO_MPH = 2.2369363

# Need at least this much time between the two samples used for Δm/Δt.
MIN_DT_S = 0.25
# Keep recent samples for this long.
WINDOW_S = 1.0
STALE_S = 3.0
MAX_MPH = 140.0
# Drop a new point if the step from the previous exceeds this (~90 mph).
# Far-away bbox jitter otherwise poisons the 1s window (e.g. 5 m in 0.05 s).
MAX_STEP_MPS = 40.0


class SpeedEstimator:
    def __init__(
        self,
        marks_path: str,
        calib_path: str | None = None,
        max_lateral_px: float = 160.0,
    ):
        lat = max_lateral_px
        if calib_path and Path(calib_path).exists():
            with open(calib_path) as f:
                calib = json.load(f)
            lat = float(calib.get("max_lateral_px", lat))

        self._ruler = MarksRuler(marks_path, max_lateral_px=lat)
        # Per track: deque of (t, y_m)
        self._tracks: dict[int, deque] = {}
        self._last_seen: dict[int, float] = {}

    @property
    def ready(self) -> bool:
        self._ruler.reload()
        return self._ruler.ready

    @property
    def plate_band(self) -> tuple[float, float]:
        self._ruler.reload()
        return self._ruler.plate_band

    @property
    def snapshot_target_y(self) -> float:
        self._ruler.reload()
        return self._ruler.snapshot_target_y

    @property
    def zone_bounds(self) -> tuple[float, float]:
        """Calibrated along-road range (P1..P4 metres)."""
        self._ruler.reload()
        return self._ruler.y_min, self._ruler.y_max

    @property
    def near_speed_band(self) -> tuple[float, float]:
        """P1→P2 band preferred for speed (less far-field jitter)."""
        self._ruler.reload()
        return self._ruler.near_speed_band

    def update(
        self,
        track_id: int,
        u: float,
        v: float,
        frame_w: int,
        frame_h: int,
        box_h: float | None = None,
        cls: str = "car",
        t: float | None = None,
    ) -> dict:
        now = t if t is not None else time.time()
        self._last_seen[track_id] = now
        self._evict(now)

        loc = self._ruler.locate(u, v, frame_w, frame_h)
        obs = {
            "mph": None,
            "y_m": loc["y_m"],
            "pos": loc["pos"],
            "line": loc["line"],
            "frac": loc["frac"],
            "lateral_px": loc["lateral_px"],
            "in_zone": loc["in_zone"],
            "vy_sign": 0,
        }
        if not loc["in_zone"] or loc["y_m"] is None:
            self._tracks.pop(track_id, None)
            return obs

        y_m = float(loc["y_m"])
        hist = self._tracks.setdefault(track_id, deque())
        if hist:
            t_prev, y_prev = hist[-1]
            dt_step = now - t_prev
            if dt_step > 1e-4 and abs(y_m - y_prev) / dt_step > MAX_STEP_MPS:
                # Impossible step — restart history on the new lock.
                hist.clear()
        hist.append((now, y_m))
        while hist and now - hist[0][0] > WINDOW_S:
            hist.popleft()

        if len(hist) < 2:
            return obs

        t0, y0 = hist[0]
        t1, y1 = hist[-1]
        dt = t1 - t0
        if dt < MIN_DT_S:
            return obs

        dy = y1 - y0
        obs["vy_sign"] = 1 if dy > 0 else (-1 if dy < 0 else 0)
        mph = abs(dy) / dt * MPS_TO_MPH
        if mph < 1.0 or mph > MAX_MPH:
            return obs

        obs["mph"] = float(mph)
        return obs

    def _evict(self, now: float) -> None:
        dead = [tid for tid, seen in self._last_seen.items() if now - seen > STALE_S]
        for tid in dead:
            self._tracks.pop(tid, None)
            self._last_seen.pop(tid, None)
