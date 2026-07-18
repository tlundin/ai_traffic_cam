"""Per-track speed from operator P1–P4 marks (d metres / dt)."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from app.marks_ruler import MarksRuler

MPS_TO_MPH = 2.2369363

MIN_SAMPLES = 4
MIN_SPAN_S = 0.45
WINDOW_S = 2.0
RECENT_WINDOW_S = 0.5
STALE_S = 3.0
MIN_MOVE_M = 0.3
MIN_RECENT_MOVE_M = 0.15
MAX_MPH = 140.0


class SpeedEstimator:
    def __init__(
        self,
        marks_path: str,
        calib_path: str | None = None,
        max_lateral_px: float = 160.0,
    ):
        lat = max_lateral_px
        speed_scale = 1.0
        approaching_scale = 0.82
        if calib_path and Path(calib_path).exists():
            with open(calib_path) as f:
                calib = json.load(f)
            lat = float(calib.get("max_lateral_px", lat))
            speed_scale = float(calib.get("speed_scale", speed_scale))
            approaching_scale = float(calib.get("approaching_scale", approaching_scale))

        self._ruler = MarksRuler(marks_path, max_lateral_px=lat)
        self._speed_scale = speed_scale
        self._approaching_scale = approaching_scale

        self._tracks: dict[int, deque] = {}
        self._last_seen: dict[int, float] = {}
        self._smoothed: dict[int, float] = {}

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

    def _speed_y_band(self) -> tuple[float, float]:
        self._ruler.reload()
        return self._ruler.speed_band

    def _fit_vy(self, points: list[tuple[float, float, float]]) -> float:
        ts = np.array([p[0] for p in points], dtype=float)
        ys = np.array([p[2] for p in points], dtype=float)
        ts = ts - ts[0]
        A = np.vstack([ts, np.ones_like(ts)]).T
        return float(np.linalg.lstsq(A, ys, rcond=None)[0][0])

    def _speed_points(self, hist: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        y0, y1 = self._speed_y_band()
        return [h for h in hist if y0 <= h[2] <= y1]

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
            self._smoothed.pop(track_id, None)
            return obs

        y_m = float(loc["y_m"])
        hist = self._tracks.setdefault(track_id, deque())
        hist.append((now, u, y_m))
        while hist and now - hist[0][0] > WINDOW_S:
            hist.popleft()

        if len(hist) < MIN_SAMPLES or hist[-1][0] - hist[0][0] < MIN_SPAN_S:
            return obs

        speed_pts = self._speed_points(list(hist))
        if len(speed_pts) < MIN_SAMPLES:
            return obs
        if speed_pts[-1][0] - speed_pts[0][0] < MIN_SPAN_S:
            return obs

        y_move = float(speed_pts[-1][2] - speed_pts[0][2])
        if abs(y_move) < MIN_MOVE_M:
            return obs

        recent = [h for h in speed_pts if now - h[0] <= RECENT_WINDOW_S]
        if len(recent) < max(3, MIN_SAMPLES // 2):
            return obs
        recent_move = float(recent[-1][2] - recent[0][2])
        if abs(recent_move) < MIN_RECENT_MOVE_M:
            self._smoothed.pop(track_id, None)
            return obs

        vy_full = self._fit_vy(speed_pts)
        vy_recent = self._fit_vy(recent)
        vy = 0.55 * vy_full + 0.45 * vy_recent
        obs["vy_sign"] = 1 if vy > 0 else -1

        mph = abs(float(vy)) * MPS_TO_MPH * self._speed_scale
        if vy < 0:
            mph *= self._approaching_scale
        if mph > MAX_MPH:
            return obs

        prev = self._smoothed.get(track_id)
        mph_s = mph if prev is None else 0.35 * prev + 0.65 * mph
        self._smoothed[track_id] = mph_s
        obs["mph"] = float(mph_s)
        return obs

    def _evict(self, now: float) -> None:
        dead = [tid for tid, seen in self._last_seen.items() if now - seen > STALE_S]
        for tid in dead:
            self._tracks.pop(tid, None)
            self._smoothed.pop(tid, None)
            self._last_seen.pop(tid, None)
