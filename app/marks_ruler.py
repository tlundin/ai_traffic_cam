"""Map image pixels to road metres using operator P1–P4 calibration marks.

Marks live in operator_marks.json (full-res 2560×1920 coords). Consecutive
points form a polyline; cumulative `meters` (or `segment_m` hops) define the
world distance along that chain. A bbox bottom-centre is projected to the
nearest point on the polyline and read off as metres.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

FULL_W, FULL_H = 2560, 1920


class MarksRuler:
    def __init__(
        self,
        marks_path: str | Path,
        max_lateral_px: float = 160.0,
        zone_pad_m: float = 1.5,
    ):
        self._path = Path(marks_path)
        self._max_lat_px = float(max_lateral_px)
        self._zone_pad_m = float(zone_pad_m)
        self._full_w, self._full_h = FULL_W, FULL_H
        self._mtime: float | None = None
        self._check_t = 0.0
        self._pts = np.zeros((0, 2), dtype=float)
        self._y_m = np.zeros((0,), dtype=float)
        self._seg_lens = np.zeros((0,), dtype=float)
        self._cum = np.zeros((1,), dtype=float)
        self._ready = False
        self.reload(force=True)

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def y_min(self) -> float:
        return float(self._y_m[0]) if self._ready else 0.0

    @property
    def y_max(self) -> float:
        return float(self._y_m[-1]) if self._ready else 0.0

    @property
    def plate_band(self) -> tuple[float, float]:
        """Middle half of the P1→P4 chain (OCR sweet spot)."""
        if not self._ready:
            return (0.0, 0.0)
        span = self.y_max - self.y_min
        return (self.y_min + 0.25 * span, self.y_min + 0.75 * span)

    @property
    def speed_band(self) -> tuple[float, float]:
        """Slightly wider mid band for speed regression."""
        if not self._ready:
            return (0.0, 0.0)
        span = self.y_max - self.y_min
        return (self.y_min + 0.10 * span, self.y_min + 0.90 * span)

    @property
    def snapshot_target_y(self) -> float:
        if not self._ready:
            return 0.0
        return 0.5 * (self.y_min + self.y_max)

    def reload(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and now - self._check_t < 0.5:
            return False
        self._check_t = now
        if not self._path.exists():
            self._ready = False
            self._mtime = None
            return False
        mtime = self._path.stat().st_mtime
        if not force and mtime == self._mtime:
            return False
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        frame = data.get("frame_size") or [FULL_W, FULL_H]
        self._full_w, self._full_h = int(frame[0]), int(frame[1])

        pts_raw = data.get("points") or []
        pts: list[tuple[float, float, float]] = []
        cum = 0.0
        for i, p in enumerate(pts_raw):
            try:
                x = float(p["x"])
                y = float(p["y"])
            except (KeyError, TypeError, ValueError):
                continue
            if "meters" in p and p["meters"] is not None:
                try:
                    cum = float(p["meters"])
                except (TypeError, ValueError):
                    continue
            elif i == 0:
                cum = 0.0
            else:
                try:
                    cum += float(p.get("segment_m") or 0.0)
                except (TypeError, ValueError):
                    continue
            pts.append((x, y, cum))

        if len(pts) < 2:
            self._ready = False
            self._mtime = mtime
            return True

        self._pts = np.array([[p[0], p[1]] for p in pts], dtype=float)
        self._y_m = np.array([p[2] for p in pts], dtype=float)
        seg_lens = [
            float(np.linalg.norm(self._pts[i + 1] - self._pts[i]))
            for i in range(len(self._pts) - 1)
        ]
        self._seg_lens = np.array(seg_lens, dtype=float)
        self._cum = np.concatenate([[0.0], np.cumsum(self._seg_lens)])
        self._ready = True
        self._mtime = mtime
        return True

    def _scale(self, frame_w: int, frame_h: int) -> tuple[float, float]:
        return frame_w / float(self._full_w), frame_h / float(self._full_h)

    def _project(self, u: float, v: float) -> tuple[float, float, float, float]:
        """Return (y_m, arc_px, lateral_px, seg_t)."""
        best = None
        for i in range(len(self._pts) - 1):
            a = self._pts[i]
            b = self._pts[i + 1]
            ab = b - a
            len2 = float(ab @ ab)
            if len2 < 1e-6:
                continue
            t = float(np.clip(((np.array([u, v]) - a) @ ab) / len2, 0.0, 1.0))
            foot = a + t * ab
            lat = float(np.linalg.norm(np.array([u, v]) - foot))
            arc = float(self._cum[i] + t * self._seg_lens[i])
            y0, y1 = float(self._y_m[i]), float(self._y_m[i + 1])
            y_m = y0 + t * (y1 - y0)
            if best is None or lat < best[0]:
                best = (lat, y_m, arc, float(i + t))
        if best is None:
            return 0.0, 0.0, 1e9, 0.0
        lat, y_m, arc, seg = best
        return y_m, arc, lat, seg

    def locate(
        self,
        u: float,
        v: float,
        frame_w: int,
        frame_h: int,
    ) -> dict:
        self.reload()
        if not self._ready:
            return {
                "y_m": None,
                "pos": None,
                "line": 0,
                "frac": 0.0,
                "lateral_px": 1e9,
                "in_zone": False,
            }

        sx, sy = self._scale(frame_w, frame_h)
        u_s = u / sx
        v_s = v / sy
        y_m, _arc, lat_px, seg_t = self._project(u_s, v_s)
        seg_i = int(np.clip(np.floor(seg_t), 0, len(self._pts) - 2))
        frac = float(seg_t - seg_i)
        line = seg_i + 1
        in_zone = (
            self.y_min - self._zone_pad_m <= y_m <= self.y_max + self._zone_pad_m
            and lat_px <= self._max_lat_px
        )
        return {
            "y_m": round(float(y_m), 2),
            "pos": round(float(y_m), 2),
            "line": int(line),
            "frac": round(frac, 3),
            "lateral_px": round(float(lat_px), 1),
            "in_zone": bool(in_zone),
        }
