"""Map image pixels to road metres using the 4 centre-line paint stripes.

Each stripe is 4 m paint + 2 m gap (6 m module). Waypoints along the
centre-line polyline (stripe near/far ends) anchor pixel arc-length to
metres. A bbox bottom-centre is projected to the nearest point on that
polyline and read off as metres and as 'line.fraction' notation
(e.g. 3.46 = line 3, 46% along that 4 m mark = 13.84 m).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Waypoint:
    u: float
    v: float
    y_m: float


class StripeRuler:
    def __init__(self, calibration_path: str):
        with open(calibration_path) as f:
            calib = json.load(f)

        self._full_w, self._full_h = calib.get("frame_size", [2560, 1920])
        self._zone = calib.get("zone_y_m", [0.0, 24.0])
        self._max_lat_px = float(calib.get("max_lateral_px", 120))

        waypoints: list[_Waypoint] = []
        for stripe in calib["stripes"]:
            y0, y1 = stripe["y_m"]
            nu, nv = stripe["near"]
            fu, fv = stripe["far"]
            waypoints.append(_Waypoint(float(nu), float(nv), float(y0)))
            waypoints.append(_Waypoint(float(fu), float(fv), float(y1)))
        # Stripes are listed 1..4 along the road; keep that order (do not re-sort).

        self._pts = np.array([[w.u, w.v] for w in waypoints], dtype=float)
        self._y_m = np.array([w.y_m for w in waypoints], dtype=float)

        seg_lens = []
        for i in range(len(self._pts) - 1):
            seg_lens.append(float(np.linalg.norm(self._pts[i + 1] - self._pts[i])))
        self._seg_lens = np.array(seg_lens, dtype=float)
        self._cum = np.concatenate([[0.0], np.cumsum(self._seg_lens)])

    def _scale(self, frame_w: int, frame_h: int) -> tuple[float, float]:
        return frame_w / float(self._full_w), frame_h / float(self._full_h)

    def _project(self, u: float, v: float) -> tuple[float, float, float, float]:
        """Return (y_m, arc_px, lateral_px, seg_index)."""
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
            y0, y1 = self._y_m[i], self._y_m[i + 1]
            y_m = y0 + t * (y1 - y0)
            if best is None or lat < best[0]:
                best = (lat, y_m, arc, float(i + t))

        if best is None:
            return 0.0, 0.0, 1e9, 0.0
        lat, y_m, arc, seg = best
        return y_m, arc, lat, seg

    @staticmethod
    def notation(y_m: float) -> tuple[float, int, float]:
        """Return (display 3.46, line_no, fraction 0..1) for paint segments."""
        segments = [(0.0, 4.0, 1), (6.0, 10.0, 2), (12.0, 16.0, 3), (18.0, 22.0, 4)]
        for a, b, line in segments:
            if a <= y_m <= b:
                frac = (y_m - a) / (b - a)
                return line + frac, line, frac
        if y_m < 0:
            return y_m / 4.0, 0, max(0.0, y_m / 4.0)
        if y_m > 22:
            return 4.0 + (y_m - 22.0) / 4.0, 4, min(1.0, (y_m - 18.0) / 4.0)
        # in a 2 m gap between stripes
        gaps = [(4.0, 6.0, 1, 2), (10.0, 12.0, 2, 3), (16.0, 18.0, 3, 4)]
        for a, b, l0, l1 in gaps:
            if a < y_m < b:
                frac = (y_m - a) / (b - a)
                display = l0 + frac  # e.g. 1.5 in gap between line 1 and 2
                return display, l0, frac
        return y_m / 4.0, 1, 0.0

    def locate(
        self,
        u: float,
        v: float,
        frame_w: int,
        frame_h: int,
    ) -> dict:
        sx, sy = self._scale(frame_w, frame_h)
        u_s = u / sx
        v_s = v / sy
        y_m, arc_px, lat_px, _ = self._project(u_s, v_s)
        display, line, frac = self.notation(y_m)
        in_zone = (
            self._zone[0] - 1.0 <= y_m <= self._zone[1] + 2.0
            and lat_px <= self._max_lat_px
        )
        return {
            "y_m": round(float(y_m), 2),
            "pos": round(float(display), 2),
            "line": int(line),
            "frac": round(float(frac), 3),
            "lateral_px": round(float(lat_px), 1),
            "in_zone": bool(in_zone),
        }
