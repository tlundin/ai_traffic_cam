"""Map image pixels to road metres using operator P1–P4 cross-road lines.

Each mark is a line across the carriageway at a known distance (metres).
A bbox bottom-centre is located by signed distance between consecutive lines
and linearly interpolated — no along-road polyline and no lateral gate.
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
        max_lateral_px: float = 160.0,  # unused; kept for call-site compat
        zone_pad_m: float = 1.5,
    ):
        self._path = Path(marks_path)
        self._zone_pad_m = float(zone_pad_m)
        self._full_w, self._full_h = FULL_W, FULL_H
        self._mtime: float | None = None
        self._check_t = 0.0
        # Each line: (a_xy, b_xy, meters, normal_xy)
        self._lines: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
        self._ready = False
        self.reload(force=True)

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def y_min(self) -> float:
        return float(self._lines[0][2]) if self._ready else 0.0

    @property
    def y_max(self) -> float:
        return float(self._lines[-1][2]) if self._ready else 0.0

    @property
    def plate_band(self) -> tuple[float, float]:
        """Near P1 only (closest to camera) — largest plates for OCR."""
        if not self._ready or len(self._lines) < 2:
            return (0.0, 0.0)
        p1 = float(self._lines[0][2])
        p2 = float(self._lines[1][2])
        # Keep a short near-P1 window so crops aren't taken out by P2.
        span = abs(p2 - p1)
        depth = max(2.0, min(3.0, 0.40 * span if span > 0 else 2.5))
        lo, hi = (p1, p1 + depth) if p2 >= p1 else (p1 - depth, p1)
        return (float(lo), float(hi))

    @property
    def speed_band(self) -> tuple[float, float]:
        if not self._ready:
            return (0.0, 0.0)
        span = self.y_max - self.y_min
        return (self.y_min + 0.10 * span, self.y_min + 0.90 * span)

    @property
    def near_speed_band(self) -> tuple[float, float]:
        """P1 → P2 (closest to camera) — prefer this for speed; far field is jittery."""
        if not self._ready or len(self._lines) < 2:
            return (0.0, 0.0)
        p1 = float(self._lines[0][2])
        p2 = float(self._lines[1][2])
        lo, hi = (p1, p2) if p2 >= p1 else (p2, p1)
        # Need enough depth for a usable Δt at residential speeds.
        if hi - lo < 4.0:
            hi = lo + 6.0
        return (float(lo), float(hi))

    @property
    def snapshot_target_y(self) -> float:
        """Grab the frame nearest P1 (closest to the camera)."""
        if not self._ready:
            return 0.0
        return float(self.y_min)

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

        raw = data.get("lines") or []
        self._legacy_points = False
        # Legacy point marks → short horizontal stubs (operator should re-calibrate).
        if not raw and data.get("points"):
            self._legacy_points = True
            raw = []
            for p in data["points"]:
                try:
                    x, y = float(p["x"]), float(p["y"])
                    m = float(p.get("meters", 0.0))
                except (KeyError, TypeError, ValueError):
                    continue
                raw.append({
                    "label": p.get("label"),
                    "meters": m,
                    "segment_m": p.get("segment_m"),
                    "a": [x - 80.0, y],
                    "b": [x + 80.0, y],
                })

        parsed: list[tuple[np.ndarray, np.ndarray, float]] = []
        cum = 0.0
        for i, line in enumerate(raw):
            try:
                a = np.array(line["a"], dtype=float)
                b = np.array(line["b"], dtype=float)
                if a.shape != (2,) or b.shape != (2,):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            if "meters" in line and line["meters"] is not None:
                try:
                    cum = float(line["meters"])
                except (TypeError, ValueError):
                    continue
            elif i == 0:
                cum = 0.0
            else:
                try:
                    cum += float(line.get("segment_m") or 0.0)
                except (TypeError, ValueError):
                    continue
            if float(np.linalg.norm(b - a)) < 1.0:
                continue
            parsed.append((a, b, float(cum)))

        if len(parsed) < 2:
            self._ready = False
            self._lines = []
            self._mtime = mtime
            return True

        # Orient each line normal toward increasing metres (next line / down-road).
        lines = []
        for i, (a, b, meters) in enumerate(parsed):
            ab = b - a
            n = np.array([-ab[1], ab[0]], dtype=float)
            n /= float(np.linalg.norm(n)) + 1e-9
            mid = 0.5 * (a + b)
            if i + 1 < len(parsed):
                toward = 0.5 * (parsed[i + 1][0] + parsed[i + 1][1])
            else:
                prev_mid = 0.5 * (parsed[i - 1][0] + parsed[i - 1][1])
                toward = mid + (mid - prev_mid)
            if float((toward - mid) @ n) < 0:
                n = -n
            lines.append((a, b, meters, n))

        self._lines = lines
        self._ready = True
        self._mtime = mtime
        return True

    def _scale(self, frame_w: int, frame_h: int) -> tuple[float, float]:
        return frame_w / float(self._full_w), frame_h / float(self._full_h)

    @staticmethod
    def _signed_dist(p: np.ndarray, a: np.ndarray, n: np.ndarray) -> float:
        return float((p - a) @ n)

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
                "lateral_px": 0.0,
                "in_zone": False,
            }

        sx, sy = self._scale(frame_w, frame_h)
        p = np.array([u / sx, v / sy], dtype=float)

        dists = [self._signed_dist(p, a, n) for a, _b, _m, n in self._lines]
        # Between consecutive lines when the point sits on opposite sides, or
        # both distances are small with opposite progress.
        best = None
        for i in range(len(self._lines) - 1):
            d0, d1 = dists[i], dists[i + 1]
            m0 = self._lines[i][2]
            m1 = self._lines[i + 1][2]
            # Past line i (d0 >= 0) and not yet past line i+1 (d1 <= 0) with
            # normals pointing down-road.
            if d0 >= -1e-3 and d1 <= 1e-3:
                denom = abs(d0) + abs(d1)
                t = 0.0 if denom < 1e-6 else abs(d0) / denom
                y_m = m0 + t * (m1 - m0)
                best = (y_m, i + 1, t, abs(d0), abs(d1))
                break

        if best is None:
            # Outside the bank: clamp for reporting; still in-zone within pad.
            pad = float(self._zone_pad_m)
            if dists[0] < 0:
                y_m = self.y_min
                line, frac = 1, 0.0
                # Approximate metres before P1 from pixel gap P1→P2.
                gap_px = abs(dists[1] - dists[0]) if len(dists) > 1 else 0.0
                span_m = abs(self._lines[1][2] - self._lines[0][2]) if len(self._lines) > 1 else 0.0
                m_before = (
                    (abs(dists[0]) / gap_px) * span_m if gap_px > 1e-3 and span_m > 0 else 1e9
                )
                in_zone = m_before <= pad
            else:
                y_m = self.y_max
                line, frac = len(self._lines) - 1, 1.0
                i0, i1 = len(self._lines) - 2, len(self._lines) - 1
                gap_px = abs(dists[i1] - dists[i0]) if i0 >= 0 else 0.0
                span_m = abs(self._lines[i1][2] - self._lines[i0][2]) if i0 >= 0 else 0.0
                # Past last line: dists[i1] > 0 along down-road normal.
                m_after = (
                    (abs(dists[i1]) / gap_px) * span_m if gap_px > 1e-3 and span_m > 0 else 1e9
                )
                in_zone = m_after <= pad
            return {
                "y_m": round(float(y_m), 2),
                "pos": round(float(y_m), 2),
                "line": int(line),
                "frac": round(float(frac), 3),
                "lateral_px": 0.0,
                "in_zone": bool(in_zone),
            }

        y_m, line, frac, _d0, _d1 = best
        in_zone = (
            self.y_min - self._zone_pad_m <= y_m <= self.y_max + self._zone_pad_m
        )
        return {
            "y_m": round(float(y_m), 2),
            "pos": round(float(y_m), 2),
            "line": int(line),
            "frac": round(float(frac), 3),
            "lateral_px": 0.0,
            "in_zone": bool(in_zone),
        }
