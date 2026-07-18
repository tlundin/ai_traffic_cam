"""Per-vehicle registration log.

Collects each tracked vehicle's transit: timestamps, class, direction,
road-plane samples and speed profile, plus one snapshot image (the frame
where the vehicle was nearest the middle of the calibrated zone, which is
the best view for matching against e.g. a speed-gun reading).

Snapshots are annotated with the YOLO bottom-centre pixel and the estimated
road-plane (X, Y) so a human can compare true distance against the estimate.

Finished transits are appended to a daily JSONL file and kept in a small
in-memory ring for the /vehicles endpoint.
"""

import json
import logging
import statistics
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

END_AFTER_S = 3.0        # track considered finished if unseen this long
MIN_SAMPLES = 3          # ignore blips with fewer positioned samples
SNAPSHOT_TARGET_Y = 11.0  # metres; middle of stripe ruler zone
KEEP_SUMMARIES = 200
SNAP_MARKER = (0, 200, 255)
SNAP_TEXT = (255, 255, 255)


def _best_speed_mph(speeds: list[float]) -> float | None:
    """Representative pass speed without being dominated by the slow tail."""
    if not speeds:
        return None
    ranked = sorted(float(s) for s in speeds)
    start = max(0, int(len(ranked) * 0.7) - 1)
    return statistics.median(ranked[start:])


def _annotate_distance_snap(
    jpeg: bytes,
    px: tuple[float, float],
    snap: dict,
    src_size: tuple[int, int],
) -> bytes:
    """Burn pixel bottom-centre + stripe-ruler position onto the snapshot."""
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jpeg

    h, w = img.shape[:2]
    src_w, src_h = src_size
    sx = w / float(src_w) if src_w else 1.0
    sy = h / float(src_h) if src_h else 1.0
    u = int(round(px[0] * sx))
    v = int(round(px[1] * sy))

    cv2.drawMarker(img, (u, v), SNAP_MARKER, cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)
    cv2.circle(img, (u, v), 8, SNAP_MARKER, 2, cv2.LINE_AA)

    lines = [
        f"px=({px[0]:.0f},{px[1]:.0f})",
        f"pos @{snap.get('pos', '?')}  ({snap.get('y_m', '?')} m)",
        f"line {snap.get('line', '?')}  {int((snap.get('frac') or 0) * 100)}% in",
    ]
    y0 = max(28, v - 90)
    for i, text in enumerate(lines):
        y = y0 + i * 22
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (8, y - th - 4), (12 + tw, y + bl + 4), (0, 0, 0), -1)
        cv2.putText(
            img, text, (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, SNAP_TEXT, 1, cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else jpeg


class VehicleLog:
    def __init__(
        self,
        log_dir: str,
        snapshot_target_fn: Callable[[], float] | None = None,
        on_finalize: Callable[[dict], None] | None = None,
    ):
        self._dir = Path(log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._active: dict[int, dict] = {}
        self._summaries: deque[dict] = deque(maxlen=KEEP_SUMMARIES)
        self._lock = threading.Lock()
        self._snapshot_target_fn = snapshot_target_fn
        self._on_finalize = on_finalize

    def update(self, tracks: list[dict], jpeg: bytes | None, now: float | None = None) -> None:
        """Call once per processed frame with detector tracks and the
        annotated frame encoded as JPEG."""
        now = now if now is not None else time.time()
        for tr in tracks:
            tid = tr["id"]
            if tid is None:
                continue
            rec = self._active.get(tid)
            if rec is None:
                rec = self._active[tid] = {
                    "track_id": tid,
                    "cls": tr["cls"],
                    "t_first": now,
                    "samples": [],
                    "snap": None,
                    "snap_dist": 1e9,
                    "snap_meta": None,
                }
            rec["t_last"] = now
            obs = tr.get("obs")
            if obs is not None and obs["in_zone"]:
                rec["samples"].append(
                    (round(now, 2), obs["pos"], obs["y_m"],
                     round(obs["mph"], 1) if obs["mph"] is not None else None)
                )
                if jpeg is not None and tr.get("px") is not None:
                    target_y = (
                        self._snapshot_target_fn()
                        if self._snapshot_target_fn is not None
                        else SNAPSHOT_TARGET_Y
                    )
                    dist = abs(obs["y_m"] - float(target_y))
                    if dist < rec["snap_dist"]:
                        px = tr["px"]
                        fw, fh = tr.get("frame_size") or (0, 0)
                        rec["snap"] = jpeg
                        rec["snap_dist"] = dist
                        rec["snap_meta"] = {
                            "px": [round(float(px[0]), 1), round(float(px[1]), 1)],
                            "pos": obs["pos"],
                            "y_m": obs["y_m"],
                            "line": obs["line"],
                            "frac": obs["frac"],
                            "src_size": [int(fw), int(fh)],
                        }

        for tid in [t for t, r in self._active.items() if now - r["t_last"] > END_AFTER_S]:
            self._finalize(self._active.pop(tid))

    def _finalize(self, rec: dict) -> None:
        samples = rec["samples"]
        if len(samples) < MIN_SAMPLES:
            return
        speeds = [s[3] for s in samples if s[3] is not None]
        best_speed = _best_speed_mph(speeds)
        ys = [s[2] for s in samples]
        direction = "receding" if ys[-1] > ys[0] else "approaching"

        ts = datetime.fromtimestamp(rec["t_first"]).astimezone()
        snap_name = None
        snap_meta = rec.get("snap_meta")
        if rec["snap"] is not None:
            snap_name = f"veh_{ts:%Y%m%d_%H%M%S}_id{rec['track_id']}.jpg"
            jpeg = rec["snap"]
            if snap_meta is not None:
                jpeg = _annotate_distance_snap(
                    jpeg,
                    tuple(snap_meta["px"]),
                    snap_meta,
                    tuple(snap_meta["src_size"]),
                )
            (self._dir / snap_name).write_bytes(jpeg)

        summary = {
            "track_id": rec["track_id"],
            "cls": rec["cls"],
            "time": ts.isoformat(timespec="seconds"),
            "t_first": round(rec["t_first"], 2),
            "t_last": round(rec["t_last"], 2),
            "direction": direction,
            "y_range_m": [min(ys), max(ys)],
            "n_samples": len(samples),
            "speed_mph_best": round(best_speed, 1) if best_speed is not None else None,
            "speed_mph_median": round(statistics.median(speeds), 1) if speeds else None,
            "speed_mph_min": round(min(speeds), 1) if speeds else None,
            "speed_mph_max": round(max(speeds), 1) if speeds else None,
            "snap_px": snap_meta["px"] if snap_meta else None,
            "snap_pos": snap_meta.get("pos") if snap_meta else None,
            "snap_y_m": snap_meta.get("y_m") if snap_meta else None,
            "snapshot": snap_name,
        }
        record = dict(summary, samples=samples)

        day_file = self._dir / f"vehicles-{ts:%Y%m%d}.jsonl"
        try:
            with day_file.open("a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            log.exception("failed to write vehicle log")
        with self._lock:
            self._summaries.append(summary)
        log.info(
            "vehicle logged: #%s %s %s best=%s median=%s mph (%d samples)",
            rec["track_id"], rec["cls"], direction,
            summary["speed_mph_best"],
            summary["speed_mph_median"], len(samples),
        )
        if self._on_finalize is not None:
            try:
                self._on_finalize(summary)
            except Exception:
                log.exception("on_finalize failed")

    def summaries(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self._summaries)[-limit:][::-1]

    def _speed_mph(self, vehicle: dict) -> float | None:
        s = vehicle.get("speed_mph_best")
        if s is None:
            s = vehicle.get("speed_mph_median")
        return float(s) if s is not None else None

    def today_stats(self) -> dict:
        """Aggregate stats for the current local calendar day."""
        now = datetime.now().astimezone()
        date_raw = now.strftime("%Y%m%d")
        vehicles = self.day_vehicles(date_raw) or []

        speeds = [self._speed_mph(v) for v in vehicles]
        measured = [s for s in speeds if s is not None]

        by_direction: dict[str, int] = {}
        by_class: dict[str, int] = {}
        for v in vehicles:
            by_direction[v.get("direction", "unknown")] = (
                by_direction.get(v.get("direction", "unknown"), 0) + 1
            )
            by_class[v.get("cls", "unknown")] = by_class.get(v.get("cls", "unknown"), 0) + 1

        with self._lock:
            active = len(self._active)

        latest = vehicles[0] if vehicles else None
        return {
            "date": now.strftime("%Y-%m-%d"),
            "total": len(vehicles),
            "active_tracks": active,
            "with_speed": len(measured),
            "no_speed": len(vehicles) - len(measured),
            "speed": {
                "up_to_35": sum(1 for s in measured if s <= 35),
                "over_35": sum(1 for s in measured if s > 35),
                "over_40": sum(1 for s in measured if s > 40),
                "over_50": sum(1 for s in measured if s > 50),
            },
            "direction": by_direction,
            "by_class": dict(sorted(by_class.items(), key=lambda kv: -kv[1])),
            "latest": latest,
            "updated": now.isoformat(timespec="seconds"),
        }

    def list_days(self) -> list[dict]:
        """Return [{date, count}, ...] newest first, from on-disk JSONL files."""
        days = []
        for path in sorted(self._dir.glob("vehicles-*.jsonl"), reverse=True):
            date = path.stem.removeprefix("vehicles-")
            if len(date) != 8 or not date.isdigit():
                continue
            try:
                with path.open() as f:
                    count = sum(1 for line in f if line.strip())
            except OSError:
                continue
            days.append({
                "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
                "date_raw": date,
                "count": count,
            })
        return days

    def day_vehicles(self, date_raw: str) -> list[dict] | None:
        """Load vehicle summaries for YYYYMMDD (no samples). None if no file."""
        if len(date_raw) != 8 or not date_raw.isdigit():
            return None
        path = self._dir / f"vehicles-{date_raw}.jsonl"
        if not path.exists():
            return None
        vehicles = []
        try:
            with path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    rec.pop("samples", None)
                    vehicles.append(rec)
        except (OSError, json.JSONDecodeError):
            log.exception("failed to read vehicle log for %s", date_raw)
            return None
        vehicles.reverse()  # newest first
        return vehicles

    def snapshot_path(self, name: str) -> Path | None:
        # Only serve files this module created (defence against path tricks)
        if not name.startswith("veh_") or "/" in name or "\\" in name or ".." in name:
            return None
        p = self._dir / name
        return p if p.exists() else None

    def thumbnail_path(self, name: str, max_w: int = 240) -> Path | None:
        """Return a cached JPEG thumbnail path, creating it on first request."""
        src = self.snapshot_path(name)
        if src is None:
            return None
        thumb_dir = self._dir / "thumbs"
        thumb_dir.mkdir(exist_ok=True)
        thumb = thumb_dir / f"{max_w}_{name}"
        if thumb.exists() and thumb.stat().st_mtime >= src.stat().st_mtime:
            return thumb
        try:
            import cv2
            img = cv2.imread(str(src))
            if img is None:
                return None
            h, w = img.shape[:2]
            if w > max_w:
                img = cv2.resize(img, (max_w, int(h * max_w / w)))
            cv2.imwrite(str(thumb), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            return thumb
        except Exception:
            log.exception("thumbnail failed for %s", name)
            return None
