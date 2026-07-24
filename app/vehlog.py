"""Per-vehicle registration log.

Collects each tracked vehicle's transit: timestamps, class, direction,
road-plane samples and speed profile, plus one snapshot image (the frame
nearest P1 / the calibrated target).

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

log = logging.getLogger(__name__)

END_AFTER_S = 3.0        # track considered finished if unseen this long
MIN_SAMPLES = 3          # prefer this many in-zone samples for a solid speed
MIN_TRACK_S = 0.35       # still count YOLO tracks that last at least this long
SNAPSHOT_TARGET_Y = 0.0  # metres; prefer P1 (closest to camera)
KEEP_SUMMARIES = 200
MPS_TO_MPH = 2.2369363
MIN_PASS_DT_S = 0.35
# In-zone sample span must cover at least this fraction of total track time.
MIN_SAMPLE_COVERAGE = 0.40
# y within this distance of P1/P4 is treated as a ruler clamp (unreliable).
CLAMP_EDGE_TOL_M = 0.25
# Endpoint pass speed without any live window readings above this is discarded.
SUSPICIOUS_PASS_MPH = 50.0
# Prefer samples this close to the camera (metres from P1) when band unknown.
DEFAULT_NEAR_DEPTH_M = 6.0
MIN_NEAR_SAMPLES = 4
PUBLIC_STATS_CACHE_S = 5.0
OVERALL_STATS_CACHE_S = 30.0
HIST_BIN_MPH = 5
HIST_MAX_MPH = 100
# Days with traffic in fewer than this many distinct hours are marked thin.
THIN_DAY_HOURS = 6


def _loads_vehicle_summary(line: str) -> dict:
    """Parse a vehicle JSONL row without materialising the samples array."""
    # samples is last field: ..., "samples": [...]}
    for marker in (', "samples":', ',"samples":', ', "samples" :', ',"samples" :'):
        idx = line.rfind(marker)
        if idx >= 0:
            line = line[:idx] + "}"
            break
    rec = json.loads(line)
    rec.pop("samples", None)
    return rec


def _median_speed_mph(speeds: list[float]) -> float | None:
    """Median of instantaneous windowed readings (often inflated by far-field jitter)."""
    if not speeds:
        return None
    return statistics.median(float(s) for s in speeds)


def _normalize_sample(sample) -> tuple:
    """Accept legacy 5-field samples; use first four fields."""
    if len(sample) >= 4:
        return sample[0], sample[1], sample[2], sample[3]
    raise ValueError(f"bad sample length {len(sample)}")


def _pass_speed_mph(samples: list) -> float | None:
    """|Δy| / Δt over the sample span."""
    if len(samples) < 2:
        return None
    t0, _p0, y0, _m0 = _normalize_sample(samples[0])
    t1, _p1, y1, _m1 = _normalize_sample(samples[-1])
    dt = float(t1) - float(t0)
    if dt < MIN_PASS_DT_S:
        return None
    mph = abs(float(y1) - float(y0)) / dt * MPS_TO_MPH
    if mph < 1.0 or mph > 140.0:
        return None
    return mph


def _is_clamped_y(y: float, y_min: float, y_max: float) -> bool:
    y = float(y)
    return abs(y - y_min) <= CLAMP_EDGE_TOL_M or abs(y - y_max) <= CLAMP_EDGE_TOL_M


def _sample_y(sample) -> float:
    return float(_normalize_sample(sample)[2])


def _sample_window_mph(sample) -> float | None:
    mph = _normalize_sample(sample)[3]
    return float(mph) if mph is not None else None


def _trim_clamped_ends(samples: list, y_min: float, y_max: float) -> list:
    """Drop leading/trailing samples sitting on calibrated zone edges."""
    if len(samples) < 3:
        return samples
    start, end = 0, len(samples)
    while start < end and _is_clamped_y(_sample_y(samples[start]), y_min, y_max):
        start += 1
    while end > start and _is_clamped_y(_sample_y(samples[end - 1]), y_min, y_max):
        end -= 1
    trimmed = samples[start:end]
    return trimmed if len(trimmed) >= 2 else samples


def _sample_span_s(samples: list) -> float:
    if len(samples) < 2:
        return 0.0
    return float(_normalize_sample(samples[-1])[0]) - float(_normalize_sample(samples[0])[0])


def _near_band(
    y_bounds: tuple[float, float] | None,
    near_band: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if near_band is not None and near_band[1] > near_band[0]:
        return float(near_band[0]), float(near_band[1])
    if y_bounds is not None:
        lo = float(y_bounds[0])
        return lo, lo + DEFAULT_NEAR_DEPTH_M
    return None


def _filter_near_samples(samples: list, lo: float, hi: float) -> list:
    """Samples whose y sits in [lo, hi], then trim P1/P2 edge clamps."""
    in_band = [s for s in samples if lo - 1e-6 <= _sample_y(s) <= hi + 1e-6]
    if len(in_band) < 2:
        return in_band
    return _trim_clamped_ends(in_band, lo, hi)


def _best_speed_mph(
    samples: list,
    duration: float,
    window_speeds: list[float],
    y_bounds: tuple[float, float] | None,
    near_band: tuple[float, float] | None = None,
) -> tuple[float | None, str | None]:
    """Prefer near-camera (P1→P2) speed; fall back to whole-pass / window median."""
    band = _near_band(y_bounds, near_band)
    reject_reason: str | None = None

    # 1) Near-field Δy/Δt (most trustworthy when the car reaches P1–P2).
    if band is not None:
        near = _filter_near_samples(samples, band[0], band[1])
        if len(near) >= MIN_NEAR_SAMPLES:
            near_mph = _pass_speed_mph(near)
            if near_mph is not None:
                return near_mph, None
            near_windows = [
                m for s in near if (m := _sample_window_mph(s)) is not None
            ]
            near_median = _median_speed_mph(near_windows)
            if near_median is not None:
                return near_median, None

    # 2) Whole-pass with existing quality gates.
    pass_samples = samples
    if y_bounds is not None and len(samples) >= 3:
        pass_samples = _trim_clamped_ends(samples, y_bounds[0], y_bounds[1])

    span = _sample_span_s(pass_samples)
    coverage_ok = duration <= 0 or span / duration >= MIN_SAMPLE_COVERAGE

    pass_mph = _pass_speed_mph(pass_samples)

    if pass_mph is not None:
        if not coverage_ok:
            pass_mph = None
            reject_reason = "low_sample_coverage"
        elif not window_speeds and pass_mph > SUSPICIOUS_PASS_MPH:
            pass_mph = None
            reject_reason = "no_window_speed_high_pass"

    if pass_mph is not None:
        return pass_mph, None

    median = _median_speed_mph(window_speeds)
    if median is not None:
        return median, reject_reason

    return None, reject_reason


class VehicleLog:
    def __init__(
        self,
        log_dir: str,
        snapshot_target_fn: Callable[[], float] | None = None,
        zone_bounds_fn: Callable[[], tuple[float, float] | None] | None = None,
        near_band_fn: Callable[[], tuple[float, float] | None] | None = None,
        on_finalize: Callable[[dict], None] | None = None,
        plate_lookup_fn: Callable[[int, float, float], dict | None] | None = None,
    ):
        self._dir = Path(log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._active: dict[int, dict] = {}
        self._summaries: deque[dict] = deque(maxlen=KEEP_SUMMARIES)
        self._lock = threading.Lock()
        self._snapshot_target_fn = snapshot_target_fn
        self._zone_bounds_fn = zone_bounds_fn
        self._near_band_fn = near_band_fn
        self._on_finalize = on_finalize
        self._plate_lookup_fn = plate_lookup_fn
        self._over50_counts_cache: tuple[float, dict[str, int]] | None = None
        self._public_stats_cache: tuple[str, float, float, dict] | None = None
        self._overall_stats_cache: tuple[float, float, dict] | None = None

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
                    "n_seen": 0,
                }
            rec["t_last"] = now
            rec["n_seen"] = int(rec.get("n_seen") or 0) + 1
            obs = tr.get("obs")
            # Always keep a fallback frame so out-of-zone cars still get a thumb.
            if jpeg is not None and tr.get("px") is not None and rec["snap"] is None:
                px = tr["px"]
                fw, fh = tr.get("frame_size") or (0, 0)
                rec["snap"] = jpeg
                rec["snap_meta"] = {
                    "px": [round(float(px[0]), 1), round(float(px[1]), 1)],
                    "pos": (obs or {}).get("pos"),
                    "y_m": (obs or {}).get("y_m"),
                    "line": (obs or {}).get("line"),
                    "frac": (obs or {}).get("frac"),
                    "src_size": [int(fw), int(fh)],
                }
            if obs is not None and obs.get("in_zone"):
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
                    dist = abs(float(obs["y_m"]) - float(target_y))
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
        duration = float(rec["t_last"]) - float(rec["t_first"])
        n_seen = int(rec.get("n_seen") or 0)
        # Count every lasting YOLO track. Only drop brief detector flicker.
        if duration < MIN_TRACK_S and len(samples) < 1 and n_seen < 3:
            return

        speeds = [s[3] for s in samples if len(s) >= 4 and s[3] is not None]
        y_bounds = self._zone_bounds_fn() if self._zone_bounds_fn is not None else None
        near_band = self._near_band_fn() if self._near_band_fn is not None else None
        best_speed, speed_flag = _best_speed_mph(
            samples, duration, speeds, y_bounds, near_band=near_band
        )
        ys = [_sample_y(s) for s in samples]
        if len(ys) >= 2:
            direction = "receding" if ys[-1] > ys[0] else "approaching"
        else:
            direction = "unknown"

        ts = datetime.fromtimestamp(rec["t_first"]).astimezone()
        snap_name = None
        snap_meta = rec.get("snap_meta")
        if rec["snap"] is not None:
            snap_name = f"veh_{ts:%Y%m%d_%H%M%S}_id{rec['track_id']}.jpg"
            (self._dir / snap_name).write_bytes(rec["snap"])

        summary = {
            "track_id": rec["track_id"],
            "cls": rec["cls"],
            "time": ts.isoformat(timespec="seconds"),
            "t_first": round(rec["t_first"], 2),
            "t_last": round(rec["t_last"], 2),
            "direction": direction,
            "y_range_m": [min(ys), max(ys)] if ys else None,
            "n_samples": len(samples),
            "speed_mph_best": round(best_speed, 1) if best_speed is not None else None,
            "speed_mph_median": round(statistics.median(speeds), 1) if speeds else None,
            "speed_mph_min": round(min(speeds), 1) if speeds else None,
            "speed_mph_max": round(max(speeds), 1) if speeds else None,
            "speed_flag": speed_flag,
            "snap_px": snap_meta["px"] if snap_meta else None,
            "snap_pos": snap_meta.get("pos") if snap_meta else None,
            "snap_y_m": snap_meta.get("y_m") if snap_meta else None,
            "snapshot": snap_name,
        }
        if self._plate_lookup_fn is not None:
            try:
                plate_info = self._plate_lookup_fn(
                    int(rec["track_id"]),
                    float(rec["t_first"]),
                    float(rec["t_last"]),
                )
            except Exception:
                log.exception("plate lookup failed for #%s", rec["track_id"])
                plate_info = None
            if plate_info:
                summary["plate"] = plate_info.get("plate")
                if plate_info.get("mot_status") is not None:
                    summary["mot_status"] = plate_info.get("mot_status")
                if plate_info.get("snapshot"):
                    summary["plate_snapshot"] = plate_info.get("snapshot")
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
            "vehicle logged: #%s %s %s best=%s median=%s mph (%d samples, %.1fs%s)",
            rec["track_id"], rec["cls"], direction,
            summary["speed_mph_best"],
            summary["speed_mph_median"], len(samples), duration,
            f", flag={speed_flag}" if speed_flag else "",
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

    @staticmethod
    def _hour_of(vehicle: dict) -> int | None:
        raw = vehicle.get("time")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(str(raw)).hour
        except ValueError:
            return None

    def _speed_bands(self, measured: list[float]) -> dict[str, int]:
        return {
            "up_to_35": sum(1 for s in measured if s <= 35),
            "over_35": sum(1 for s in measured if s > 35),
            "over_40": sum(1 for s in measured if s > 40),
            "over_50": sum(1 for s in measured if s > 50),
        }

    def hourly_stats(self, date_raw: str) -> list[dict]:
        """Per-hour aggregates for YYYYMMDD (no vehicle identifiers)."""
        return self._hourly_from_vehicles(self.day_vehicles(date_raw) or [])

    def _hourly_from_vehicles(self, vehicles: list[dict]) -> list[dict]:
        buckets: dict[int, dict] = {}
        for v in vehicles:
            hour = self._hour_of(v)
            if hour is None:
                continue
            b = buckets.get(hour)
            if b is None:
                b = {
                    "hour": hour,
                    "label": f"{hour:02d}:00–{(hour + 1) % 24:02d}:00",
                    "total": 0,
                    "with_speed": 0,
                    "no_speed": 0,
                    "up_to_35": 0,
                    "over_35": 0,
                    "over_40": 0,
                    "over_50": 0,
                }
                buckets[hour] = b
            b["total"] += 1
            s = self._speed_mph(v)
            if s is None:
                b["no_speed"] += 1
                continue
            b["with_speed"] += 1
            if s <= 35:
                b["up_to_35"] += 1
            if s > 35:
                b["over_35"] += 1
            if s > 40:
                b["over_40"] += 1
            if s > 50:
                b["over_50"] += 1
        return [buckets[h] for h in sorted(buckets)]

    def public_today_stats(self) -> dict:
        """Aggregate-only stats suitable for a public summary page."""
        now = datetime.now().astimezone()
        date_raw = now.strftime("%Y%m%d")
        path = self._dir / f"vehicles-{date_raw}.jsonl"
        try:
            mtime = path.stat().st_mtime if path.exists() else 0.0
        except OSError:
            mtime = 0.0
        cache = self._public_stats_cache
        if (
            cache is not None
            and cache[0] == date_raw
            and cache[1] == mtime
            and (time.time() - cache[2]) < PUBLIC_STATS_CACHE_S
        ):
            return dict(cache[3])

        vehicles = self.day_vehicles(date_raw) or []
        measured = [s for s in (self._speed_mph(v) for v in vehicles) if s is not None]

        by_direction: dict[str, int] = {}
        by_class: dict[str, int] = {}
        for v in vehicles:
            by_direction[v.get("direction", "unknown")] = (
                by_direction.get(v.get("direction", "unknown"), 0) + 1
            )
            by_class[v.get("cls", "unknown")] = by_class.get(v.get("cls", "unknown"), 0) + 1

        hours = self._hourly_from_vehicles(vehicles)
        peak = None
        if hours:
            top = max(hours, key=lambda h: (h["total"], h["hour"]))
            if top["total"] > 0:
                peak = {
                    "hour": top["hour"],
                    "label": top["label"],
                    "total": top["total"],
                }

        stats = {
            "date": now.strftime("%Y-%m-%d"),
            "total": len(vehicles),
            "with_speed": len(measured),
            "no_speed": len(vehicles) - len(measured),
            "avg_mph": round(statistics.mean(measured), 1) if measured else None,
            "pct_speeding": (
                round(100.0 * sum(1 for s in measured if s > 35) / len(measured), 1)
                if measured
                else None
            ),
            "speed": self._speed_bands(measured),
            "direction": by_direction,
            "by_class": dict(sorted(by_class.items(), key=lambda kv: -kv[1])),
            "peak_hour": peak,
            "hours": hours,
            "updated": now.isoformat(timespec="seconds"),
        }
        self._public_stats_cache = (date_raw, mtime, time.time(), stats)
        return dict(stats)

    @staticmethod
    def _percentile(sorted_vals: list[float], p: float) -> float | None:
        if not sorted_vals:
            return None
        if len(sorted_vals) == 1:
            return round(sorted_vals[0], 1)
        # Nearest-rank, 1-indexed.
        k = max(1, min(len(sorted_vals), int(round(p / 100.0 * len(sorted_vals)))))
        return round(sorted_vals[k - 1], 1)

    @staticmethod
    def _speed_hist(measured: list[float]) -> dict[str, int]:
        bins: dict[str, int] = {}
        for s in measured:
            b = min(int(float(s) // HIST_BIN_MPH) * HIST_BIN_MPH, HIST_MAX_MPH)
            key = str(b)
            bins[key] = bins.get(key, 0) + 1
        return bins

    def _summarize_day_vehicles(
        self,
        date_raw: str,
        vehicles: list[dict],
        resolve_make: Callable[[dict], tuple[str | None, str | None]] | None = None,
    ) -> dict:
        measured = [s for s in (self._speed_mph(v) for v in vehicles) if s is not None]
        measured_sorted = sorted(measured)
        by_direction: dict[str, int] = {}
        by_class: dict[str, int] = {}
        for v in vehicles:
            by_direction[v.get("direction", "unknown")] = (
                by_direction.get(v.get("direction", "unknown"), 0) + 1
            )
            by_class[v.get("cls", "unknown")] = by_class.get(v.get("cls", "unknown"), 0) + 1

        hours = self._hourly_from_vehicles(vehicles)
        hours_compact = [
            {
                "hour": h["hour"],
                "total": h["total"],
                "with_speed": h["with_speed"],
                "up_to_35": h["up_to_35"],
                "over_35": h["over_35"],
                "over_40": h["over_40"],
                "over_50": h["over_50"],
            }
            for h in hours
            if h["total"] > 0
        ]
        hours_with_data = len(hours_compact)

        makes: dict[str, dict] = {}
        if resolve_make is not None:
            for v in vehicles:
                mph = self._speed_mph(v)
                if mph is None:
                    continue
                try:
                    make, _plate = resolve_make(v)
                except Exception:
                    log.exception("make resolve failed in day summary")
                    continue
                if not make:
                    continue
                key = str(make).strip().upper()
                if not key:
                    continue
                b = makes.get(key)
                if b is None:
                    b = {"n": 0, "sum_mph": 0.0, "max_mph": None}
                    makes[key] = b
                b["n"] += 1
                b["sum_mph"] += float(mph)
                if b["max_mph"] is None or float(mph) > float(b["max_mph"]):
                    b["max_mph"] = round(float(mph), 1)

        try:
            dow = datetime.strptime(date_raw, "%Y%m%d").weekday()  # Mon=0
        except ValueError:
            dow = None

        out = {
            "date": f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:]}",
            "date_raw": date_raw,
            "total": len(vehicles),
            "with_speed": len(measured),
            "no_speed": len(vehicles) - len(measured),
            "avg_mph": round(statistics.mean(measured), 1) if measured else None,
            "median_mph": self._percentile(measured_sorted, 50),
            "p85_mph": self._percentile(measured_sorted, 85),
            "pct_speeding": (
                round(100.0 * sum(1 for s in measured if s > 35) / len(measured), 1)
                if measured
                else None
            ),
            "speed": self._speed_bands(measured),
            "direction": by_direction,
            "by_class": by_class,
            "hours": hours_compact,
            "hours_with_data": hours_with_data,
            "thin": hours_with_data < THIN_DAY_HOURS,
            "dow": dow,
            "speed_hist": self._speed_hist(measured),
        }
        if resolve_make is not None:
            out["makes"] = makes
            out["makes_resolved"] = True
        return out

    def _day_summary_path(self, date_raw: str) -> Path:
        return self._dir / "day-summaries" / f"{date_raw}.json"

    def day_summary(
        self,
        date_raw: str,
        resolve_make: Callable[[dict], tuple[str | None, str | None]] | None = None,
    ) -> dict | None:
        """Compact per-day aggregates, cached beside the JSONL (invalidated by mtime)."""
        if len(date_raw) != 8 or not date_raw.isdigit():
            return None
        src = self._dir / f"vehicles-{date_raw}.jsonl"
        if not src.exists():
            return None
        try:
            mtime = src.stat().st_mtime
        except OSError:
            return None

        cache_path = self._day_summary_path(date_raw)
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text())
                mtime_ok = float(cached.get("mtime") or 0) == mtime
                ver_ok = cached.get("version") == 1
                # Rebuild if makes were requested but this cache has no MOT makes yet.
                makes_ok = resolve_make is None or cached.get("makes_resolved") is True
                if mtime_ok and ver_ok and makes_ok:
                    return cached
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

        vehicles = self.day_vehicles(date_raw)
        if vehicles is None:
            return None
        summary = self._summarize_day_vehicles(date_raw, vehicles, resolve_make=resolve_make)
        summary["mtime"] = mtime
        summary["version"] = 1
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(summary) + "\n")
            tmp.replace(cache_path)
        except OSError:
            log.exception("failed to write day summary for %s", date_raw)
        return summary

    def overall_public_stats(
        self,
        resolve_make: Callable[[dict], tuple[str | None, str | None]] | None = None,
        makes_min_n: int = 10,
        makes_limit: int = 10,
    ) -> dict:
        """All-time aggregates for the public trends page (no vehicle identifiers)."""
        now = datetime.now().astimezone()
        today_raw = now.strftime("%Y%m%d")

        # Invalidate overall cache when any day file changes (cheap max-mtime check).
        newest_mtime = 0.0
        day_paths = sorted(self._dir.glob("vehicles-*.jsonl"))
        for path in day_paths:
            try:
                newest_mtime = max(newest_mtime, path.stat().st_mtime)
            except OSError:
                pass

        cache = getattr(self, "_overall_stats_cache", None)
        if (
            cache is not None
            and cache[0] == newest_mtime
            and (time.time() - cache[1]) < OVERALL_STATS_CACHE_S
            and cache[2].get("_has_makes") == (resolve_make is not None)
        ):
            out = dict(cache[2])
            out.pop("_has_makes", None)
            return out

        days: list[dict] = []
        for path in day_paths:
            date_raw = path.stem.removeprefix("vehicles-")
            if len(date_raw) != 8 or not date_raw.isdigit():
                continue
            # Always rebuild today's summary so live traffic is reflected.
            if date_raw == today_raw:
                vehicles = self.day_vehicles(date_raw) or []
                summary = self._summarize_day_vehicles(
                    date_raw, vehicles, resolve_make=resolve_make
                )
                summary["mtime"] = path.stat().st_mtime if path.exists() else 0.0
                summary["version"] = 1
            else:
                summary = self.day_summary(date_raw, resolve_make=resolve_make)
            if summary:
                days.append(summary)

        days.sort(key=lambda d: d["date_raw"])

        total = sum(int(d.get("total") or 0) for d in days)
        with_speed = sum(int(d.get("with_speed") or 0) for d in days)
        no_speed = sum(int(d.get("no_speed") or 0) for d in days)
        solid_days = [d for d in days if not d.get("thin")]
        avg_days = solid_days if solid_days else days

        # Weighted mean of daily averages (by with_speed count).
        speed_weight = 0
        speed_sum = 0.0
        band = {"up_to_35": 0, "over_35": 0, "over_40": 0, "over_50": 0}
        by_direction: dict[str, int] = {}
        by_class: dict[str, int] = {}
        hist: dict[str, int] = {}
        makes_acc: dict[str, dict] = {}

        # Hour × DOW heatmap: sum of totals, count of day contributions.
        heat_sum = [[0] * 24 for _ in range(7)]
        heat_n = [[0] * 24 for _ in range(7)]
        # Weekday vs weekend hour profile (average vehicles).
        wd_hour_sum = [0] * 24
        wd_hour_n = [0] * 24
        we_hour_sum = [0] * 24
        we_hour_n = [0] * 24
        dow_totals = [0] * 7
        dow_day_n = [0] * 7

        for d in days:
            s = d.get("speed") or {}
            for k in band:
                band[k] += int(s.get(k) or 0)
            w = int(d.get("with_speed") or 0)
            if w and d.get("avg_mph") is not None:
                speed_sum += float(d["avg_mph"]) * w
                speed_weight += w
            for k, v in (d.get("direction") or {}).items():
                by_direction[k] = by_direction.get(k, 0) + int(v)
            for k, v in (d.get("by_class") or {}).items():
                by_class[k] = by_class.get(k, 0) + int(v)
            for k, v in (d.get("speed_hist") or {}).items():
                hist[str(k)] = hist.get(str(k), 0) + int(v)
            for make, mb in (d.get("makes") or {}).items():
                acc = makes_acc.get(make)
                if acc is None:
                    acc = {"n": 0, "sum_mph": 0.0, "max_mph": None}
                    makes_acc[make] = acc
                acc["n"] += int(mb.get("n") or 0)
                acc["sum_mph"] += float(mb.get("sum_mph") or 0)
                mx = mb.get("max_mph")
                if mx is not None and (acc["max_mph"] is None or float(mx) > float(acc["max_mph"])):
                    acc["max_mph"] = float(mx)

            dow = d.get("dow")
            hour_map = {int(h["hour"]): int(h["total"]) for h in (d.get("hours") or [])}
            if dow is not None and 0 <= int(dow) <= 6:
                di = int(dow)
                day_total = int(d.get("total") or 0)
                dow_totals[di] += day_total
                dow_day_n[di] += 1
                is_weekend = di >= 5
                for hour in range(24):
                    t = hour_map.get(hour, 0)
                    heat_sum[di][hour] += t
                    heat_n[di][hour] += 1
                    if is_weekend:
                        we_hour_sum[hour] += t
                        we_hour_n[hour] += 1
                    else:
                        wd_hour_sum[hour] += t
                        wd_hour_n[hour] += 1

        avg_mph = round(speed_sum / speed_weight, 1) if speed_weight else None
        pct_speeding = (
            round(100.0 * band["over_35"] / with_speed, 1) if with_speed else None
        )

        # Overall median / p85 ≈ weighted mean of daily percentiles.
        median_mph = None
        p85_mph = None
        if with_speed:
            med_w = p85_w = 0
            med_sum = p85_sum = 0.0
            for d in days:
                w = int(d.get("with_speed") or 0)
                if not w:
                    continue
                if d.get("median_mph") is not None:
                    med_sum += float(d["median_mph"]) * w
                    med_w += w
                if d.get("p85_mph") is not None:
                    p85_sum += float(d["p85_mph"]) * w
                    p85_w += w
            median_mph = round(med_sum / med_w, 1) if med_w else None
            p85_mph = round(p85_sum / p85_w, 1) if p85_w else None

        daily = []
        for d in days:
            daily.append({
                "date": d["date"],
                "total": d.get("total") or 0,
                "with_speed": d.get("with_speed") or 0,
                "avg_mph": d.get("avg_mph"),
                "pct_speeding": d.get("pct_speeding"),
                "over_35": (d.get("speed") or {}).get("over_35") or 0,
                "over_40": (d.get("speed") or {}).get("over_40") or 0,
                "over_50": (d.get("speed") or {}).get("over_50") or 0,
                "thin": bool(d.get("thin")),
                "dow": d.get("dow"),
            })

        # 7-day rolling average on daily totals.
        roll = []
        for i, row in enumerate(daily):
            window = daily[max(0, i - 6): i + 1]
            solid = [w for w in window if not w["thin"]]
            use = solid if solid else window
            roll.append(round(sum(w["total"] for w in use) / len(use), 1) if use else None)
        for i, row in enumerate(daily):
            row["roll7"] = roll[i]

        heatmap = []
        for di in range(7):
            row = []
            for hour in range(24):
                n = heat_n[di][hour]
                row.append(round(heat_sum[di][hour] / n, 2) if n else 0.0)
            heatmap.append(row)

        hour_profile = {
            "weekday": [
                round(wd_hour_sum[h] / wd_hour_n[h], 2) if wd_hour_n[h] else 0.0
                for h in range(24)
            ],
            "weekend": [
                round(we_hour_sum[h] / we_hour_n[h], 2) if we_hour_n[h] else 0.0
                for h in range(24)
            ],
        }

        dow_avg = [
            {
                "dow": i,
                "label": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i],
                "avg": round(dow_totals[i] / dow_day_n[i], 1) if dow_day_n[i] else 0.0,
                "days": dow_day_n[i],
            }
            for i in range(7)
        ]

        hist_rows = [
            {"bin": int(k), "count": hist[k]}
            for k in sorted(hist.keys(), key=lambda x: int(x))
        ]

        top_makes_speed = []
        top_makes_seen = []
        for make, mb in makes_acc.items():
            n = int(mb["n"])
            if n < 1:
                continue
            row = {
                "make": make,
                "n": n,
                "avg_mph": round(mb["sum_mph"] / n, 1) if n else None,
                "max_mph": mb["max_mph"],
            }
            top_makes_seen.append(row)
            if n >= makes_min_n:
                top_makes_speed.append(row)
        top_makes_seen.sort(key=lambda r: (-r["n"], r["make"]))
        top_makes_speed.sort(key=lambda r: (-(r["avg_mph"] or 0), -r["n"], r["make"]))

        # Records
        records = {
            "busiest_day": None,
            "quietest_day": None,
            "most_over_50_day": None,
            "busiest_hour": None,
        }
        if avg_days:
            busy = max(avg_days, key=lambda d: (int(d.get("total") or 0), d["date"]))
            quiet = min(avg_days, key=lambda d: (int(d.get("total") or 0), d["date"]))
            records["busiest_day"] = {"date": busy["date"], "total": busy.get("total") or 0}
            records["quietest_day"] = {"date": quiet["date"], "total": quiet.get("total") or 0}
            over50_days = [
                d for d in days if ((d.get("speed") or {}).get("over_50") or 0) > 0
            ]
            if over50_days:
                hot = max(
                    over50_days,
                    key=lambda d: ((d.get("speed") or {}).get("over_50") or 0, d["date"]),
                )
                records["most_over_50_day"] = {
                    "date": hot["date"],
                    "count": (hot.get("speed") or {}).get("over_50") or 0,
                }
        best_hour = None
        for d in days:
            for h in d.get("hours") or []:
                t = int(h.get("total") or 0)
                if best_hour is None or t > best_hour["total"]:
                    best_hour = {
                        "date": d["date"],
                        "hour": h["hour"],
                        "label": f"{int(h['hour']):02d}:00–{(int(h['hour']) + 1) % 24:02d}:00",
                        "total": t,
                    }
        records["busiest_hour"] = best_hour

        n_days = len(days)
        n_solid = len(avg_days)
        stats = {
            "from": days[0]["date"] if days else None,
            "to": days[-1]["date"] if days else None,
            "days": n_days,
            "days_solid": n_solid,
            "total": total,
            "with_speed": with_speed,
            "no_speed": no_speed,
            "avg_per_day": round(total / n_solid, 1) if n_solid else None,
            "avg_mph": avg_mph,
            "median_mph": median_mph,
            "p85_mph": p85_mph,
            "pct_speeding": pct_speeding,
            "speed": band,
            "direction": by_direction,
            "by_class": dict(sorted(by_class.items(), key=lambda kv: -kv[1])),
            "daily": daily,
            "heatmap": heatmap,
            "hour_profile": hour_profile,
            "dow": dow_avg,
            "speed_hist": hist_rows,
            "top_makes": top_makes_speed[:makes_limit],
            "top_makes_seen": top_makes_seen[:makes_limit],
            "records": records,
            "updated": now.isoformat(timespec="seconds"),
            "_has_makes": resolve_make is not None,
        }
        self._overall_stats_cache = (newest_mtime, time.time(), stats)
        out = dict(stats)
        out.pop("_has_makes", None)
        return out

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
            "speed": self._speed_bands(measured),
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
                    rec = _loads_vehicle_summary(line)
                    vehicles.append(rec)
        except (OSError, json.JSONDecodeError):
            log.exception("failed to read vehicle log for %s", date_raw)
            return None
        vehicles.reverse()  # newest first
        return vehicles

    def search_plate(self, raw: str, limit: int = 100) -> list[dict]:
        """Vehicle passes logged with this registration, newest first."""
        from app.plate_ocr import normalize_plate

        plate = normalize_plate(raw)
        if not plate:
            return []
        hits: list[dict] = []
        for path in sorted(self._dir.glob("vehicles-*.jsonl"), reverse=True):
            day = path.stem.removeprefix("vehicles-")
            if len(day) != 8 or not day.isdigit():
                continue
            try:
                with path.open() as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            e = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if normalize_plate(str(e.get("plate") or "")) != plate:
                            continue
                        e.pop("samples", None)
                        row = dict(e)
                        row["kind"] = "vehicle"
                        row["date"] = f"{day[:4]}-{day[4:6]}-{day[6:]}"
                        hits.append(row)
            except OSError:
                log.exception("failed searching vehicles in %s", path)
        hits.sort(key=lambda e: e.get("time") or "", reverse=True)
        return hits[:limit]

    def pass_for_track(self, date_raw: str, track_id: int) -> dict | None:
        """Single vehicle summary for track on YYYYMMDD, if any."""
        if track_id is None:
            return None
        for v in self.day_vehicles(date_raw) or []:
            if v.get("track_id") == int(track_id):
                return v
        return None

    def top_makes(
        self,
        date_raw: str,
        resolve: Callable[[dict], tuple[str | None, str | None]],
        limit: int = 10,
        min_n: int = 3,
    ) -> list[dict]:
        """Top vehicle makes by average pass speed.

        ``resolve(vehicle) -> (make, plate)`` supplies MOT make + plate for a pass.
        Returns up to ``limit`` rows with avg/max mph (and the plate of the fastest).
        """
        vehicles = self.day_vehicles(date_raw) or []
        buckets: dict[str, dict] = {}
        for v in vehicles:
            mph = self._speed_mph(v)
            if mph is None:
                continue
            try:
                make, plate = resolve(v)
            except Exception:
                log.exception("make resolve failed")
                continue
            if not make:
                continue
            key = str(make).strip().upper()
            if not key:
                continue
            b = buckets.get(key)
            if b is None:
                b = {
                    "make": key,
                    "speeds": [],
                    "max_mph": None,
                    "fastest_plate": None,
                }
                buckets[key] = b
            b["speeds"].append(float(mph))
            if b["max_mph"] is None or float(mph) > float(b["max_mph"]):
                b["max_mph"] = round(float(mph), 1)
                b["fastest_plate"] = plate

        rows = []
        for b in buckets.values():
            speeds = b["speeds"]
            if len(speeds) < min_n:
                continue
            rows.append({
                "make": b["make"],
                "n": len(speeds),
                "avg_mph": round(statistics.mean(speeds), 1),
                "max_mph": b["max_mph"],
                "fastest_plate": b["fastest_plate"],
            })
        rows.sort(key=lambda r: (-r["avg_mph"], -r["n"], r["make"]))
        return rows[:limit]

    def day_over_speed(self, date_raw: str, min_mph: float = 50.0) -> list[dict]:
        """Vehicles for YYYYMMDD whose best/median speed is strictly over min_mph."""
        vehicles = self.day_vehicles(date_raw)
        if not vehicles:
            return []
        out = []
        for v in vehicles:
            s = self._speed_mph(v)
            if s is not None and s > float(min_mph):
                row = dict(v)
                row["speed_mph"] = round(float(s), 1)
                out.append(row)
        return out

    def list_over_speed_days(self, min_mph: float = 50.0) -> list[dict]:
        """Days that have at least one vehicle over min_mph, newest first."""
        days = []
        for path in sorted(self._dir.glob("vehicles-*.jsonl"), reverse=True):
            date = path.stem.removeprefix("vehicles-")
            if len(date) != 8 or not date.isdigit():
                continue
            items = self.day_over_speed(date, min_mph=min_mph)
            if not items:
                continue
            days.append({
                "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
                "date_raw": date,
                "count": len(items),
            })
        return days

    def over50_plate_counts(self, plates_by_day_fn) -> dict[str, int]:
        """Lifetime count of over-50 passes per plate (join vehicles↔plates by track)."""
        newest_mtime = 0.0
        for path in self._dir.glob("vehicles-*.jsonl"):
            try:
                newest_mtime = max(newest_mtime, path.stat().st_mtime)
            except OSError:
                pass
        for path in self._dir.glob("plates-*.jsonl"):
            try:
                newest_mtime = max(newest_mtime, path.stat().st_mtime)
            except OSError:
                pass
        if self._over50_counts_cache and self._over50_counts_cache[0] == newest_mtime:
            return self._over50_counts_cache[1]

        counts: dict[str, int] = {}
        for path in self._dir.glob("vehicles-*.jsonl"):
            date = path.stem.removeprefix("vehicles-")
            if len(date) != 8 or not date.isdigit():
                continue
            plate_map = plates_by_day_fn(date)
            for v in self.day_over_speed(date, min_mph=50.0):
                plate = v.get("plate")
                if not plate:
                    info = plate_map.get(int(v["track_id"])) if v.get("track_id") is not None else None
                    plate = (info or {}).get("plate")
                if not plate:
                    continue
                key = str(plate).upper().replace(" ", "")
                counts[key] = counts.get(key, 0) + 1

        self._over50_counts_cache = (newest_mtime, counts)
        return counts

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
