"""Background license-plate OCR process.

A dedicated process runs fast-alpr so the live YOLO pipeline stays free.
The parent submits full-resolution vehicle crops; the child returns plate
reads. Accepted plates are logged with track details and kept for the UI
(last N). MOT lookup runs ephemerally via MotChecker when configured.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

log = logging.getLogger("plates")

# Fallback OCR band if no marks ruler is wired (metres along chain, near P1).
PLATE_Y_MIN = 0.0
PLATE_Y_MAX = 3.0
MIN_OCR_CONF = 0.55
MIN_DET_CONF = 0.35
# Stop sampling a track once we have a strong read.
DONE_OCR_CONF = 0.78
# Short interval: the near-P1 band is only a couple of metres wide.
SUBMIT_INTERVAL_S = 0.1
KEEP_RECENT = 5
# Current UK format + common older patterns (letters/digits only).
_UK_PLATE = re.compile(
    r"^(?:"
    r"[A-Z]{2}\d{2}[A-Z]{3}"  # AB12CDE
    r"|[A-Z]\d{1,3}[A-Z]{3}"  # A123BCD / A1BCD
    r"|[A-Z]{3}\d{1,3}[A-Z]"  # ABC123A (prefix)
    r"|[A-Z]{3}\d{3}"         # ABC123
    r"|[A-Z]{2}\d{4}"         # AB1234
    r")$"
)


def normalize_plate(raw: str) -> str:
    return "".join(c for c in raw.upper() if c.isalnum())


def looks_like_uk_plate(plate: str) -> bool:
    return bool(_UK_PLATE.match(plate))


def mean_ocr_confidence(confidences: list[float] | None, text_len: int) -> float:
    if not confidences:
        return 0.0
    vals = [float(c) for c in confidences[: max(text_len, 1)]]
    return sum(vals) / len(vals) if vals else 0.0


@dataclass
class PlateJob:
    job_id: int
    track_id: int
    cls: str
    jpeg: bytes
    y_m: float | None
    pos: float | None
    mph: float | None
    direction_hint: str | None
    t: float


@dataclass
class PlateHit:
    job_id: int
    track_id: int
    cls: str
    plate: str
    ocr_conf: float
    det_conf: float
    y_m: float | None
    pos: float | None
    mph: float | None
    direction_hint: str | None
    t: float
    snapshot_jpeg: bytes | None = None


def _worker_loop(job_q: mp.Queue, result_q: mp.Queue) -> None:
    """Child process entry: load ALPR once, process crops until None sentinel."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    wlog = logging.getLogger("plates.worker")
    try:
        from fast_alpr import ALPR

        alpr = ALPR(
            detector_model="yolo-v9-t-384-license-plate-end2end",
            ocr_model="cct-s-v2-global-model",
        )
        wlog.info("plate OCR worker ready")
    except Exception:
        wlog.exception("failed to start plate OCR worker")
        result_q.put({"type": "fatal", "error": "alpr_init_failed"})
        return

    while True:
        job = job_q.get()
        if job is None:
            wlog.info("plate OCR worker stopping")
            break
        try:
            hit = _run_job(alpr, job)
            if hit is not None:
                result_q.put({"type": "hit", **hit})
            else:
                result_q.put({
                    "type": "miss",
                    "job_id": job["job_id"],
                    "track_id": job["track_id"],
                })
        except Exception as e:
            wlog.exception("plate job failed")
            result_q.put({
                "type": "error",
                "job_id": job.get("job_id"),
                "track_id": job.get("track_id"),
                "error": type(e).__name__,
            })


def _run_job(alpr, job: dict) -> dict | None:
    arr = np.frombuffer(job["jpeg"], dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None

    # fast-alpr / open-image-models expect RGB for ndarray inputs.
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = alpr.predict(rgb)
    best: dict | None = None
    best_score = -1.0

    for r in results or []:
        det = getattr(r, "detection", None)
        ocr = getattr(r, "ocr", None)
        if det is None or ocr is None:
            continue
        det_conf = float(getattr(det, "confidence", 0.0) or 0.0)
        if det_conf < MIN_DET_CONF:
            continue
        text = normalize_plate(str(getattr(ocr, "text", "") or ""))
        if not text or not looks_like_uk_plate(text):
            continue
        confs = getattr(ocr, "confidence", None)
        if confs is not None:
            confs = list(confs)
        ocr_conf = mean_ocr_confidence(confs, len(text))
        if ocr_conf < MIN_OCR_CONF:
            continue
        score = ocr_conf * 0.7 + det_conf * 0.3
        if score > best_score:
            best_score = score
            best = {
                "job_id": job["job_id"],
                "track_id": job["track_id"],
                "cls": job["cls"],
                "plate": text,
                "ocr_conf": round(ocr_conf, 3),
                "det_conf": round(det_conf, 3),
                "y_m": job.get("y_m"),
                "pos": job.get("pos"),
                "mph": job.get("mph"),
                "direction_hint": job.get("direction_hint"),
                "t": job.get("t"),
            }
    return best


class PlateOcrService:
    """Owns the OCR child process and feeds it crops from the live pipeline."""

    def __init__(
        self,
        on_hit: Callable[[PlateHit], None] | None = None,
        plate_band_fn: Callable[[], tuple[float, float]] | None = None,
    ):
        self._on_hit = on_hit
        self._plate_band_fn = plate_band_fn
        self._ctx = mp.get_context("spawn")
        self._job_q: mp.Queue = self._ctx.Queue(maxsize=4)
        self._result_q: mp.Queue = self._ctx.Queue(maxsize=16)
        self._proc: mp.Process | None = None
        self._consumer: threading.Thread | None = None
        self._lock = threading.Lock()
        self._job_seq = 0
        self._last_submit: dict[int, float] = {}
        self._done_tracks: set[int] = set()  # already accepted a plate
        self._best_for_track: dict[int, float] = {}
        # Full-vehicle JPEGs keyed by job_id, kept until the worker replies.
        self._job_snapshots: dict[int, bytes] = {}
        self.submitted = 0
        self.hits = 0
        self.misses = 0
        self.errors = 0
        self._stop = threading.Event()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start(self) -> None:
        if self._proc is not None:
            return
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(self._job_q, self._result_q),
            name="plate-ocr",
            daemon=True,
        )
        self._proc.start()
        self._consumer = threading.Thread(
            target=self._consume_results, name="plate-ocr-results", daemon=True,
        )
        self._consumer.start()
        log.info("plate OCR process started pid=%s", self._proc.pid)

    def stop(self) -> None:
        self._stop.set()
        try:
            self._job_q.put_nowait(None)
        except Exception:
            pass
        if self._proc is not None:
            self._proc.join(timeout=5)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None

    def forget_track(self, track_id: int) -> None:
        with self._lock:
            self._done_tracks.discard(track_id)
            self._last_submit.pop(track_id, None)
            self._best_for_track.pop(track_id, None)

    def maybe_submit(
        self,
        frame,
        tracks: list[dict],
        now: float | None = None,
    ) -> None:
        """Enqueue crops for vehicles in the plate-readable distance band."""
        if not self.alive or frame is None:
            return
        now = now if now is not None else time.time()
        fh, fw = frame.shape[:2]

        for tr in tracks:
            tid = tr.get("id")
            if tid is None:
                continue
            with self._lock:
                if tid in self._done_tracks:
                    continue
                last = self._last_submit.get(tid, 0.0)
                if now - last < SUBMIT_INTERVAL_S:
                    continue

            obs = tr.get("obs")
            if obs is None or not obs.get("in_zone"):
                continue
            y_m = obs.get("y_m")
            if y_m is None:
                continue
            if self._plate_band_fn is not None:
                try:
                    y_lo, y_hi = self._plate_band_fn()
                except Exception:
                    y_lo, y_hi = PLATE_Y_MIN, PLATE_Y_MAX
            else:
                y_lo, y_hi = PLATE_Y_MIN, PLATE_Y_MAX
            if not (float(y_lo) <= float(y_m) <= float(y_hi)):
                continue

            box = tr.get("box")
            if not box:
                continue
            bx1, by1, bx2, by2 = (int(v) for v in box)
            # Full vehicle crop for evidence snapshots.
            vpad_x = int((bx2 - bx1) * 0.12)
            vpad_y = int((by2 - by1) * 0.08)
            vx1 = max(0, bx1 - vpad_x)
            vx2 = min(fw, bx2 + vpad_x)
            vy1 = max(0, by1 - vpad_y)
            vy2 = min(fh, by2 + vpad_y)
            if vx2 - vx1 < 40 or vy2 - vy1 < 40:
                continue
            vehicle = frame[vy1:vy2, vx1:vx2]
            ok_full, buf_full = cv2.imencode(
                ".jpg", vehicle, [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
            if not ok_full:
                continue

            # Prefer lower portion of the vehicle (where the plate usually is).
            h = max(1, by2 - by1)
            y1p = by1 + int(h * 0.35)
            pad_x = int((bx2 - bx1) * 0.08)
            pad_y = int(h * 0.05)
            x1 = max(0, bx1 - pad_x)
            x2 = min(fw, bx2 + pad_x)
            y1 = max(0, y1p - pad_y)
            y2 = min(fh, by2 + pad_y)
            if x2 - x1 < 40 or y2 - y1 < 20:
                continue

            crop = frame[y1:y2, x1:x2]
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                continue

            with self._lock:
                self._job_seq += 1
                job_id = self._job_seq
                self._last_submit[tid] = now
                self._job_snapshots[job_id] = buf_full.tobytes()
                # Bound memory if the worker falls behind.
                if len(self._job_snapshots) > 32:
                    for old_id in sorted(self._job_snapshots)[:-24]:
                        self._job_snapshots.pop(old_id, None)

            job = {
                "job_id": job_id,
                "track_id": int(tid),
                "cls": tr.get("cls") or "vehicle",
                "jpeg": buf.tobytes(),
                "y_m": round(float(y_m), 2),
                "pos": round(float(obs["pos"]), 2) if obs.get("pos") is not None else None,
                "mph": round(float(obs["mph"]), 1) if obs.get("mph") is not None else None,
                "direction_hint": None,
                "t": now,
            }
            try:
                self._job_q.put_nowait(job)
                self.submitted += 1
            except Exception:
                with self._lock:
                    self._job_snapshots.pop(job_id, None)
                # Queue full — skip; another frame will come soon.
                pass

    def _consume_results(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self._result_q.get(timeout=0.5)
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            kind = msg.get("type")
            if kind in ("hit", "miss", "error"):
                job_id = msg.get("job_id")
                with self._lock:
                    snap = self._job_snapshots.pop(int(job_id), None) if job_id is not None else None
            else:
                snap = None

            if kind == "hit":
                self.hits += 1
                hit = PlateHit(
                    job_id=int(msg["job_id"]),
                    track_id=int(msg["track_id"]),
                    cls=str(msg.get("cls") or "vehicle"),
                    plate=str(msg["plate"]),
                    ocr_conf=float(msg["ocr_conf"]),
                    det_conf=float(msg["det_conf"]),
                    y_m=msg.get("y_m"),
                    pos=msg.get("pos"),
                    mph=msg.get("mph"),
                    direction_hint=msg.get("direction_hint"),
                    t=float(msg.get("t") or time.time()),
                    snapshot_jpeg=snap,
                )
                with self._lock:
                    prev = self._best_for_track.get(hit.track_id, 0.0)
                    if hit.ocr_conf + 0.05 < prev:
                        continue
                    self._best_for_track[hit.track_id] = hit.ocr_conf
                    if hit.ocr_conf >= DONE_OCR_CONF:
                        self._done_tracks.add(hit.track_id)
                if self._on_hit:
                    try:
                        self._on_hit(hit)
                    except Exception:
                        log.exception("on_hit failed")
            elif kind == "miss":
                self.misses += 1
            elif kind == "error":
                self.errors += 1
            elif kind == "fatal":
                log.error("plate OCR worker fatal: %s", msg.get("error"))

    def stats(self) -> dict[str, Any]:
        return {
            "alive": self.alive,
            "submitted": self.submitted,
            "hits": self.hits,
            "misses": self.misses,
            "errors": self.errors,
            "queue": self._job_q.qsize() if self._job_q is not None else 0,
        }


class PlateLog:
    """Persist plate reads and expose the last few for the dashboard."""

    def __init__(self, log_dir: str | Path, mot_checker=None, keep: int = KEEP_RECENT):
        self._dir = Path(log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._mot = mot_checker
        self._keep = keep
        self._recent: deque[dict] = deque(maxlen=keep)
        self._latest_mph: dict[int, float] = {}
        self._lock = threading.Lock()
        self._load_today()

    def _load_today(self) -> None:
        day = datetime.now().astimezone().strftime("%Y%m%d")
        path = self._dir / f"plates-{day}.jsonl"
        if not path.exists():
            return
        items: list[dict] = []
        try:
            with path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        items.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return
        # Keep last unique-by-track entries in file order.
        by_track: dict[int, dict] = {}
        order: list[int] = []
        for e in items:
            tid = e.get("track_id")
            if tid is None:
                continue
            if tid not in by_track:
                order.append(tid)
            by_track[tid] = e
        for tid in order[-self._keep :]:
            self._recent.append(by_track[tid])

    def record(self, hit: PlateHit) -> dict:
        mot_status = None
        mot_expiry = None
        mot_make = None
        mot_model = None
        mot_colour = None
        if self._mot is not None and self._mot.enabled:
            try:
                result = self._mot.check(hit.plate)
                mot_status = result.status
                mot_expiry = result.expiry_date
                mot_make = result.make
                mot_model = result.model
                mot_colour = result.colour
                if not mot_make and hasattr(self._mot, "make_for"):
                    mot_make = self._mot.make_for(hit.plate)
            except Exception:
                log.exception("MOT check after plate read failed")
                mot_status = "error"

        ts = datetime.fromtimestamp(hit.t).astimezone()
        snapshot = None
        if hit.snapshot_jpeg:
            # Always keep a crop for Last plates thumbnails; mot_ prefix for MOT evidence.
            prefix = "mot" if mot_status in ("not_valid", "not_found") else "plate"
            snapshot = f"{prefix}_{ts:%Y%m%d_%H%M%S}_id{hit.track_id}.jpg"
            try:
                (self._dir / snapshot).write_bytes(hit.snapshot_jpeg)
            except OSError:
                log.exception("failed to write plate snapshot")
                snapshot = None

        # OCR often fires before speed is ready; never clobber a known mph with null.
        mph = hit.mph
        with self._lock:
            cached = self._latest_mph.get(hit.track_id)
            if mph is None:
                if cached is not None:
                    mph = cached
                else:
                    for e in self._recent:
                        if e.get("track_id") == hit.track_id and e.get("mph") is not None:
                            mph = e["mph"]
                            break
            elif cached is None or float(mph) >= float(cached):
                self._latest_mph[hit.track_id] = round(float(mph), 1)

        entry = {
            "time": ts.isoformat(timespec="seconds"),
            "track_id": hit.track_id,
            "cls": hit.cls,
            "plate": hit.plate,
            "ocr_conf": hit.ocr_conf,
            "det_conf": hit.det_conf,
            "y_m": hit.y_m,
            "pos": hit.pos,
            "mph": round(float(mph), 1) if mph is not None else None,
            "mot_status": mot_status,
            "mot_expiry": mot_expiry,
            "make": mot_make,
            "model": mot_model,
            "colour": mot_colour,
            "snapshot": snapshot,
        }

        day_file = self._dir / f"plates-{ts:%Y%m%d}.jsonl"
        try:
            with day_file.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            log.exception("failed to write plate log")

        if mot_status in ("not_valid", "not_found"):
            self._append_issue(entry, ts.strftime("%Y%m%d"))

        with self._lock:
            # Replace existing entry for same track if present.
            existing = [e for e in self._recent if e.get("track_id") != hit.track_id]
            existing.append(entry)
            self._recent = deque(existing[-self._keep :], maxlen=self._keep)

        log.info(
            "plate #%s %s %s conf=%.2f mot=%s",
            hit.track_id, hit.plate, hit.cls, hit.ocr_conf, mot_status,
        )
        return entry

    def update_mph(self, track_id: int, mph: float) -> None:
        """Attach / refresh mph on a recent plate for this track (any speed)."""
        if mph is None:
            return
        try:
            value = round(float(mph), 1)
        except (TypeError, ValueError):
            return
        with self._lock:
            prev = self._latest_mph.get(track_id)
            # Keep the stronger reading for the pass (matches vehlog "best" idea).
            if prev is None or value >= prev:
                self._latest_mph[track_id] = value
            else:
                value = prev
            for e in self._recent:
                if e.get("track_id") == track_id:
                    e["mph"] = value
                    break

    def note_pass_speed(self, track_id: int, mph: float) -> None:
        """Final pass speed from vehicle log — keep the stronger reading."""
        if mph is None:
            return
        try:
            value = round(float(mph), 1)
        except (TypeError, ValueError):
            return
        if value <= 0:
            return
        with self._lock:
            prev = self._latest_mph.get(track_id)
            if prev is not None and prev > value:
                value = prev
            self._latest_mph[track_id] = value
            for e in self._recent:
                if e.get("track_id") == track_id:
                    e["mph"] = value
                    break

    def _append_issue(self, entry: dict, day: str) -> None:
        """Append to the daily MOT-issues log (not_valid / not_found only)."""
        path = self._dir / f"mot-issues-{day}.jsonl"
        try:
            with path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            log.exception("failed to write MOT issues log")

    def list_issue_days(self) -> list[dict]:
        """Return [{date, date_raw, count}, ...] newest first."""
        self._backfill_issue_days()
        days = []
        for path in sorted(self._dir.glob("mot-issues-*.jsonl"), reverse=True):
            date = path.stem.removeprefix("mot-issues-")
            if len(date) != 8 or not date.isdigit():
                continue
            issues = self.day_issues(date)
            days.append({
                "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
                "date_raw": date,
                "count": len(issues),
            })
        return days

    def day_issues(self, date_raw: str) -> list[dict]:
        """All not_valid/not_found for YYYYMMDD, newest first, unique by plate."""
        if len(date_raw) != 8 or not date_raw.isdigit():
            return []
        path = self._dir / f"mot-issues-{date_raw}.jsonl"
        if not path.exists():
            self._backfill_issues_for_day(date_raw)
        if not path.exists():
            return []
        items: list[dict] = []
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
                    if e.get("mot_status") not in ("not_valid", "not_found"):
                        continue
                    plate = (e.get("plate") or "").upper()
                    if not plate:
                        continue
                    row = dict(e)
                    row["plate"] = plate
                    if not row.get("snapshot"):
                        fb = self._fallback_vehicle_snap(int(row["track_id"]), day=date_raw)
                        if fb:
                            row["snapshot"] = fb
                    items.append(row)
        except OSError:
            return []
        # Newest last in file → reverse, then keep first occurrence per plate.
        items.reverse()
        seen: set[str] = set()
        out: list[dict] = []
        for row in items:
            plate = row["plate"]
            if plate in seen:
                continue
            seen.add(plate)
            out.append(row)
        return out

    def _backfill_issue_days(self) -> None:
        for path in self._dir.glob("plates-*.jsonl"):
            day = path.stem.removeprefix("plates-")
            if len(day) == 8 and day.isdigit():
                self._backfill_issues_for_day(day)

    def _backfill_issues_for_day(self, day: str) -> None:
        """Build mot-issues-DAY.jsonl from plates-DAY.jsonl if missing/empty."""
        out = self._dir / f"mot-issues-{day}.jsonl"
        src = self._dir / f"plates-{day}.jsonl"
        if not src.exists():
            return
        if out.exists() and out.stat().st_size > 0:
            return
        rows = []
        try:
            with src.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if e.get("mot_status") in ("not_valid", "not_found"):
                        rows.append(e)
        except OSError:
            return
        if not rows:
            return
        try:
            with out.open("w") as f:
                for e in rows:
                    f.write(json.dumps(e) + "\n")
            log.info("backfilled %d MOT issues for %s", len(rows), day)
        except OSError:
            log.exception("MOT issues backfill failed for %s", day)

    def snapshot_path(self, name: str) -> Path | None:
        """Resolve a saved plate/MOT/vehicle JPEG; rejects path traversal."""
        if not name or "/" in name or "\\" in name or ".." in name:
            return None
        if not (name.endswith(".jpg") and (
            name.startswith("mot_")
            or name.startswith("plate_")
            or name.startswith("veh_")
        )):
            return None
        path = self._dir / name
        return path if path.is_file() else None

    def _fallback_vehicle_snap(self, track_id: int, day: str | None = None) -> str | None:
        """Best-effort link to vehlog snapshot for the same track id."""
        day = day or datetime.now().astimezone().strftime("%Y%m%d")
        matches = sorted(self._dir.glob(f"veh_{day}_*_id{track_id}.jpg"))
        return matches[-1].name if matches else None

    def best_for_track(self, track_id: int) -> dict | None:
        """Best in-memory plate entry for a track (highest OCR conf)."""
        best = None
        with self._lock:
            for e in self._recent:
                if e.get("track_id") != track_id:
                    continue
                if best is None or float(e.get("ocr_conf") or 0) >= float(best.get("ocr_conf") or 0):
                    best = dict(e)
        return best

    @staticmethod
    def _entry_unix(e: dict) -> float | None:
        if e.get("t") is not None:
            try:
                return float(e["t"])
            except (TypeError, ValueError):
                pass
        raw = e.get("time")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(str(raw)).timestamp()
        except ValueError:
            return None

    def for_pass(
        self,
        track_id: int,
        t_first: float,
        t_last: float,
        margin_s: float = 20.0,
    ) -> dict | None:
        """Plate hit for this track whose time falls inside the vehicle pass."""
        lo = float(t_first) - float(margin_s)
        hi = float(t_last) + float(margin_s)
        best: dict | None = None
        best_conf = -1.0

        def consider(e: dict) -> None:
            nonlocal best, best_conf
            if e.get("track_id") is None or int(e["track_id"]) != int(track_id):
                return
            t = self._entry_unix(e)
            if t is None or t < lo or t > hi:
                return
            conf = float(e.get("ocr_conf") or 0.0)
            if conf >= best_conf:
                best_conf = conf
                best = dict(e)

        with self._lock:
            for e in self._recent:
                consider(e)
        if best is not None:
            return best

        day = datetime.fromtimestamp(float(t_first)).astimezone().strftime("%Y%m%d")
        path = self._dir / f"plates-{day}.jsonl"
        if not path.exists():
            return None
        try:
            with path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        consider(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            log.exception("failed reading plates for pass lookup")
        return best

    def day_entries_by_track(self, date_raw: str) -> dict[int, list[dict]]:
        """Map track_id → plate entries for YYYYMMDD (one file read)."""
        if len(date_raw) != 8 or not date_raw.isdigit():
            return {}
        path = self._dir / f"plates-{date_raw}.jsonl"
        if not path.exists():
            return {}
        by_track: dict[int, list[dict]] = {}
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
                    tid = e.get("track_id")
                    if tid is None:
                        continue
                    by_track.setdefault(int(tid), []).append(e)
        except OSError:
            log.exception("failed reading plates for %s", date_raw)
        return by_track

    def day_best_by_track(self, date_raw: str) -> dict[int, dict]:
        """Map track_id → best plate entry for YYYYMMDD."""
        by_track = self.day_entries_by_track(date_raw)
        best: dict[int, dict] = {}
        for tid, entries in by_track.items():
            pick = None
            pick_conf = -1.0
            for e in entries:
                conf = float(e.get("ocr_conf") or 0.0)
                if conf >= pick_conf:
                    pick_conf = conf
                    pick = e
            if pick is not None:
                best[tid] = pick
        return best

    def best_for_pass(
        self,
        entries_by_track: dict[int, list[dict]],
        track_id: int,
        t_first: float,
        t_last: float,
        margin_s: float = 20.0,
    ) -> dict | None:
        """Pick best plate for a pass from a preloaded day index."""
        entries = entries_by_track.get(int(track_id)) or []
        if not entries:
            return None
        lo = float(t_first) - float(margin_s)
        hi = float(t_last) + float(margin_s)
        best: dict | None = None
        best_conf = -1.0
        for e in entries:
            t = self._entry_unix(e)
            if t is None or t < lo or t > hi:
                continue
            conf = float(e.get("ocr_conf") or 0.0)
            if conf >= best_conf:
                best_conf = conf
                best = e
        return best

    def search_plate(self, raw: str, limit: int = 100) -> list[dict]:
        """All OCR plate reads for a registration, newest first."""
        plate = normalize_plate(raw)
        if not plate:
            return []
        hits: list[dict] = []
        for path in sorted(self._dir.glob("plates-*.jsonl"), reverse=True):
            day = path.stem.removeprefix("plates-")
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
                        row = dict(e)
                        row["kind"] = "plate"
                        row["date"] = f"{day[:4]}-{day[4:6]}-{day[6:]}"
                        hits.append(row)
            except OSError:
                log.exception("failed searching plates in %s", path)
        hits.sort(key=lambda e: e.get("time") or "", reverse=True)
        return hits[:limit]

    def recent(self, limit: int | None = None) -> list[dict]:
        with self._lock:
            items = list(self._recent)
        items.reverse()  # newest first
        if limit is not None:
            items = items[:limit]
        out = []
        for e in items:
            row = dict(e)
            if not row.get("snapshot"):
                fb = self._fallback_vehicle_snap(int(row["track_id"]))
                if fb:
                    row["snapshot"] = fb
            out.append(row)
        return out
