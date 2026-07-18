"""FastAPI app serving the annotated live stream.

Endpoints:
    /        minimal viewer page
    /video   MJPEG stream of the annotated feed
    /health  JSON stats (fps, detections, stream state)
    /logs    daily vehicle log overview
    /logs/{YYYY-MM-DD}  vehicles for one day
"""

import base64
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)

from app.detector import VehicleDetector
from app.mot import MotChecker, MotClient
from app.plate_ocr import PlateLog, PlateOcrService
from app.speed import SpeedEstimator
from app.stream import RtspReader
from app.vehlog import VehicleLog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("main")

CONFIG_PATH = Path(os.environ.get("YOLO_CONFIG", Path(__file__).resolve().parent.parent / "config.yaml"))
cfg = yaml.safe_load(CONFIG_PATH.read_text())
RTSP_URL = os.environ.get("YOLO_RTSP_URL", cfg["rtsp_url"])


class Pipeline(threading.Thread):
    """Reads frames, runs detection, keeps the latest annotated JPEG."""

    def __init__(self):
        super().__init__(daemon=True, name="pipeline")
        self.reader = RtspReader(RTSP_URL)
        speed = None
        marks_path = Path(__file__).resolve().parent.parent / "operator_marks.json"
        calib_path = Path(__file__).resolve().parent.parent / "calibration.json"
        if marks_path.exists():
            speed = SpeedEstimator(
                marks_path=str(marks_path),
                calib_path=str(calib_path) if calib_path.exists() else None,
            )
            if speed.ready:
                log.info("P1–P4 marks speed enabled (%s)", marks_path)
            else:
                log.warning(
                    "operator_marks.json present but needs ≥2 points with metres (%s)",
                    marks_path,
                )
        else:
            log.warning("operator_marks.json not found; speed estimation disabled")
        self.detector = VehicleDetector(
            cfg["model"], cfg["classes"], cfg["confidence"], cfg["imgsz"],
            speed_estimator=speed,
            guide_lines=[],  # red stripe guides retired; use /calibration marks
            marks_path=str(marks_path),
        )
        self.marks_path = marks_path
        self.speed = speed
        log_dir = os.environ.get("YOLO_LOG_DIR", "/opt/yolo/logs")
        mot_client = MotClient.from_env()
        self.mot = MotChecker(mot_client, log_dir)
        if mot_client is None:
            log.warning("MOT credentials not set; MOT checks disabled")
        else:
            log.info("MOT History checks enabled")
        self.platelog = PlateLog(log_dir, mot_checker=self.mot)

        def _plate_band():
            if self.speed is not None and self.speed.ready:
                return self.speed.plate_band
            return (8.0, 16.0)

        def _snap_y():
            if self.speed is not None and self.speed.ready:
                return self.speed.snapshot_target_y
            return 11.0

        def _on_vehicle_done(summary: dict):
            mph = summary.get("speed_mph_best")
            if mph is None:
                mph = summary.get("speed_mph_median")
            if mph is not None and summary.get("track_id") is not None:
                self.platelog.note_pass_speed(int(summary["track_id"]), float(mph))

        self.vehlog = VehicleLog(
            log_dir,
            snapshot_target_fn=_snap_y,
            on_finalize=_on_vehicle_done,
        )
        self.plates = PlateOcrService(
            on_hit=self.platelog.record,
            plate_band_fn=_plate_band,
        )
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_id = 0
        self.detections = 0
        self._times: deque[float] = deque(maxlen=50)

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    def run(self) -> None:
        self.reader.start()
        out_w = cfg["output_width"]
        quality = [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]]
        frame_id = 0
        while True:
            frame, frame_id = self.reader.get_frame(frame_id)
            if frame is None:
                continue
            annotated, tracks = self.detector.process(frame)
            self.detections = len(tracks)
            # OCR uses the full-res frame (before overlay downscale).
            self.plates.maybe_submit(frame, tracks)
            h, w = annotated.shape[:2]
            if w > out_w:
                annotated = cv2.resize(annotated, (out_w, int(h * out_w / w)))
            ok, buf = cv2.imencode(".jpg", annotated, quality)
            if not ok:
                continue
            jpeg = buf.tobytes()
            self.vehlog.update(tracks, jpeg)
            for tr in tracks:
                tid = tr.get("id")
                obs = tr.get("obs") or {}
                mph = obs.get("mph")
                if tid is not None and mph is not None:
                    self.platelog.update_mph(int(tid), float(mph))
            with self._cond:
                self._jpeg = jpeg
                self._jpeg_id += 1
                self._cond.notify_all()
            self._times.append(time.time())

    def get_jpeg(self, last_id: int, timeout: float = 5.0):
        with self._cond:
            if self._jpeg_id == last_id:
                self._cond.wait(timeout)
            if self._jpeg_id == last_id or self._jpeg is None:
                return None, last_id
            return self._jpeg, self._jpeg_id


pipeline = Pipeline()
app = FastAPI(title="yolo car stream")

# Optional HTTP basic auth: set YOLO_AUTH=user:password to require a login.
AUTH = os.environ.get("YOLO_AUTH", "")


@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if AUTH:
        header = request.headers.get("authorization", "")
        expected = "Basic " + base64.b64encode(AUTH.encode()).decode()
        if not secrets.compare_digest(header, expected):
            return Response(
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="car stream"'},
            )
    return await call_next(request)


@app.on_event("startup")
def _startup() -> None:
    pipeline.plates.start()
    pipeline.start()


@app.on_event("shutdown")
def _shutdown() -> None:
    pipeline.plates.stop()


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Car detection - live</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh;
         display: flex; flex-direction: column; }
  header { padding: 12px 18px; border-bottom: 1px solid #222;
           display: flex; justify-content: space-between; align-items: baseline; }
  h1 { font-size: 17px; margin: 0; font-weight: 600; }
  #health { font-size: 12px; color: #9aa4ad; font-variant-numeric: tabular-nums; }
  .layout { flex: 1; display: flex; min-height: 0; }
  .feed { flex: 1; min-width: 0; display: flex; flex-direction: column;
          border-right: 1px solid #222; background: #0a0b0c; }
  .feed-inner { flex: 1; display: flex; align-items: flex-start; justify-content: flex-start;
                padding: 12px; overflow: hidden; }
  .feed img { max-width: 100%; max-height: 100%; width: auto; height: auto;
              border-radius: 6px; box-shadow: 0 4px 24px rgba(0,0,0,.45); }
  .panel { flex: 1; min-width: 0; overflow-y: auto; padding: 16px 20px 24px; }
  .panel h2 { font-size: 15px; margin: 0 0 4px; font-weight: 600; }
  .sub { font-size: 12px; color: #9aa4ad; margin-bottom: 18px; }
  .big { font-size: 42px; font-weight: 700; font-variant-numeric: tabular-nums;
         line-height: 1; margin: 4px 0 20px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 22px; }
  .card { background: #181a1c; border: 1px solid #2a2d30; border-radius: 8px;
          padding: 12px 14px; }
  .card .label { font-size: 11px; color: #9aa4ad; text-transform: uppercase;
                 letter-spacing: .04em; margin-bottom: 6px; }
  .card .val { font-size: 26px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .card.warn .val { color: #f0a050; }
  .card.hot .val { color: #f07070; }
  section { margin-bottom: 22px; }
  section h3 { font-size: 12px; color: #9aa4ad; text-transform: uppercase;
               letter-spacing: .04em; margin: 0 0 10px; font-weight: 500; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #222; }
  th { color: #9aa4ad; font-size: 11px; font-weight: 500; text-transform: uppercase; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .plate { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
           font-weight: 700; letter-spacing: .04em; }
  .mot-ok { color: #6dca8c; }
  .mot-bad { color: #f07070; }
  .mot-skip { color: #9aa4ad; }
  .plate-thumb { width: 72px; height: 48px; object-fit: cover; border-radius: 4px;
                 vertical-align: middle; border: 1px solid #2a2d30; }
  a.plate-snap { color: inherit; text-decoration: none; }
  a.plate-snap:hover .plate-thumb { border-color: #f07070; }
  .latest { background: #181a1c; border: 1px solid #2a2d30; border-radius: 8px;
            padding: 12px 14px; font-size: 13px; line-height: 1.5; }
  .latest .muted, .muted { color: #9aa4ad; }
  @media (max-width: 900px) {
    .layout { flex-direction: column; }
    .feed { border-right: none; border-bottom: 1px solid #222; min-height: 45vh; }
  }
</style>
</head>
<body>
<header>
  <h1>Car detection &mdash; live</h1>
  <div style="display:flex;gap:14px;align-items:baseline">
    <a href="/calibration" style="color:#9aa4ad;text-decoration:none;font-size:12px">calibration</a>
    <a href="/cars-with-issues" style="color:#9aa4ad;text-decoration:none;font-size:12px">Cars with issues</a>
    <a href="/logs" style="color:#9aa4ad;text-decoration:none;font-size:12px">vehicle logs</a>
    <div id="health">connecting&hellip;</div>
  </div>
</header>
<div class="layout">
  <section class="feed">
    <div class="feed-inner">
      <img src="/video" alt="live stream">
    </div>
  </section>
  <aside class="panel">
    <h2>Today&rsquo;s traffic</h2>
    <div class="sub" id="dayLabel">&mdash;</div>
    <div class="big" id="total">—</div>
    <section>
      <h3>Last plates</h3>
      <table>
        <thead>
          <tr><th></th><th>Plate</th><th>Car</th><th>mph</th><th>MOT</th><th>When</th></tr>
        </thead>
        <tbody id="plates">
          <tr><td colspan="6" class="muted">Waiting for reads&hellip;</td></tr>
        </tbody>
      </table>
    </section>
    <div class="grid">
      <div class="card"><div class="label">Up to 35 mph</div><div class="val" id="s35">—</div></div>
      <div class="card warn"><div class="label">Over 35 mph</div><div class="val" id="o35">—</div></div>
      <div class="card warn"><div class="label">Over 40 mph</div><div class="val" id="o40">—</div></div>
      <div class="card hot"><div class="label">Over 50 mph</div><div class="val" id="o50">—</div></div>
    </div>
    <section>
      <h3>Direction</h3>
      <table><tbody id="dirs"></tbody></table>
    </section>
    <section>
      <h3>Vehicle type</h3>
      <table><tbody id="types"></tbody></table>
    </section>
    <section>
      <h3>MOT (lookups today)</h3>
      <div class="grid" id="motGrid">
        <div class="card"><div class="label">Checked</div><div class="val" id="motChecked">—</div></div>
        <div class="card"><div class="label">Valid</div><div class="val" id="motValid">—</div></div>
        <div class="card warn"><div class="label">Not valid</div><div class="val" id="motBad">—</div></div>
        <div class="card"><div class="label">Not found</div><div class="val" id="motMissing">—</div></div>
      </div>
      <div class="sub" id="motNote" style="margin-top:-8px"></div>
    </section>
    <section>
      <h3>Latest pass</h3>
      <div class="latest" id="latest">No vehicles yet today.</div>
    </section>
  </aside>
</div>
<script>
function fmtTime(iso) {
  if (!iso) return '—';
  return iso.replace('T', ' ').replace(/[+\\-]\\d\\d:\\d\\d$/, '');
}

function fillTable(el, counts) {
  const keys = Object.keys(counts || {}).sort((a, b) => counts[b] - counts[a]);
  if (!keys.length) {
    el.innerHTML = '<tr><td class="muted">—</td><td class="num">0</td></tr>';
    return;
  }
  el.innerHTML = keys.map(k =>
    `<tr><td>${k}</td><td class="num">${counts[k]}</td></tr>`
  ).join('');
}

function renderPlates(items) {
  const el = document.getElementById('plates');
  if (!items || !items.length) {
    el.innerHTML = '<tr><td colspan="6" class="muted">Waiting for reads…</td></tr>';
    return;
  }
  el.innerHTML = items.slice(0, 5).map(p => {
    const mot = p.mot_status || '—';
    let motCls = 'mot-skip';
    if (mot === 'valid') motCls = 'mot-ok';
    else if (mot === 'not_valid' || mot === 'not_found') motCls = 'mot-bad';
    const spd = p.mph != null && p.mph !== '' ? Number(p.mph).toFixed(1) : '—';
    const isIssue = mot === 'not_valid' || mot === 'not_found';
    let thumb = '<td class="muted">—</td>';
    if (p.snapshot) {
      const href = '/plates/snapshot/' + encodeURIComponent(p.snapshot);
      thumb = `<td><a class="plate-snap" href="${href}" target="_blank" rel="noopener" title="Open snapshot">` +
        `<img class="plate-thumb" src="${href}" alt="${p.plate || p.cls || 'vehicle'}"></a></td>`;
    }
    const plateCell = (p.snapshot && isIssue)
      ? `<a class="plate plate-snap" href="/plates/snapshot/${encodeURIComponent(p.snapshot)}" target="_blank" rel="noopener">${p.plate || '—'}</a>`
      : `<span class="plate">${p.plate || '—'}</span>`;
    return `<tr>
      ${thumb}
      <td>${plateCell}</td>
      <td>${p.cls || 'car'} #${p.track_id}</td>
      <td class="num">${spd}</td>
      <td class="${motCls}">${mot}</td>
      <td class="muted">${fmtTime(p.time)}</td>
    </tr>`;
  }).join('');
}

function renderLatest(v) {
  const el = document.getElementById('latest');
  if (!v) {
    el.textContent = 'No vehicles yet today.';
    return;
  }
  const spd = v.speed_mph_best != null ? `${v.speed_mph_best} mph` : 'no speed';
  const pos = v.snap_pos != null ? `@${v.snap_pos}` : '';
  el.innerHTML =
    `<strong>${v.cls || 'vehicle'} #${v.track_id}</strong> &middot; ${v.direction || '—'}<br>` +
    `<span class="muted">${fmtTime(v.time)}</span><br>` +
    `${spd}${pos ? ' &middot; ' + pos : ''}`;
}

async function pollHealth() {
  try {
    const r = await fetch('/health');
    const s = await r.json();
    document.getElementById('health').textContent =
      `${s.pipeline_fps.toFixed(1)} fps | ${s.detections} on screen | camera ${s.camera_connected ? 'online' : 'OFFLINE'}` +
      (s.plates && s.plates.alive ? ` | OCR ${s.plates.hits}/${s.plates.submitted}` : ' | OCR off');
  } catch (e) {
    document.getElementById('health').textContent = 'server unreachable';
  }
  setTimeout(pollHealth, 2000);
}

async function pollStats() {
  try {
    const r = await fetch('/api/stats/today');
    const d = await r.json();
    document.getElementById('dayLabel').textContent =
      `${d.date} · ${d.with_speed} with speed · ${d.no_speed} no speed` +
      (d.active_tracks ? ` · ${d.active_tracks} active` : '');
    document.getElementById('total').textContent = d.total;
    document.getElementById('s35').textContent = d.speed.up_to_35;
    document.getElementById('o35').textContent = d.speed.over_35;
    document.getElementById('o40').textContent = d.speed.over_40;
    document.getElementById('o50').textContent = d.speed.over_50;
    fillTable(document.getElementById('dirs'), d.direction);
    fillTable(document.getElementById('types'), d.by_class);
    renderLatest(d.latest);
    renderPlates(d.plates);
    const m = d.mot || {};
    document.getElementById('motChecked').textContent = m.enabled ? (m.checked ?? 0) : '—';
    document.getElementById('motValid').textContent = m.enabled ? (m.valid ?? 0) : '—';
    document.getElementById('motBad').textContent = m.enabled ? (m.not_valid ?? 0) : '—';
    document.getElementById('motMissing').textContent = m.enabled ? (m.not_found ?? 0) : '—';
    const note = document.getElementById('motNote');
    if (!m.enabled) {
      note.textContent = 'MOT API not configured';
    } else {
      const bits = [];
      if (m.errors) bits.push(`${m.errors} lookup error(s)`);
      if (m.skipped_duplicate) bits.push(`${m.skipped_duplicate} duplicate skip(s)`);
      const prefix = bits.length ? bits.join(' · ') + ' · ' : '';
      const today = d.date || '';
      note.innerHTML = prefix +
        `<a href="/cars-with-issues/${today}" style="color:#9aa4ad">today's cars with issues</a>`;
    }
  } catch (e) { /* keep last values */ }
  setTimeout(pollStats, 2000);
}

pollHealth();
pollStats();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


@app.get("/vehicles")
def vehicles(limit: int = 50):
    return JSONResponse({"vehicles": pipeline.vehlog.summaries(limit)})


@app.get("/api/stats/today")
def api_stats_today():
    stats = pipeline.vehlog.today_stats()
    stats["mot"] = pipeline.mot.today_stats()
    stats["plates"] = pipeline.platelog.recent(5)
    return JSONResponse(stats)


@app.get("/api/plates/recent")
def api_plates_recent(limit: int = 5):
    return JSONResponse({"plates": pipeline.platelog.recent(limit)})


@app.get("/plates/snapshot/{name}")
def plate_snapshot(name: str):
    p = pipeline.platelog.snapshot_path(name)
    if p is None:
        # Allow serving vehlog evidence for the same filename.
        p = pipeline.vehlog.snapshot_path(name)
    if p is None:
        return Response(status_code=404)
    return FileResponse(p, media_type="image/jpeg")


@app.post("/api/mot/check")
async def api_mot_check(request: Request):
    """Ephemeral MOT check: body {\"registrationNumber\":\"AB12CDE\"}.

    Increments today's aggregate counters once per plate; never logs the plate.
    Response omits the registration.
    """
    if not pipeline.mot.enabled:
        return JSONResponse({"ok": False, "error": "mot_not_configured"}, status_code=503)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)
    raw = body.get("registrationNumber") or body.get("registration") or ""
    if not isinstance(raw, str) or not raw.strip():
        return JSONResponse({"ok": False, "error": "missing_registration"}, status_code=400)
    result = pipeline.mot.check(raw)
    return JSONResponse({
        "ok": result.status not in ("error",),
        "status": result.status,
        "expiry_date": result.expiry_date,
        "test_result": result.test_result,
        "detail": result.detail,
        "mot": pipeline.mot.today_stats(),
    })


@app.get("/vehicles/snapshot/{name}")
def vehicle_snapshot(name: str):
    p = pipeline.vehlog.snapshot_path(name)
    if p is None:
        return Response(status_code=404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/vehicles/thumb/{name}")
def vehicle_thumb(name: str):
    p = pipeline.vehlog.thumbnail_path(name)
    if p is None:
        return Response(status_code=404)
    return FileResponse(p, media_type="image/jpeg")


LOGS_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vehicle logs</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh; }
  header { padding: 14px 20px; display: flex; justify-content: space-between;
           align-items: baseline; border-bottom: 1px solid #222; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  a { color: #9aa4ad; text-decoration: none; }
  a:hover { color: #e6e6e6; }
  main { padding: 20px; max-width: 720px; margin: 0 auto; }
  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #222; }
  th { color: #9aa4ad; font-size: 12px; font-weight: 500; text-transform: uppercase; }
  td.num { font-variant-numeric: tabular-nums; text-align: right; }
  tr:hover td { background: #181a1c; }
  .empty { color: #9aa4ad; padding: 40px 0; text-align: center; }
</style>
</head>
<body>
<header>
  <h1>Vehicle logs</h1>
  <div style="display:flex;gap:14px">
    <a href="/cars-with-issues">Cars with issues</a>
    <a href="/">live stream</a>
  </div>
</header>
<main>
  <table>
    <thead><tr><th>Date</th><th class="num">Vehicles</th></tr></thead>
    <tbody id="days"></tbody>
  </table>
  <div id="empty" class="empty" hidden>No days logged yet.</div>
</main>
<script>
async function load() {
  const r = await fetch('/api/logs');
  const data = await r.json();
  const tbody = document.getElementById('days');
  if (!data.days.length) {
    document.getElementById('empty').hidden = false;
    return;
  }
  tbody.innerHTML = data.days.map(d =>
    `<tr><td><a href="/logs/${d.date}">${d.date}</a></td>` +
    `<td class="num">${d.count}</td></tr>`
  ).join('');
}
load();
</script>
</body>
</html>"""


LOGS_DAY_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vehicles</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh; }
  header { padding: 14px 20px; display: flex; justify-content: space-between;
           align-items: baseline; border-bottom: 1px solid #222; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  .meta { font-size: 13px; color: #9aa4ad; }
  a { color: #9aa4ad; text-decoration: none; }
  a:hover { color: #e6e6e6; }
  main { padding: 16px; max-width: 1100px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; }
  .tile { background: #181a1c; border-radius: 8px; overflow: hidden; cursor: pointer;
          border: 1px solid transparent; }
  .tile:hover { border-color: #3a3f44; }
  .tile img { display: block; width: 100%; aspect-ratio: 4/3; object-fit: cover;
              background: #0c0d0e; }
  .tile .cap { padding: 6px 8px; font-size: 12px; font-variant-numeric: tabular-nums;
               color: #c8cdd2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .empty { color: #9aa4ad; padding: 40px 0; text-align: center; }
  dialog { border: none; border-radius: 10px; padding: 0; max-width: min(920px, 96vw);
           background: #181a1c; color: #e6e6e6; }
  dialog::backdrop { background: rgba(0,0,0,.65); }
  .dlg { display: grid; grid-template-columns: 1.4fr 1fr; gap: 0; }
  .dlg img { width: 100%; display: block; background: #0c0d0e; max-height: 70vh; object-fit: contain; }
  .dlg .side { padding: 18px; display: flex; flex-direction: column; gap: 8px; }
  .dlg h2 { margin: 0; font-size: 16px; }
  .dlg .row { font-size: 14px; color: #c8cdd2; }
  .dlg .label { color: #9aa4ad; font-size: 12px; text-transform: uppercase; }
  .dlg button { margin-top: auto; align-self: start; background: #2a2e32; color: #e6e6e6;
                border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; }
  .dlg button:hover { background: #3a3f44; }
  @media (max-width: 700px) {
    .dlg { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Vehicles &mdash; <span id="dateLabel"></span></h1>
    <div class="meta" id="meta"></div>
  </div>
  <a href="/logs">&larr; all days</a>
</header>
<main id="list"><div class="empty">Loading&hellip;</div></main>
<dialog id="dlg">
  <div class="dlg">
    <img id="dlgImg" alt="">
    <div class="side">
      <h2 id="dlgTitle"></h2>
      <div><div class="label">Time</div><div class="row" id="dlgTime"></div></div>
      <div><div class="label">Direction</div><div class="row" id="dlgDir"></div></div>
      <div><div class="label">Speed</div><div class="row" id="dlgSpeed"></div></div>
      <div><div class="label">Samples</div><div class="row" id="dlgSamples"></div></div>
      <div><div class="label">Distance range</div><div class="row" id="dlgRange"></div></div>
      <div><div class="label">Snap pixel (bottom-centre)</div><div class="row" id="dlgPx"></div></div>
      <div><div class="label">Snap stripe position</div><div class="row" id="dlgWorld"></div></div>
      <a id="dlgFull" href="#" target="_blank">Open full image</a>
      <button type="button" id="dlgClose">Close</button>
    </div>
  </div>
</dialog>
<script>
const day = location.pathname.split('/').pop();
document.getElementById('dateLabel').textContent = day;
document.title = 'Vehicles — ' + day;

const dlg = document.getElementById('dlg');
document.getElementById('dlgClose').onclick = () => dlg.close();
dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });

function fmtTime(iso) {
  if (!iso) return '—';
  return iso.replace('T', ' ').replace(/[+-]\\d\\d:\\d\\d$/, '').replace('Z', '');
}

function openDetail(v) {
  document.getElementById('dlgTitle').textContent =
    `${v.cls || 'vehicle'} #${v.track_id}`;
  document.getElementById('dlgTime').textContent = fmtTime(v.time);
  document.getElementById('dlgDir').textContent = v.direction || '—';
  document.getElementById('dlgSpeed').textContent = v.speed_mph_best != null
    ? `${v.speed_mph_best} mph best estimate (${v.speed_mph_min}–${v.speed_mph_max})`
    : v.speed_mph_median != null
    ? `${v.speed_mph_median} mph median (${v.speed_mph_min}–${v.speed_mph_max})`
    : 'no speed';
  document.getElementById('dlgSamples').textContent = v.n_samples ?? '—';
  const yr = v.y_range_m;
  document.getElementById('dlgRange').textContent = yr
    ? `${yr[0].toFixed(1)} – ${yr[1].toFixed(1)} m`
    : '—';
  const px = v.snap_px;
  document.getElementById('dlgPx').textContent = px
    ? `(${px[0]}, ${px[1]}) on full-res frame`
    : '—';
  const wm = v.snap_pos != null ? v.snap_pos : v.snap_y_m;
  document.getElementById('dlgWorld').textContent = wm != null
    ? `@${Number(v.snap_pos).toFixed(2)} (${Number(v.snap_y_m).toFixed(1)} m along road)`
    : '—';
  const full = v.snapshot ? '/vehicles/snapshot/' + v.snapshot : '';
  const thumb = v.snapshot ? '/vehicles/thumb/' + v.snapshot : '';
  document.getElementById('dlgImg').src = full || thumb;
  const link = document.getElementById('dlgFull');
  if (full) { link.href = full; link.hidden = false; }
  else { link.hidden = true; }
  dlg.showModal();
}

async function load() {
  const r = await fetch('/api/logs/' + encodeURIComponent(day));
  if (r.status === 404) {
    document.getElementById('list').innerHTML = '<div class="empty">No log for this day.</div>';
    return;
  }
  const data = await r.json();
  document.getElementById('meta').textContent = data.count + ' vehicle(s)';
  if (!data.vehicles.length) {
    document.getElementById('list').innerHTML = '<div class="empty">No vehicles logged.</div>';
    return;
  }
  const list = document.getElementById('list');
  list.innerHTML = '<div class="grid" id="grid"></div>';
  const grid = document.getElementById('grid');
  // Render in chunks so the page stays responsive with hundreds of entries
  let i = 0;
  function chunk() {
    const end = Math.min(i + 40, data.vehicles.length);
    const frag = document.createDocumentFragment();
    for (; i < end; i++) {
      const v = data.vehicles[i];
      const tile = document.createElement('div');
      tile.className = 'tile';
      tile.title = fmtTime(v.time);
      const img = document.createElement('img');
      img.loading = 'lazy';
      img.alt = '#' + v.track_id;
      img.src = v.snapshot ? '/vehicles/thumb/' + v.snapshot : '';
      const cap = document.createElement('div');
      cap.className = 'cap';
      const t = fmtTime(v.time);
      cap.textContent = t.includes(' ') ? t.split(' ')[1] : t;
      tile.appendChild(img);
      tile.appendChild(cap);
      tile.onclick = () => openDetail(v);
      frag.appendChild(tile);
    }
    grid.appendChild(frag);
    if (i < data.vehicles.length) requestAnimationFrame(chunk);
  }
  chunk();
}
load().catch(e => {
  document.getElementById('list').innerHTML =
    '<div class="empty">Failed to load: ' + e + '</div>';
});
</script>
</body>
</html>"""


CARS_WITH_ISSUES_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cars with issues</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh; }
  header { padding: 14px 20px; display: flex; justify-content: space-between;
           align-items: baseline; border-bottom: 1px solid #222; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  a { color: #9aa4ad; text-decoration: none; }
  a:hover { color: #e6e6e6; }
  main { padding: 20px; max-width: 720px; margin: 0 auto; }
  .sub { color: #9aa4ad; font-size: 13px; margin: 0 0 16px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #222; }
  th { color: #9aa4ad; font-size: 12px; font-weight: 500; text-transform: uppercase; }
  td.num { font-variant-numeric: tabular-nums; text-align: right; }
  tr:hover td { background: #181a1c; }
  .empty { color: #9aa4ad; padding: 40px 0; text-align: center; }
</style>
</head>
<body>
<header>
  <h1>Cars with issues</h1>
  <a href="/">live stream</a>
</header>
<main>
  <p class="sub">Daily list of plates with not-valid MOT or not found in MOT History.</p>
  <table>
    <thead><tr><th>Date</th><th class="num">Issues</th></tr></thead>
    <tbody id="days"></tbody>
  </table>
  <div id="empty" class="empty" hidden>No cars with issues logged yet.</div>
</main>
<script>
async function load() {
  const r = await fetch('/api/cars-with-issues');
  const data = await r.json();
  const tbody = document.getElementById('days');
  if (!data.days.length) {
    document.getElementById('empty').hidden = false;
    return;
  }
  tbody.innerHTML = data.days.map(d =>
    `<tr><td><a href="/cars-with-issues/${d.date}">${d.date}</a></td>` +
    `<td class="num">${d.count}</td></tr>`
  ).join('');
}
load();
</script>
</body>
</html>"""


CARS_WITH_ISSUES_DAY_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cars with issues</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh; }
  header { padding: 14px 20px; display: flex; justify-content: space-between;
           align-items: baseline; border-bottom: 1px solid #222; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  .meta { font-size: 13px; color: #9aa4ad; }
  a { color: #9aa4ad; text-decoration: none; }
  a:hover { color: #e6e6e6; }
  main { padding: 16px; max-width: 1100px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }
  .tile { background: #181a1c; border-radius: 8px; overflow: hidden;
          border: 1px solid #2a2d30; display: block; color: inherit; }
  .tile:hover { border-color: #f07070; }
  .tile img { display: block; width: 100%; aspect-ratio: 4/3; object-fit: cover;
              background: #0c0d0e; }
  .tile .cap { padding: 8px 10px; font-size: 12px; line-height: 1.35; }
  .plate { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
           font-weight: 700; letter-spacing: .04em; font-size: 14px; }
  .bad { color: #f07070; }
  .muted { color: #9aa4ad; }
  .empty { color: #9aa4ad; padding: 40px 0; text-align: center; }
  .ph { aspect-ratio: 4/3; background: #0c0d0e; display: flex; align-items: center;
        justify-content: center; color: #555; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Cars with issues &mdash; <span id="dateLabel"></span></h1>
    <div class="meta" id="meta"></div>
  </div>
  <a href="/cars-with-issues">&larr; all days</a>
</header>
<main id="list"><div class="empty">Loading&hellip;</div></main>
<script>
const day = location.pathname.split('/').pop();
document.getElementById('dateLabel').textContent = day;
document.title = 'Cars with issues — ' + day;

function fmtTime(iso) {
  if (!iso) return '—';
  return iso.replace('T', ' ').replace(/[+\\-]\\d\\d:\\d\\d$/, '');
}

async function load() {
  const r = await fetch('/api/cars-with-issues/' + encodeURIComponent(day));
  if (!r.ok) {
    document.getElementById('list').innerHTML = '<div class="empty">No issues for this day.</div>';
    return;
  }
  const data = await r.json();
  document.getElementById('meta').textContent =
    data.count + ' plate' + (data.count === 1 ? '' : 's') +
    ' (not valid or not found, unique by plate)';
  if (!data.issues.length) {
    document.getElementById('list').innerHTML = '<div class="empty">No cars with issues this day.</div>';
    return;
  }
  document.getElementById('list').innerHTML =
    '<div class="grid">' + data.issues.map(p => {
      const href = p.snapshot
        ? '/plates/snapshot/' + encodeURIComponent(p.snapshot)
        : null;
      const img = href
        ? `<img src="${href}" alt="${p.plate}">`
        : '<div class="ph">no image</div>';
      const body =
        `<div class="cap">` +
        `<div class="plate">${p.plate || '—'}</div>` +
        `<div class="bad">${p.mot_status || '—'}</div>` +
        `<div class="muted">${p.cls || 'car'} #${p.track_id}` +
        (p.mph != null ? ` · ${p.mph} mph` : '') + `</div>` +
        `<div class="muted">${fmtTime(p.time)}</div>` +
        `</div>`;
      return href
        ? `<a class="tile" href="${href}" target="_blank" rel="noopener">${img}${body}</a>`
        : `<div class="tile">${img}${body}</div>`;
    }).join('') + '</div>';
}
load().catch(e => {
  document.getElementById('list').innerHTML =
    '<div class="empty">Failed to load: ' + e + '</div>';
});
</script>
</body>
</html>"""


CALIBRATION_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibration marks</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; height: 100vh;
         display: flex; flex-direction: column; overflow: hidden; }
  header { padding: 10px 16px; border-bottom: 1px solid #222;
           display: flex; justify-content: space-between; align-items: center;
           gap: 12px; flex-wrap: wrap; flex-shrink: 0; }
  h1 { font-size: 16px; margin: 0; font-weight: 600; }
  nav { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  nav a { color: #9aa4ad; text-decoration: none; font-size: 12px; }
  .toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
             padding: 8px 16px; border-bottom: 1px solid #222; flex-shrink: 0;
             background: #141618; }
  button, .btn {
    appearance: none; border: 1px solid #2a2d30; background: #1c1f22;
    color: #e6e6e6; border-radius: 6px; padding: 6px 11px; font-size: 12px;
    cursor: pointer; }
  button:hover { border-color: #4a5056; }
  button:disabled { opacity: .4; cursor: default; }
  button.active { background: #2a3a28; border-color: #4a8a50; color: #9fef9f; }
  button.primary { background: #2a4060; border-color: #4a70a0; }
  button.danger { background: #3a2020; border-color: #704040; }
  #status { font-size: 12px; color: #9aa4ad; margin-left: auto; }
  .main { flex: 1; display: flex; min-height: 0; }
  .stage-wrap { flex: 1; min-width: 0; position: relative; background: #0a0b0c;
                overflow: hidden; cursor: crosshair; }
  .stage-wrap.erase { cursor: cell; }
  .stage-wrap.panning { cursor: grabbing; }
  canvas { display: block; width: 100%; height: 100%; }
  .side { width: 280px; flex-shrink: 0; border-left: 1px solid #222;
          padding: 14px 16px; overflow-y: auto; background: #141618; }
  .side h2 { font-size: 12px; color: #9aa4ad; text-transform: uppercase;
             letter-spacing: .04em; margin: 0 0 10px; font-weight: 500; }
  .hint { font-size: 12px; color: #9aa4ad; line-height: 1.45; margin: 0 0 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 16px; }
  th, td { text-align: left; padding: 6px 4px; border-bottom: 1px solid #222; }
  th { color: #9aa4ad; font-size: 11px; font-weight: 500; }
  td.num { text-align: right; font-variant-numeric: tabular-nums;
           font-family: ui-monospace, Menlo, Consolas, monospace; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
            margin-right: 6px; vertical-align: middle; }
  .empty { color: #9aa4ad; font-size: 12px; }
  input.meters {
    width: 72px; background: #0f1113; border: 1px solid #2a2d30; color: #e6e6e6;
    border-radius: 4px; padding: 4px 6px; font-size: 13px;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, Menlo, Consolas, monospace; text-align: right;
  }
  input.meters:focus { outline: none; border-color: #4a70a0; }
  input.meters:disabled { opacity: .55; }
  td.at { color: #9aa4ad; font-size: 11px; }
  @media (max-width: 800px) {
    .main { flex-direction: column; }
    .side { width: 100%; border-left: none; border-top: 1px solid #222; max-height: 40vh; }
  }
</style>
</head>
<body>
<header>
  <h1>Calibration marks</h1>
  <nav>
    <a href="/">live</a>
    <a href="/cars-with-issues">Cars with issues</a>
    <a href="/logs">vehicle logs</a>
  </nav>
</header>
<div class="toolbar">
  <button type="button" id="btnRefresh">Refresh image</button>
  <button type="button" id="btnZoomIn">Zoom +</button>
  <button type="button" id="btnZoomOut">Zoom −</button>
  <button type="button" id="btnFit">Fit</button>
  <button type="button" id="btnUndo">Undo</button>
  <button type="button" id="btnErase">Erase</button>
  <button type="button" id="btnClear" class="danger">Clear</button>
  <button type="button" id="btnSave" class="primary">Save</button>
  <span id="status">Loading…</span>
</div>
<div class="main">
  <div class="stage-wrap" id="stage">
    <canvas id="cv"></canvas>
  </div>
  <aside class="side">
    <h2>Points</h2>
    <p class="hint">Click to place up to 4 dots. Scroll to zoom; drag / middle-click to pan.
      Enter real-world length (metres, decimals OK) for each segment. P1 is at 0&nbsp;m;
      later points sit at the running sum of those segments.</p>
    <div id="pointsBox"><div class="empty">No points yet.</div></div>
    <h2>Segments</h2>
    <div id="distBox"><div class="empty">Need at least 2 points.</div></div>
  </aside>
</div>
<script>
const FULL_W = 2560, FULL_H = 1920;
const MAX_PTS = 4;
const COLORS = ['#ffa500', '#3cdc78', '#00b4ff', '#c850ff'];

const stage = document.getElementById('stage');
const canvas = document.getElementById('cv');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const btnErase = document.getElementById('btnErase');

let img = null;
let points = [];
let eraseMode = false;
let scale = 1;
let offsetX = 0, offsetY = 0;
let dragging = false;
let dragStart = null;
let spaceDown = false;
let dirty = false;

function setStatus(t) { statusEl.textContent = t; }

function authFetch(url, opts = {}) {
  return fetch(url, Object.assign({credentials: 'same-origin'}, opts));
}

function resizeCanvas() {
  const r = stage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(r.width * dpr));
  canvas.height = Math.max(1, Math.floor(r.height * dpr));
  canvas.style.width = r.width + 'px';
  canvas.style.height = r.height + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function fitToView() {
  if (!img) return;
  const r = stage.getBoundingClientRect();
  const pad = 12;
  const sx = (r.width - pad * 2) / img.width;
  const sy = (r.height - pad * 2) / img.height;
  scale = Math.min(sx, sy);
  offsetX = (r.width - img.width * scale) / 2;
  offsetY = (r.height - img.height * scale) / 2;
  draw();
}

function screenToImage(sx, sy) {
  return {
    x: (sx - offsetX) / scale,
    y: (sy - offsetY) / scale,
  };
}

function clampPoint(x, y) {
  return {
    x: Math.max(0, Math.min(FULL_W - 1, Math.round(x))),
    y: Math.max(0, Math.min(FULL_H - 1, Math.round(y))),
  };
}

function draw() {
  const r = stage.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  ctx.fillStyle = '#0a0b0c';
  ctx.fillRect(0, 0, r.width, r.height);
  if (!img) return;

  ctx.save();
  ctx.translate(offsetX, offsetY);
  ctx.scale(scale, scale);
  ctx.imageSmoothingEnabled = scale < 2;
  ctx.drawImage(img, 0, 0);

  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i], b = points[i + 1];
    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.lineWidth = 2 / scale;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  points.forEach((p, i) => {
    const color = COLORS[i % COLORS.length];
    const rDot = Math.max(6, 10 / scale);
    ctx.beginPath();
    ctx.arc(p.x, p.y, rDot, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, 2 / scale);
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.font = `bold ${Math.max(12, 16 / scale)}px system-ui,sans-serif`;
    ctx.fillText(p.label || ('P' + (i + 1)), p.x + rDot + 4, p.y - 4);
  });
  ctx.restore();
  renderSide();
}

function dist(a, b) {
  const dx = a.x - b.x, dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function segmentM(i) {
  if (i <= 0) return 0;
  const v = Number(points[i].segment_m);
  return Number.isFinite(v) ? v : 0;
}

function cumulativeM(i) {
  let s = 0;
  for (let j = 1; j <= i; j++) s += segmentM(j);
  return s;
}

function fmtM(v) {
  if (!Number.isFinite(v)) return '—';
  const t = Math.round(v * 1000) / 1000;
  return String(t);
}

function onSegmentInput(i, raw) {
  const v = parseFloat(String(raw).replace(',', '.'));
  if (!Number.isFinite(v) || v < 0) return;
  points[i].segment_m = v;
  dirty = true;
  // refresh cumulative column without rebuilding inputs (keeps focus)
  const els = document.querySelectorAll('[data-cum]');
  els.forEach(el => {
    const idx = Number(el.getAttribute('data-cum'));
    el.textContent = fmtM(cumulativeM(idx)) + ' m';
  });
  setStatus('Unsaved metre edit');
}

function renderSide() {
  const box = document.getElementById('pointsBox');
  const dbox = document.getElementById('distBox');
  if (!points.length) {
    box.innerHTML = '<div class="empty">No points yet.</div>';
  } else {
    box.innerHTML =
      '<table><thead><tr><th>#</th><th>X</th><th>Y</th><th>At</th></tr></thead><tbody>' +
      points.map((p, i) =>
        '<tr><td><span class="swatch" style="background:' + COLORS[i] + '"></span>' +
        (p.label || ('P' + (i + 1))) +
        '</td><td class="num">' + p.x + '</td><td class="num">' + p.y +
        '</td><td class="num at" data-cum="' + i + '">' + fmtM(cumulativeM(i)) +
        ' m</td></tr>'
      ).join('') + '</tbody></table>';
  }
  if (points.length < 2) {
    dbox.innerHTML = '<div class="empty">Need at least 2 points to set segment metres.</div>';
  } else {
    const rows = [];
    for (let i = 0; i < points.length - 1; i++) {
      const next = i + 1;
      const px = dist(points[i], points[next]);
      const val = points[next].segment_m;
      const shown = (val === '' || val == null || Number.isNaN(Number(val)))
        ? ''
        : String(val);
      rows.push(
        '<tr><td>' + (points[i].label || ('P' + (i + 1))) + ' → ' +
        (points[next].label || ('P' + (next + 1))) +
        '<div class="at">' + px.toFixed(1) + ' px</div></td>' +
        '<td class="num"><input class="meters" type="number" min="0" step="0.1" ' +
        'inputmode="decimal" data-seg="' + next + '" value="' + shown +
        '" title="Metres from previous point"> m</td></tr>'
      );
    }
    dbox.innerHTML =
      '<table><thead><tr><th>Segment</th><th>Metres</th></tr></thead><tbody>' +
      rows.join('') + '</tbody></table>' +
      '<p class="hint" style="margin-top:10px">P1 = 0 m. Each field is the length of that hop; ' +
      '“At” above is the cumulative chain distance.</p>';
    dbox.querySelectorAll('input.meters').forEach(inp => {
      inp.addEventListener('input', () => {
        onSegmentInput(Number(inp.getAttribute('data-seg')), inp.value);
      });
      inp.addEventListener('change', () => {
        const i = Number(inp.getAttribute('data-seg'));
        const v = parseFloat(String(inp.value).replace(',', '.'));
        if (!Number.isFinite(v) || v < 0) {
          inp.value = points[i].segment_m != null ? String(points[i].segment_m) : '';
          return;
        }
        points[i].segment_m = Math.round(v * 1000) / 1000;
        inp.value = String(points[i].segment_m);
        dirty = true;
        renderSide();
        setStatus('Segment metres set');
      });
    });
  }
  document.getElementById('btnUndo').disabled = !points.length;
  document.getElementById('btnClear').disabled = !points.length;
  document.getElementById('btnSave').disabled = !dirty && points.length === 0;
}

function localPos(e) {
  const r = canvas.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

function nearestPointIndex(ix, iy, maxDistPx) {
  let best = -1, bestD = maxDistPx;
  for (let i = 0; i < points.length; i++) {
    const d = Math.hypot(points[i].x - ix, points[i].y - iy);
    if (d < bestD) { bestD = d; best = i; }
  }
  return best;
}

stage.addEventListener('pointerdown', e => {
  if (e.button === 1 || e.button === 2 || spaceDown || e.altKey) {
    dragging = true;
    stage.classList.add('panning');
    dragStart = { x: e.clientX, y: e.clientY, ox: offsetX, oy: offsetY };
    stage.setPointerCapture(e.pointerId);
    e.preventDefault();
    return;
  }
  if (e.button !== 0 || !img) return;
  const p = localPos(e);
  const im = screenToImage(p.x, p.y);
  if (im.x < 0 || im.y < 0 || im.x >= img.width || im.y >= img.height) return;

  if (eraseMode) {
    const hit = nearestPointIndex(im.x, im.y, 24 / scale);
    if (hit >= 0) {
      points.splice(hit, 1);
      points.forEach((pt, i) => {
        pt.label = 'P' + (i + 1);
        if (i === 0) pt.segment_m = 0;
      });
      dirty = true;
      draw();
      setStatus('Removed point · ' + points.length + '/' + MAX_PTS);
    }
    return;
  }

  if (points.length >= MAX_PTS) {
    setStatus('Already have ' + MAX_PTS + ' points — undo or erase first');
    return;
  }
  const c = clampPoint(
    im.x * (FULL_W / img.width),
    im.y * (FULL_H / img.height)
  );
  // Prefer storing in snapshot pixel space if image is already full-res
  const store = img.width === FULL_W && img.height === FULL_H
    ? clampPoint(im.x, im.y)
    : c;
  points.push({
    label: 'P' + (points.length + 1),
    x: store.x,
    y: store.y,
    segment_m: points.length === 0 ? 0 : null,
  });
  dirty = true;
  draw();
  setStatus('Placed ' + points[points.length - 1].label + ' · ' + points.length + '/' + MAX_PTS);
});

stage.addEventListener('pointermove', e => {
  if (!dragging || !dragStart) return;
  offsetX = dragStart.ox + (e.clientX - dragStart.x);
  offsetY = dragStart.oy + (e.clientY - dragStart.y);
  draw();
});

stage.addEventListener('pointerup', e => {
  if (dragging) {
    dragging = false;
    dragStart = null;
    stage.classList.remove('panning');
    try { stage.releasePointerCapture(e.pointerId); } catch (_) {}
  }
});

stage.addEventListener('contextmenu', e => e.preventDefault());

stage.addEventListener('wheel', e => {
  if (!img) return;
  e.preventDefault();
  const p = localPos(e);
  const before = screenToImage(p.x, p.y);
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  scale = Math.max(0.05, Math.min(20, scale * factor));
  offsetX = p.x - before.x * scale;
  offsetY = p.y - before.y * scale;
  draw();
}, { passive: false });

window.addEventListener('keydown', e => {
  if (e.code === 'Space') { spaceDown = true; e.preventDefault(); }
  if (e.key === 'e' || e.key === 'E') toggleErase();
});
window.addEventListener('keyup', e => {
  if (e.code === 'Space') spaceDown = false;
});

function toggleErase() {
  eraseMode = !eraseMode;
  btnErase.classList.toggle('active', eraseMode);
  stage.classList.toggle('erase', eraseMode);
  setStatus(eraseMode ? 'Erase mode — click a dot' : 'Place mode');
}

document.getElementById('btnErase').onclick = toggleErase;
document.getElementById('btnZoomIn').onclick = () => {
  const r = stage.getBoundingClientRect();
  const cx = r.width / 2, cy = r.height / 2;
  const before = screenToImage(cx, cy);
  scale = Math.min(20, scale * 1.25);
  offsetX = cx - before.x * scale;
  offsetY = cy - before.y * scale;
  draw();
};
document.getElementById('btnZoomOut').onclick = () => {
  const r = stage.getBoundingClientRect();
  const cx = r.width / 2, cy = r.height / 2;
  const before = screenToImage(cx, cy);
  scale = Math.max(0.05, scale / 1.25);
  offsetX = cx - before.x * scale;
  offsetY = cy - before.y * scale;
  draw();
};
document.getElementById('btnFit').onclick = fitToView;
document.getElementById('btnUndo').onclick = () => {
  if (!points.length) return;
  points.pop();
  dirty = true;
  draw();
  setStatus('Undo · ' + points.length + '/' + MAX_PTS);
};
document.getElementById('btnClear').onclick = () => {
  if (!points.length) return;
  if (!confirm('Clear all points?')) return;
  points = [];
  dirty = true;
  draw();
  setStatus('Cleared');
};
document.getElementById('btnRefresh').onclick = () => loadSnapshot(true);
document.getElementById('btnSave').onclick = saveMarks;

async function loadSnapshot(force) {
  setStatus('Loading snapshot…');
  const url = '/api/calibration/snapshot' + (force ? ('?t=' + Date.now()) : '');
  const r = await authFetch(url);
  if (!r.ok) throw new Error('snapshot HTTP ' + r.status);
  const blob = await r.blob();
  const bitmap = await createImageBitmap(blob);
  img = bitmap;
  if (img.width !== FULL_W || img.height !== FULL_H) {
    setStatus('Warning: snapshot is ' + img.width + '×' + img.height +
      ' (expected ' + FULL_W + '×' + FULL_H + ')');
  } else {
    setStatus('Snapshot ' + img.width + '×' + img.height);
  }
  fitToView();
}

async function loadMarks() {
  const r = await authFetch('/api/calibration/marks');
  if (!r.ok) throw new Error('marks HTTP ' + r.status);
  const data = await r.json();
  points = (data.points || []).slice(0, MAX_PTS).map((p, i) => {
    let seg = p.segment_m;
    if (seg == null && p.meters != null && i > 0) {
      // legacy/absolute: derive segment from cumulative metres
      const prev = i === 1 ? 0 : Number((data.points[i - 1] || {}).meters) || 0;
      seg = Number(p.meters) - prev;
    }
    if (i === 0) seg = 0;
    else if (seg == null || seg === '') seg = null;
    else {
      seg = Number(seg);
      if (!Number.isFinite(seg) || seg < 0) seg = null;
    }
    return {
      label: p.label || ('P' + (i + 1)),
      x: Math.round(Number(p.x)),
      y: Math.round(Number(p.y)),
      segment_m: seg,
    };
  });
  dirty = false;
  draw();
}

async function saveMarks() {
  setStatus('Saving…');
  for (let i = 1; i < points.length; i++) {
    const v = Number(points[i].segment_m);
    if (!Number.isFinite(v) || v < 0) {
      setStatus('Set metres for every segment before saving');
      return;
    }
  }
  let cum = 0;
  const body = {
    frame_size: [FULL_W, FULL_H],
    points: points.map((p, i) => {
      const segment_m = i === 0 ? 0 : Math.round(Number(p.segment_m) * 1000) / 1000;
      cum += segment_m;
      return {
        label: p.label || ('P' + (i + 1)),
        x: p.x,
        y: p.y,
        segment_m,
        meters: Math.round(cum * 1000) / 1000,
      };
    }),
  };
  const r = await authFetch('/api/calibration/marks', {
    method: 'PUT',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const t = await r.text();
    setStatus('Save failed: ' + t);
    return;
  }
  dirty = false;
  setStatus('Saved — check live feed for overlay dots');
  draw();
}

window.addEventListener('resize', resizeCanvas);
resizeCanvas();
Promise.all([loadSnapshot(false), loadMarks()])
  .then(() => setStatus(points.length
    ? ('Loaded ' + points.length + ' mark(s)')
    : 'Ready — click to place marks'))
  .catch(e => setStatus('Failed: ' + e));
</script>
</body>
</html>"""


@app.get("/calibration", response_class=HTMLResponse)
def calibration_page():
    return CALIBRATION_HTML


@app.get("/api/calibration/snapshot")
def api_calibration_snapshot():
    frame = pipeline.reader.peek()
    if frame is None:
        return Response("no frame yet", status_code=503)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return Response("encode failed", status_code=500)
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/calibration/marks")
def api_calibration_marks_get():
    path = pipeline.marks_path
    if not path.exists():
        return JSONResponse({"frame_size": [2560, 1920], "points": []})
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return JSONResponse({"frame_size": [2560, 1920], "points": []})
    return JSONResponse(data)


@app.put("/api/calibration/marks")
async def api_calibration_marks_put(request: Request):
    try:
        data = await request.json()
    except Exception:
        return Response("invalid JSON", status_code=400)
    pts = data.get("points")
    if not isinstance(pts, list) or len(pts) > 4:
        return Response("points must be a list of at most 4 items", status_code=400)
    clean = []
    cum = 0.0
    for i, p in enumerate(pts):
        try:
            x = float(p["x"])
            y = float(p["y"])
        except (KeyError, TypeError, ValueError):
            return Response(f"bad point at index {i}", status_code=400)
        if i == 0:
            segment_m = 0.0
        elif "segment_m" in p:
            try:
                segment_m = float(p["segment_m"])
            except (TypeError, ValueError):
                return Response(f"bad segment_m for point {i+1}", status_code=400)
            if segment_m < 0:
                return Response(f"segment_m must be >= 0 for point {i+1}", status_code=400)
        elif "meters" in p:
            try:
                segment_m = float(p["meters"]) - cum
            except (TypeError, ValueError):
                return Response(f"bad meters for point {i+1}", status_code=400)
            if segment_m < 0:
                return Response(f"meters not increasing at point {i+1}", status_code=400)
        else:
            return Response(f"segment_m required for point {i+1}", status_code=400)
        segment_m = round(float(segment_m), 3)
        cum = round(cum + segment_m, 3)
        clean.append({
            "label": str(p.get("label") or f"P{i+1}")[:8],
            "x": round(x, 1),
            "y": round(y, 1),
            "segment_m": segment_m,
            "meters": cum,
        })
    out = {
        "frame_size": [2560, 1920],
        "points": clean,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path = pipeline.marks_path
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    pipeline.detector._reload_marks(force=True)
    return JSONResponse(out)


@app.get("/logs", response_class=HTMLResponse)
def logs_index():
    return LOGS_INDEX_HTML


@app.get("/logs/{date}", response_class=HTMLResponse)
def logs_day(date: str):
    if len(date) != 10 or date[4] != "-" or date[7] != "-":
        return Response("Use /logs/YYYY-MM-DD", status_code=400)
    return LOGS_DAY_HTML


@app.get("/api/logs")
def api_logs():
    return JSONResponse({"days": pipeline.vehlog.list_days()})


@app.get("/api/logs/{date}")
def api_logs_day(date: str):
    raw = date.replace("-", "")
    vehicles = pipeline.vehlog.day_vehicles(raw)
    if vehicles is None:
        return Response(status_code=404)
    return JSONResponse({"date": date, "count": len(vehicles), "vehicles": vehicles})


@app.get("/cars-with-issues", response_class=HTMLResponse)
def cars_with_issues_index():
    return CARS_WITH_ISSUES_INDEX_HTML


@app.get("/cars-with-issues/{date}", response_class=HTMLResponse)
def cars_with_issues_day(date: str):
    if len(date) != 10 or date[4] != "-" or date[7] != "-":
        return Response("Use /cars-with-issues/YYYY-MM-DD", status_code=400)
    return CARS_WITH_ISSUES_DAY_HTML


@app.get("/api/cars-with-issues")
def api_cars_with_issues():
    return JSONResponse({"days": pipeline.platelog.list_issue_days()})


@app.get("/api/cars-with-issues/{date}")
def api_cars_with_issues_day(date: str):
    raw = date.replace("-", "")
    if len(raw) != 8 or not raw.isdigit():
        return Response(status_code=400)
    issues = pipeline.platelog.day_issues(raw)
    return JSONResponse({"date": date, "count": len(issues), "issues": issues})


@app.get("/health")
def health():
    return JSONResponse({
        "camera_connected": pipeline.reader.connected,
        "last_frame_age_s": round(time.time() - pipeline.reader.last_frame_time, 2)
        if pipeline.reader.last_frame_time else None,
        "pipeline_fps": round(pipeline.fps, 2),
        "detections": pipeline.detections,
        "plates": pipeline.plates.stats(),
    })


def _mjpeg_generator():
    interval = 1.0 / cfg["output_fps"]
    last_id = 0
    while True:
        start = time.time()
        jpeg, last_id = pipeline.get_jpeg(last_id)
        if jpeg is None:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
               + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        elapsed = time.time() - start
        if elapsed < interval:
            time.sleep(interval - elapsed)


@app.get("/video")
def video():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
