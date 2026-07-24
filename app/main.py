"""FastAPI app serving the annotated live stream.

Endpoints:
    /               public daily traffic summary
    /trends         all-time traffic trends (public)
    /video          MJPEG stream of the annotated feed
    /health         JSON stats (fps, detections, stream state)
    /logs           daily vehicle log overview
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
from datetime import datetime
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
                if getattr(speed._ruler, "_legacy_points", False):
                    log.warning(
                        "operator_marks.json still uses point marks — "
                        "re-calibrate as cross-road lines at /calibration"
                    )
            else:
                log.warning(
                    "operator_marks.json present but needs ≥2 cross-road lines with metres (%s)",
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
            return (0.0, 3.0)

        def _snap_y():
            if self.speed is not None and self.speed.ready:
                return self.speed.snapshot_target_y
            return 0.0

        def _zone_bounds():
            if self.speed is not None and self.speed.ready:
                return self.speed.zone_bounds
            return None

        def _near_band():
            if self.speed is not None and self.speed.ready:
                return self.speed.near_speed_band
            return None

        def _on_vehicle_done(summary: dict):
            mph = summary.get("speed_mph_best")
            if mph is None:
                mph = summary.get("speed_mph_median")
            if mph is not None and summary.get("track_id") is not None:
                self.platelog.note_pass_speed(int(summary["track_id"]), float(mph))

        def _plate_lookup(track_id: int, t_first: float, t_last: float):
            return self.platelog.for_pass(int(track_id), float(t_first), float(t_last))

        self.vehlog = VehicleLog(
            log_dir,
            snapshot_target_fn=_snap_y,
            zone_bounds_fn=_zone_bounds,
            near_band_fn=_near_band,
            on_finalize=_on_vehicle_done,
            plate_lookup_fn=_plate_lookup,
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


PUBLIC_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traffic summary</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh; }
  header { padding: 16px 22px; border-bottom: 1px solid #222;
           display: flex; justify-content: space-between; align-items: baseline;
           gap: 16px; flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  header nav { display: flex; gap: 14px; align-items: baseline; }
  header nav a { color: #9aa4ad; font-size: 13px; text-decoration: none; }
  header nav a:hover { color: #e6e6e6; }
  #updated { font-size: 12px; color: #9aa4ad; font-variant-numeric: tabular-nums; }
  main { max-width: 920px; margin: 0 auto; padding: 22px 20px 40px; }
  .sub { font-size: 13px; color: #9aa4ad; margin: 0 0 18px; }
  .big { font-size: 48px; font-weight: 700; font-variant-numeric: tabular-nums;
         line-height: 1; margin: 0 0 6px; }
  .hero-stats { display: flex; flex-wrap: wrap; gap: 18px 28px; align-items: flex-end;
                margin: 0 0 22px; }
  .hero-stat .big { margin: 0 0 4px; }
  .hero-stat .caption { font-size: 13px; color: #9aa4ad; }
  .hero-stat.warn .big { color: #f0a050; }
  .peak { background: #181a1c; border: 1px solid #2a2d30; border-radius: 8px;
          padding: 14px 16px; margin: 0 0 22px; }
  .peak .label { font-size: 11px; color: #9aa4ad; text-transform: uppercase;
                 letter-spacing: .04em; margin-bottom: 6px; }
  .peak .val { font-size: 20px; font-weight: 600; }
  .peak .val span { color: #9aa4ad; font-weight: 500; font-size: 15px; }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;
          margin-bottom: 22px; }
  @media (min-width: 640px) {
    .grid { grid-template-columns: repeat(4, 1fr); }
  }
  .card { background: #181a1c; border: 1px solid #2a2d30; border-radius: 8px;
          padding: 12px 14px; }
  .card .label { font-size: 11px; color: #9aa4ad; text-transform: uppercase;
                 letter-spacing: .04em; margin-bottom: 6px; }
  .card .val { font-size: 26px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .card.warn .val { color: #f0a050; }
  .card.hot .val { color: #f07070; }
  section { margin-bottom: 26px; }
  section h2 { font-size: 12px; color: #9aa4ad; text-transform: uppercase;
               letter-spacing: .04em; margin: 0 0 10px; font-weight: 500; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid #222; }
  th { color: #9aa4ad; font-size: 11px; font-weight: 500; text-transform: uppercase; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr.peak-row td { background: #1a1e22; }
  .muted { color: #9aa4ad; }
  .note { font-size: 12px; color: #6b737a; margin-top: 28px; line-height: 1.5; }
</style>
</head>
<body>
<header>
  <h1>Traffic summary</h1>
  <nav>
    <a href="/trends">All-time trends</a>
    <div id="updated">updating&hellip;</div>
  </nav>
</header>
<main>
  <div class="sub" id="dayLabel">&mdash;</div>
  <div class="hero-stats">
    <div class="hero-stat">
      <div class="big" id="total">—</div>
      <div class="caption">vehicles today</div>
    </div>
    <div class="hero-stat warn">
      <div class="big" id="pctSpeed">—</div>
      <div class="caption">speeding (&gt;35 mph)</div>
    </div>
    <div class="hero-stat">
      <div class="big" id="avgSpeed">—</div>
      <div class="caption">average speed</div>
    </div>
  </div>

  <div class="peak" id="peakBox">
    <div class="label">Peak hour so far</div>
    <div class="val" id="peak">—</div>
  </div>

  <div class="grid">
    <div class="card"><div class="label">Up to 35 mph</div><div class="val" id="s35">—</div></div>
    <div class="card warn"><div class="label">Over 35 mph</div><div class="val" id="o35">—</div></div>
    <div class="card warn"><div class="label">Over 40 mph</div><div class="val" id="o40">—</div></div>
    <div class="card hot"><div class="label">Over 50 mph</div><div class="val" id="o50">—</div></div>
  </div>

  <section>
    <h2>Traffic by hour</h2>
    <table>
      <thead>
        <tr>
          <th>Hour</th>
          <th class="num">Total</th>
          <th class="num">&le;35</th>
          <th class="num">&gt;35</th>
          <th class="num">&gt;40</th>
          <th class="num">&gt;50</th>
        </tr>
      </thead>
      <tbody id="hours">
        <tr><td colspan="6" class="muted">Loading&hellip;</td></tr>
      </tbody>
    </table>
  </section>

  <section>
    <h2>Top makes (by avg speed)</h2>
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Make</th>
          <th class="num">n</th>
          <th class="num">Avg</th>
          <th class="num">Fastest</th>
        </tr>
      </thead>
      <tbody id="makes">
        <tr><td colspan="5" class="muted">Loading&hellip;</td></tr>
      </tbody>
    </table>
  </section>

  <section>
    <h2>Direction</h2>
    <table><tbody id="dirs"></tbody></table>
  </section>

  <section>
    <h2>Vehicle type</h2>
    <table><tbody id="types"></tbody></table>
  </section>

  <p class="note">Counts only. Individual vehicles are not shown on this page.</p>
</main>
<script>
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

function renderHours(hours, peakHour) {
  const el = document.getElementById('hours');
  if (!hours || !hours.length) {
    el.innerHTML = '<tr><td colspan="6" class="muted">No traffic yet today.</td></tr>';
    return;
  }
  el.innerHTML = hours.map(h => {
    const peak = peakHour != null && h.hour === peakHour ? ' peak-row' : '';
    return `<tr class="${peak}">
      <td>${h.label}</td>
      <td class="num">${h.total}</td>
      <td class="num">${h.up_to_35}</td>
      <td class="num">${h.over_35}</td>
      <td class="num">${h.over_40}</td>
      <td class="num">${h.over_50}</td>
    </tr>`;
  }).join('');
}

function renderMakes(items) {
  const el = document.getElementById('makes');
  if (!items || !items.length) {
    el.innerHTML = '<tr><td colspan="5" class="muted">No makes yet today.</td></tr>';
    return;
  }
  el.innerHTML = items.map((m, i) => {
    const avg = m.avg_mph != null ? Number(m.avg_mph).toFixed(1) : '—';
    const mx = m.max_mph != null ? Number(m.max_mph).toFixed(1) : '—';
    return `<tr>
      <td class="muted">${i + 1}</td>
      <td>${m.make || '—'}</td>
      <td class="num">${m.n ?? '—'}</td>
      <td class="num">${avg}</td>
      <td class="num">${mx}</td>
    </tr>`;
  }).join('');
}

async function poll() {
  try {
    const r = await fetch('/api/stats/public');
    const d = await r.json();
    document.getElementById('dayLabel').textContent =
      `${d.date} · ${d.with_speed} with speed · ${d.no_speed} no speed`;
    document.getElementById('total').textContent = d.total;
    document.getElementById('pctSpeed').textContent =
      d.pct_speeding != null ? Number(d.pct_speeding).toFixed(1) + '%' : '—';
    document.getElementById('avgSpeed').textContent =
      d.avg_mph != null ? Number(d.avg_mph).toFixed(1) + ' mph' : '—';
    document.getElementById('s35').textContent = d.speed.up_to_35;
    document.getElementById('o35').textContent = d.speed.over_35;
    document.getElementById('o40').textContent = d.speed.over_40;
    document.getElementById('o50').textContent = d.speed.over_50;
    const peak = d.peak_hour;
    document.getElementById('peak').innerHTML = peak
      ? `${peak.label} <span>· ${peak.total} vehicles</span>`
      : '—';
    fillTable(document.getElementById('dirs'), d.direction);
    fillTable(document.getElementById('types'), d.by_class);
    renderHours(d.hours, peak ? peak.hour : null);
    renderMakes(d.top_makes);
    const u = (d.updated || '').replace('T', ' ').replace(/[+\\-]\\d\\d:\\d\\d$/, '');
    document.getElementById('updated').textContent = u ? `Updated ${u}` : '';
  } catch (e) {
    document.getElementById('updated').textContent = 'update failed';
  }
  setTimeout(poll, 5000);
}
poll();
</script>
</body>
</html>"""


TRENDS_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traffic trends</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #101214; color: #e6e6e6;
         font-family: system-ui, sans-serif; min-height: 100vh; }
  header { padding: 16px 22px; border-bottom: 1px solid #222;
           display: flex; justify-content: space-between; align-items: baseline;
           gap: 16px; flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  header nav { display: flex; gap: 14px; align-items: baseline; }
  header nav a { color: #9aa4ad; font-size: 13px; text-decoration: none; }
  header nav a:hover { color: #e6e6e6; }
  #updated { font-size: 12px; color: #9aa4ad; font-variant-numeric: tabular-nums; }
  main { max-width: 980px; margin: 0 auto; padding: 22px 20px 48px; }
  .sub { font-size: 13px; color: #9aa4ad; margin: 0 0 18px; }
  .hero-stats { display: flex; flex-wrap: wrap; gap: 18px 28px; align-items: flex-end;
                margin: 0 0 22px; }
  .hero-stat .big { font-size: 40px; font-weight: 700; font-variant-numeric: tabular-nums;
                    line-height: 1; margin: 0 0 4px; }
  .hero-stat .caption { font-size: 13px; color: #9aa4ad; }
  .hero-stat.warn .big { color: #f0a050; }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;
          margin-bottom: 22px; }
  @media (min-width: 720px) {
    .grid { grid-template-columns: repeat(4, 1fr); }
    .grid-2 { grid-template-columns: 1fr 1fr; }
  }
  .grid-2 { display: grid; gap: 10px; margin-bottom: 22px; }
  .card { background: #181a1c; border: 1px solid #2a2d30; border-radius: 8px;
          padding: 12px 14px; }
  .card .label { font-size: 11px; color: #9aa4ad; text-transform: uppercase;
                 letter-spacing: .04em; margin-bottom: 6px; }
  .card .val { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .card.warn .val { color: #f0a050; }
  .card.hot .val { color: #f07070; }
  .card .hint { font-size: 12px; color: #6b737a; margin-top: 4px; }
  section { margin-bottom: 28px; }
  section h2 { font-size: 12px; color: #9aa4ad; text-transform: uppercase;
               letter-spacing: .04em; margin: 0 0 10px; font-weight: 500; }
  .chart-wrap { background: #181a1c; border: 1px solid #2a2d30; border-radius: 8px;
                padding: 14px 12px 8px; position: relative; }
  .chart-wrap.tall { height: 260px; }
  .chart-wrap.med { height: 220px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid #222; }
  th { color: #9aa4ad; font-size: 11px; font-weight: 500; text-transform: uppercase; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .muted { color: #9aa4ad; }
  .note { font-size: 12px; color: #6b737a; margin-top: 8px; line-height: 1.5; }
  .heat { display: grid; grid-template-columns: 36px repeat(24, 1fr); gap: 2px;
          font-size: 10px; color: #9aa4ad; }
  .heat .corner, .heat .hlab, .heat .dlab { display: flex; align-items: center;
                                            justify-content: center; }
  .heat .cell { aspect-ratio: 1; border-radius: 2px; min-height: 12px; }
  .records { display: grid; gap: 10px; }
  @media (min-width: 640px) { .records { grid-template-columns: 1fr 1fr; } }
  .rec .val { font-size: 16px; font-weight: 600; }
  .rec .meta { font-size: 13px; color: #9aa4ad; margin-top: 2px; }
</style>
</head>
<body>
<header>
  <h1>Traffic trends</h1>
  <nav>
    <a href="/">Today</a>
    <div id="updated">loading&hellip;</div>
  </nav>
</header>
<main>
  <div class="sub" id="rangeLabel">&mdash;</div>
  <div class="hero-stats">
    <div class="hero-stat">
      <div class="big" id="total">—</div>
      <div class="caption">vehicles recorded</div>
    </div>
    <div class="hero-stat">
      <div class="big" id="avgDay">—</div>
      <div class="caption">avg per day</div>
    </div>
    <div class="hero-stat warn">
      <div class="big" id="pctSpeed">—</div>
      <div class="caption">speeding (&gt;35 mph)</div>
    </div>
    <div class="hero-stat">
      <div class="big" id="avgSpeed">—</div>
      <div class="caption">average speed</div>
    </div>
  </div>

  <div class="grid">
    <div class="card"><div class="label">Median speed</div><div class="val" id="medSpeed">—</div></div>
    <div class="card"><div class="label">85th percentile</div><div class="val" id="p85">—</div>
      <div class="hint">standard traffic-engineering measure</div></div>
    <div class="card warn"><div class="label">Over 40 mph</div><div class="val" id="o40">—</div></div>
    <div class="card hot"><div class="label">Over 50 mph</div><div class="val" id="o50">—</div></div>
  </div>

  <section>
    <h2>Daily volume</h2>
    <div class="chart-wrap tall"><canvas id="volChart"></canvas></div>
    <p class="note">Bars are vehicles per day. Line is a 7-day rolling average.
      Faded bars are thin days (&lt;6 hours with traffic) — often camera downtime.</p>
  </section>

  <section>
    <h2>Speeding trend</h2>
    <div class="chart-wrap tall"><canvas id="speedTrendChart"></canvas></div>
    <p class="note">Daily % of measured vehicles over 35 mph, with over-40 and over-50 counts.</p>
  </section>

  <section>
    <h2>When is it busy?</h2>
    <div class="chart-wrap" style="padding-bottom:14px">
      <div class="heat" id="heatmap"></div>
    </div>
    <p class="note">Average vehicles per hour by day of week. Darker = busier.</p>
  </section>

  <div class="grid-2">
    <section>
      <h2>Average day profile</h2>
      <div class="chart-wrap med"><canvas id="profileChart"></canvas></div>
    </section>
    <section>
      <h2>Day of week</h2>
      <div class="chart-wrap med"><canvas id="dowChart"></canvas></div>
    </section>
  </div>

  <section>
    <h2>Speed distribution</h2>
    <div class="chart-wrap tall"><canvas id="histChart"></canvas></div>
    <p class="note">All measured passes in 5 mph bins. Markers at 35 / 40 / 50 mph.</p>
  </section>

  <div class="grid-2">
    <section>
      <h2>Vehicle type</h2>
      <div class="chart-wrap med"><canvas id="classChart"></canvas></div>
    </section>
    <section>
      <h2>Direction</h2>
      <div class="chart-wrap med"><canvas id="dirChart"></canvas></div>
    </section>
  </div>

  <div class="grid-2">
    <section>
      <h2>Most seen makes</h2>
      <table>
        <thead><tr><th>#</th><th>Make</th><th class="num">n</th><th class="num">Avg</th></tr></thead>
        <tbody id="makesSeen"><tr><td colspan="4" class="muted">Loading&hellip;</td></tr></tbody>
      </table>
    </section>
    <section>
      <h2>Fastest makes <span class="muted">(min 10 passes)</span></h2>
      <table>
        <thead><tr><th>#</th><th>Make</th><th class="num">n</th><th class="num">Avg</th><th class="num">Max</th></tr></thead>
        <tbody id="makesFast"><tr><td colspan="5" class="muted">Loading&hellip;</td></tr></tbody>
      </table>
    </section>
  </div>

  <section>
    <h2>Records</h2>
    <div class="records" id="records"></div>
  </section>

  <p class="note">Counts only. Individual vehicles and plates are not shown on this page.</p>
</main>
<script>
const CHART_DEFAULTS = {
  color: '#e6e6e6',
  borderColor: '#2a2d30',
  font: { family: 'system-ui, sans-serif', size: 11 },
};
Chart.defaults.color = '#9aa4ad';
Chart.defaults.borderColor = '#2a2d30';
Chart.defaults.font.family = 'system-ui, sans-serif';
Chart.defaults.font.size = 11;

const charts = {};

function destroyChart(id) {
  if (charts[id]) { charts[id].destroy(); delete charts[id]; }
}

function mph(v) { return v != null ? Number(v).toFixed(1) + ' mph' : '—'; }
function pct(v) { return v != null ? Number(v).toFixed(1) + '%' : '—'; }
function num(v) { return v != null ? Number(v).toLocaleString() : '—'; }

function renderMakes(el, items, withMax) {
  if (!items || !items.length) {
    el.innerHTML = `<tr><td colspan="${withMax ? 5 : 4}" class="muted">No make data yet.</td></tr>`;
    return;
  }
  el.innerHTML = items.map((m, i) => {
    const avg = m.avg_mph != null ? Number(m.avg_mph).toFixed(1) : '—';
    const mx = m.max_mph != null ? Number(m.max_mph).toFixed(1) : '—';
    return `<tr>
      <td class="muted">${i + 1}</td>
      <td>${m.make || '—'}</td>
      <td class="num">${m.n ?? '—'}</td>
      <td class="num">${avg}</td>
      ${withMax ? `<td class="num">${mx}</td>` : ''}
    </tr>`;
  }).join('');
}

function heatColor(v, max) {
  if (!max || v <= 0) return '#1a1c1e';
  const t = Math.min(1, v / max);
  // dark slate → amber
  const r = Math.round(26 + t * (240 - 26));
  const g = Math.round(28 + t * (160 - 28));
  const b = Math.round(30 + t * (80 - 30));
  return `rgb(${r},${g},${b})`;
}

function renderHeatmap(data) {
  const el = document.getElementById('heatmap');
  if (!data || !data.length) {
    el.innerHTML = '<div class="muted">No data</div>';
    return;
  }
  const days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];
  let max = 0;
  for (const row of data) for (const v of row) if (v > max) max = v;
  let html = '<div class="corner"></div>';
  for (let h = 0; h < 24; h++) {
    html += `<div class="hlab">${h % 3 === 0 ? h : ''}</div>`;
  }
  for (let d = 0; d < 7; d++) {
    html += `<div class="dlab">${days[d]}</div>`;
    for (let h = 0; h < 24; h++) {
      const v = data[d][h] || 0;
      const title = `${days[d]} ${String(h).padStart(2,'0')}:00 · avg ${v.toFixed(1)}`;
      html += `<div class="cell" style="background:${heatColor(v, max)}" title="${title}"></div>`;
    }
  }
  el.innerHTML = html;
}

function renderRecords(r) {
  const el = document.getElementById('records');
  const items = [
    ['Busiest day', r.busiest_day, x => `${x.date} · ${x.total} vehicles`],
    ['Quietest day', r.quietest_day, x => `${x.date} · ${x.total} vehicles`],
    ['Most over-50s', r.most_over_50_day, x => `${x.date} · ${x.count} passes`],
    ['Busiest hour', r.busiest_hour, x => `${x.date} ${x.label} · ${x.total} vehicles`],
  ];
  el.innerHTML = items.map(([label, val, fmt]) => `
    <div class="card rec">
      <div class="label">${label}</div>
      <div class="val">${val ? fmt(val) : '—'}</div>
    </div>`).join('');
}

function buildCharts(d) {
  const labels = (d.daily || []).map(x => x.date);
  const totals = (d.daily || []).map(x => x.total);
  const roll7 = (d.daily || []).map(x => x.roll7);
  const thin = (d.daily || []).map(x => x.thin);
  const barColors = thin.map(t => t ? 'rgba(120,130,140,0.35)' : 'rgba(120,170,220,0.75)');

  destroyChart('vol');
  charts.vol = new Chart(document.getElementById('volChart'), {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { type: 'bar', label: 'Vehicles', data: totals, backgroundColor: barColors,
          borderWidth: 0, order: 2 },
        { type: 'line', label: '7-day avg', data: roll7, borderColor: '#f0a050',
          backgroundColor: 'transparent', pointRadius: 0, borderWidth: 2, tension: 0.25, order: 1 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { boxWidth: 12 } } },
      scales: {
        x: { ticks: { maxTicksLimit: 10, maxRotation: 0 }, grid: { display: false } },
        y: { beginAtZero: true, grid: { color: '#222' } },
      },
    },
  });

  const pctSp = (d.daily || []).map(x => x.pct_speeding);
  const o40 = (d.daily || []).map(x => x.over_40);
  const o50 = (d.daily || []).map(x => x.over_50);
  destroyChart('spd');
  charts.spd = new Chart(document.getElementById('speedTrendChart'), {
    data: {
      labels,
      datasets: [
        { type: 'line', label: '% over 35', data: pctSp, borderColor: '#f0a050',
          yAxisID: 'y', pointRadius: 0, borderWidth: 2, tension: 0.25 },
        { type: 'bar', label: 'Over 40', data: o40, backgroundColor: 'rgba(240,160,80,0.35)',
          yAxisID: 'y1', order: 2 },
        { type: 'bar', label: 'Over 50', data: o50, backgroundColor: 'rgba(240,112,112,0.55)',
          yAxisID: 'y1', order: 1 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { boxWidth: 12 } } },
      scales: {
        x: { ticks: { maxTicksLimit: 10, maxRotation: 0 }, grid: { display: false } },
        y: { position: 'left', beginAtZero: true, title: { display: true, text: '%' },
             grid: { color: '#222' } },
        y1: { position: 'right', beginAtZero: true, title: { display: true, text: 'count' },
              grid: { drawOnChartArea: false } },
      },
    },
  });

  const hours = Array.from({length: 24}, (_, i) => String(i).padStart(2,'0'));
  const hp = d.hour_profile || { weekday: [], weekend: [] };
  destroyChart('prof');
  charts.prof = new Chart(document.getElementById('profileChart'), {
    type: 'line',
    data: {
      labels: hours,
      datasets: [
        { label: 'Weekday', data: hp.weekday || [], borderColor: '#78aadc',
          pointRadius: 0, borderWidth: 2, tension: 0.3 },
        { label: 'Weekend', data: hp.weekend || [], borderColor: '#f0a050',
          pointRadius: 0, borderWidth: 2, tension: 0.3 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { boxWidth: 12 } } },
      scales: {
        x: { grid: { display: false } },
        y: { beginAtZero: true, grid: { color: '#222' }, title: { display: true, text: 'avg vehicles' } },
      },
    },
  });

  const dow = d.dow || [];
  destroyChart('dow');
  charts.dow = new Chart(document.getElementById('dowChart'), {
    type: 'bar',
    data: {
      labels: dow.map(x => x.label),
      datasets: [{
        label: 'Avg vehicles',
        data: dow.map(x => x.avg),
        backgroundColor: dow.map((_, i) => i >= 5 ? 'rgba(240,160,80,0.7)' : 'rgba(120,170,220,0.75)'),
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { display: false } },
        y: { beginAtZero: true, grid: { color: '#222' } },
      },
    },
  });

  const hist = d.speed_hist || [];
  const histLabels = hist.map(x => x.bin >= 100 ? '100+' : String(x.bin));
  const histCounts = hist.map(x => x.count);
  const histColors = hist.map(x => {
    if (x.bin >= 50) return 'rgba(240,112,112,0.8)';
    if (x.bin >= 40) return 'rgba(240,160,80,0.75)';
    if (x.bin >= 35) return 'rgba(220,200,100,0.7)';
    return 'rgba(120,170,220,0.7)';
  });
  destroyChart('hist');
  charts.hist = new Chart(document.getElementById('histChart'), {
    type: 'bar',
    data: {
      labels: histLabels,
      datasets: [{ label: 'Passes', data: histCounts, backgroundColor: histColors, borderWidth: 0 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        annotation: undefined,
      },
      scales: {
        x: { title: { display: true, text: 'mph (bin start)' }, grid: { display: false } },
        y: { beginAtZero: true, grid: { color: '#222' } },
      },
    },
  });

  const classes = Object.entries(d.by_class || {});
  destroyChart('cls');
  charts.cls = new Chart(document.getElementById('classChart'), {
    type: 'doughnut',
    data: {
      labels: classes.map(x => x[0]),
      datasets: [{
        data: classes.map(x => x[1]),
        backgroundColor: ['#78aadc','#f0a050','#8fd4a0','#c090e0','#e08080','#9aa4ad'],
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'right', labels: { boxWidth: 12 } } },
    },
  });

  const dirs = Object.entries(d.direction || {});
  destroyChart('dir');
  charts.dir = new Chart(document.getElementById('dirChart'), {
    type: 'doughnut',
    data: {
      labels: dirs.map(x => x[0]),
      datasets: [{
        data: dirs.map(x => x[1]),
        backgroundColor: ['#78aadc','#f0a050','#9aa4ad'],
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'right', labels: { boxWidth: 12 } } },
    },
  });
}

async function load() {
  try {
    const r = await fetch('/api/stats/overall');
    const d = await r.json();
    const range = (d.from && d.to)
      ? `${d.from} → ${d.to} · ${d.days} day${d.days === 1 ? '' : 's'}`
        + (d.days_solid != null && d.days_solid !== d.days
           ? ` (${d.days_solid} with full coverage)` : '')
        + ` · ${d.with_speed} with speed`
      : 'No data yet';
    document.getElementById('rangeLabel').textContent = range;
    document.getElementById('total').textContent = num(d.total);
    document.getElementById('avgDay').textContent = d.avg_per_day != null ? Number(d.avg_per_day).toFixed(1) : '—';
    document.getElementById('pctSpeed').textContent = pct(d.pct_speeding);
    document.getElementById('avgSpeed').textContent = mph(d.avg_mph);
    document.getElementById('medSpeed').textContent = mph(d.median_mph);
    document.getElementById('p85').textContent = mph(d.p85_mph);
    document.getElementById('o40').textContent = num(d.speed && d.speed.over_40);
    document.getElementById('o50').textContent = num(d.speed && d.speed.over_50);

    renderHeatmap(d.heatmap);
    renderMakes(document.getElementById('makesSeen'), d.top_makes_seen, false);
    renderMakes(document.getElementById('makesFast'), d.top_makes, true);
    renderRecords(d.records || {});
    buildCharts(d);

    const u = (d.updated || '').replace('T', ' ').replace(/[+\\-]\\d\\d:\\d\\d$/, '');
    document.getElementById('updated').textContent = u ? `Updated ${u}` : '';
  } catch (e) {
    document.getElementById('updated').textContent = 'update failed';
  }
}
load();
</script>
</body>
</html>"""


DETAILED_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traffic — detailed</title>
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
  <h1>Traffic &mdash; detailed</h1>
  <div style="display:flex;gap:14px;align-items:baseline">
    <a href="/" style="color:#9aa4ad;text-decoration:none;font-size:12px">summary</a>
    <a href="/search" style="color:#9aa4ad;text-decoration:none;font-size:12px">search</a>
    <a href="/calibration" style="color:#9aa4ad;text-decoration:none;font-size:12px">calibration</a>
    <a href="/over-50" style="color:#9aa4ad;text-decoration:none;font-size:12px">over 50 mph</a>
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
      <h3>Last vehicles</h3>
      <table>
        <thead>
          <tr><th></th><th>Plate</th><th>Car</th><th>mph</th><th>MOT</th><th>When</th></tr>
        </thead>
        <tbody id="vehicles">
          <tr><td colspan="6" class="muted">Waiting for vehicles&hellip;</td></tr>
        </tbody>
      </table>
    </section>
    <div class="grid">
      <div class="card"><div class="label">Up to 35 mph</div><div class="val" id="s35">—</div></div>
      <div class="card warn"><div class="label">Over 35 mph</div><div class="val" id="o35">—</div></div>
      <div class="card warn"><div class="label">Over 40 mph</div><div class="val" id="o40">—</div></div>
      <a class="card hot" href="/over-50" id="o50card" style="color:inherit;text-decoration:none;display:block">
        <div class="label">Over 50 mph</div><div class="val" id="o50">—</div>
      </a>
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
      <h3>Top makes (by avg speed)</h3>
      <table>
        <thead>
          <tr>
            <th>#</th><th>Make</th><th class="num">n</th>
            <th class="num">Avg</th><th class="num">Fastest</th><th>Plate</th>
          </tr>
        </thead>
        <tbody id="makes">
          <tr><td colspan="6" class="muted">Need MOT makes&hellip;</td></tr>
        </tbody>
      </table>
      <div class="sub" style="margin-top:6px">Makes from MOT · min 3 timed passes · ranked by average mph</div>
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

function renderVehicles(items) {
  const el = document.getElementById('vehicles');
  if (!items || !items.length) {
    el.innerHTML = '<tr><td colspan="6" class="muted">Waiting for vehicles…</td></tr>';
    return;
  }
  el.innerHTML = items.slice(0, 5).map(p => {
    const mot = p.mot_status || '—';
    let motCls = 'mot-skip';
    if (mot === 'valid') motCls = 'mot-ok';
    else if (mot === 'not_valid' || mot === 'not_found') motCls = 'mot-bad';
    const spd = p.mph != null && p.mph !== '' ? Number(p.mph).toFixed(1) : '—';
    const isIssue = mot === 'not_valid' || mot === 'not_found';
    const snap = p.snapshot || '';
    const snapHref = snap
      ? (snap.startsWith('veh_')
          ? '/vehicles/snapshot/' + encodeURIComponent(snap)
          : '/plates/snapshot/' + encodeURIComponent(snap))
      : '';
    let thumb = '<td class="muted">—</td>';
    if (snapHref) {
      thumb = `<td><a class="plate-snap" href="${snapHref}" target="_blank" rel="noopener" title="Open snapshot">` +
        `<img class="plate-thumb" src="${snapHref}" alt="${p.plate || p.cls || 'vehicle'}"></a></td>`;
    }
    const plateLabel = p.plate || '—';
    const plateCell = (snapHref && isIssue && p.plate)
      ? `<a class="plate plate-snap" href="${snapHref}" target="_blank" rel="noopener">${plateLabel}</a>`
      : `<span class="plate">${plateLabel}</span>`;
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

function renderMakes(items) {
  const el = document.getElementById('makes');
  if (!items || !items.length) {
    el.innerHTML = '<tr><td colspan="6" class="muted">No makes yet (MOT make cache filling as plates are read)…</td></tr>';
    return;
  }
  el.innerHTML = items.map((m, i) => {
    const avg = m.avg_mph != null ? Number(m.avg_mph).toFixed(1) : '—';
    const mx = m.max_mph != null ? Number(m.max_mph).toFixed(1) : '—';
    const plate = m.fastest_plate
      ? `<span class="plate">${m.fastest_plate}</span>`
      : '<span class="muted">—</span>';
    return `<tr>
      <td class="muted">${i + 1}</td>
      <td>${m.make || '—'}</td>
      <td class="num">${m.n ?? '—'}</td>
      <td class="num">${avg}</td>
      <td class="num">${mx}</td>
      <td>${plate}</td>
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
    if (d.date) {
      const card = document.getElementById('o50card');
      if (card) card.href = '/over-50/' + d.date;
    }
    fillTable(document.getElementById('dirs'), d.direction);
    fillTable(document.getElementById('types'), d.by_class);
    renderMakes(d.top_makes);
    renderLatest(d.latest);
    renderVehicles(d.vehicles);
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
    return PUBLIC_HTML


@app.get("/trends", response_class=HTMLResponse)
def trends():
    return TRENDS_HTML


@app.get("/detailed", response_class=HTMLResponse)
def detailed():
    return DETAILED_HTML


@app.get("/vehicles")
def vehicles(limit: int = 50):
    return JSONResponse({"vehicles": pipeline.vehlog.summaries(limit)})


@app.get("/api/stats/public")
def api_stats_public():
    global _public_api_cache
    now = time.time()
    if _public_api_cache is not None and (now - _public_api_cache[0]) < PUBLIC_API_CACHE_S:
        return JSONResponse(_public_api_cache[1])

    stats = pipeline.vehlog.public_today_stats()
    # Aggregates only — never include plates on the public summary.
    stats["top_makes"] = [
        {
            "make": m["make"],
            "n": m["n"],
            "avg_mph": m["avg_mph"],
            "max_mph": m["max_mph"],
        }
        for m in _top_makes(10)
    ]
    _public_api_cache = (now, stats)
    return JSONResponse(stats)


@app.get("/api/stats/overall")
def api_stats_overall():
    global _overall_api_cache
    now = time.time()
    if _overall_api_cache is not None and (now - _overall_api_cache[0]) < OVERALL_API_CACHE_S:
        return JSONResponse(_overall_api_cache[1])

    stats = pipeline.vehlog.overall_public_stats(
        resolve_make=_make_resolve_factory(),
        makes_min_n=10,
        makes_limit=10,
    )
    _overall_api_cache = (now, stats)
    return JSONResponse(stats)


@app.get("/api/stats/today")
def api_stats_today():
    stats = pipeline.vehlog.today_stats()
    stats["mot"] = pipeline.mot.today_stats()
    stats["vehicles"] = _recent_vehicles(5)
    stats["top_makes"] = _top_makes(10)
    return JSONResponse(stats)


_public_api_cache: tuple[float, dict] | None = None
PUBLIC_API_CACHE_S = 5.0
_overall_api_cache: tuple[float, dict] | None = None
OVERALL_API_CACHE_S = 30.0


def _make_resolve_factory():
    """Per-request make resolver with plate-file cache keyed by YYYYMMDD."""
    entries_cache: dict[str, dict] = {}

    def resolve(v: dict):
        plate = v.get("plate")
        make = None
        tid = v.get("track_id")
        t_first, t_last = v.get("t_first"), v.get("t_last")
        date_raw = None
        raw_time = v.get("time")
        if raw_time:
            try:
                date_raw = datetime.fromisoformat(str(raw_time)).strftime("%Y%m%d")
            except ValueError:
                date_raw = None
        if date_raw is None:
            date_raw = str(v.get("date_raw") or "").replace("-", "")
            if len(date_raw) != 8:
                date_raw = None

        info = None
        if date_raw and tid is not None and t_first is not None and t_last is not None:
            if date_raw not in entries_cache:
                entries_cache[date_raw] = pipeline.platelog.day_entries_by_track(date_raw)
            info = pipeline.platelog.best_for_pass(
                entries_cache[date_raw], int(tid), float(t_first), float(t_last)
            )
        if info:
            plate = plate or info.get("plate")
            make = info.get("make")
        if plate and not make and pipeline.mot.enabled:
            make = pipeline.mot.make_for(str(plate))
        return make, plate

    return resolve


def _top_makes(limit: int = 10) -> list[dict]:
    """Today's makes ranked by average pass speed (MOT make + vehlog speed)."""
    now = datetime.now().astimezone()
    date_raw = now.strftime("%Y%m%d")
    # One plate-file read; match by track + time (track IDs reuse within a day).
    entries_by_track = pipeline.platelog.day_entries_by_track(date_raw)

    def resolve(v: dict):
        plate = v.get("plate")
        make = None
        tid = v.get("track_id")
        t_first, t_last = v.get("t_first"), v.get("t_last")
        info = None
        if tid is not None and t_first is not None and t_last is not None:
            info = pipeline.platelog.best_for_pass(
                entries_by_track, int(tid), float(t_first), float(t_last)
            )
        if info:
            plate = plate or info.get("plate")
            make = info.get("make")
        if plate and not make and pipeline.mot.enabled:
            make = pipeline.mot.make_for(str(plate))
        return make, plate

    return pipeline.vehlog.top_makes(date_raw, resolve, limit=limit, min_n=3)


def _search_plate(raw: str, limit: int = 50) -> dict:
    """Search plate OCR log + vehicle log; merge by track/day."""
    from app.plate_ocr import normalize_plate

    plate = normalize_plate(raw)
    if not plate:
        return {"plate": "", "query": raw, "count": 0, "events": []}

    plate_hits = pipeline.platelog.search_plate(plate, limit=limit * 2)
    veh_hits = pipeline.vehlog.search_plate(plate, limit=limit * 2)

    veh_by_track: dict[tuple[str, int], dict] = {}
    for v in veh_hits:
        day = (v.get("date") or "").replace("-", "")
        tid = v.get("track_id")
        if len(day) == 8 and tid is not None:
            veh_by_track[(day, int(tid))] = v

    events: list[dict] = []
    seen_veh: set[tuple[str, int]] = set()

    for p in plate_hits:
        day = (p.get("date") or "").replace("-", "")
        tid = p.get("track_id")
        veh = None
        if len(day) == 8 and tid is not None:
            key = (day, int(tid))
            veh = veh_by_track.get(key)
            if veh is None:
                veh = pipeline.vehlog.pass_for_track(day, int(tid))
            if veh:
                seen_veh.add(key)
        events.append(_merge_search_event(p, veh))

    for key, v in veh_by_track.items():
        if key not in seen_veh:
            events.append(_merge_search_event(None, v))

    events.sort(key=lambda e: e.get("time") or "", reverse=True)
    return {
        "plate": plate,
        "query": raw,
        "count": len(events),
        "events": events[:limit],
    }


def _merge_search_event(plate_row: dict | None, veh_row: dict | None) -> dict:
    p = plate_row or {}
    v = veh_row or {}
    plate_snap = p.get("snapshot")
    veh_snap = v.get("snapshot")
    return {
        "time": p.get("time") or v.get("time"),
        "date": p.get("date") or v.get("date"),
        "track_id": p.get("track_id") if p.get("track_id") is not None else v.get("track_id"),
        "cls": p.get("cls") or v.get("cls"),
        "plate": p.get("plate") or v.get("plate"),
        "ocr_mph": p.get("mph"),
        "pass_mph": v.get("speed_mph_best"),
        "pass_mph_median": v.get("speed_mph_median"),
        "pass_mph_min": v.get("speed_mph_min"),
        "pass_mph_max": v.get("speed_mph_max"),
        "direction": v.get("direction"),
        "y_m": p.get("y_m"),
        "y_range_m": v.get("y_range_m"),
        "make": p.get("make"),
        "model": p.get("model"),
        "colour": p.get("colour"),
        "mot_status": p.get("mot_status"),
        "mot_expiry": p.get("mot_expiry"),
        "ocr_conf": p.get("ocr_conf"),
        "plate_snapshot": plate_snap,
        "vehicle_snapshot": veh_snap,
        "has_plate_read": plate_row is not None,
        "has_vehicle_pass": veh_row is not None,
    }


SEARCH_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plate search</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #101214; color: #e6e6e6; font-family: system-ui, sans-serif; }
  header { padding: 14px 20px; border-bottom: 1px solid #222; display: flex; gap: 16px; align-items: baseline; flex-wrap: wrap; }
  h1 { font-size: 17px; margin: 0; font-weight: 600; }
  header a { color: #9aa4ad; text-decoration: none; font-size: 12px; }
  main { max-width: 960px; margin: 0 auto; padding: 20px; }
  form { display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; }
  input[type=text] {
    flex: 1; min-width: 200px; padding: 10px 12px; border-radius: 8px;
    border: 1px solid #2a2d30; background: #181a1c; color: #e6e6e6;
    font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 16px;
    letter-spacing: .06em; text-transform: uppercase;
  }
  button {
    padding: 10px 18px; border-radius: 8px; border: 1px solid #2a2d30;
    background: #22262a; color: #e6e6e6; cursor: pointer; font-size: 14px;
  }
  button:hover { background: #2a2f34; }
  .sub { color: #9aa4ad; font-size: 13px; margin-bottom: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #222; vertical-align: top; }
  th { color: #9aa4ad; font-size: 11px; text-transform: uppercase; font-weight: 500; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .plate { font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 700; letter-spacing: .05em; }
  .thumb { width: 88px; height: 58px; object-fit: cover; border-radius: 4px; border: 1px solid #2a2d30; }
  .muted { color: #9aa4ad; }
  .empty { padding: 24px; text-align: center; color: #9aa4ad; }
</style>
</head>
<body>
<header>
  <h1>Plate search</h1>
  <a href="/detailed">detailed</a>
  <a href="/">summary</a>
  <a href="/logs">logs</a>
</header>
<main>
  <form id="form">
    <input type="text" id="q" name="q" placeholder="e.g. FY15COH" autocomplete="off" spellcheck="false">
    <button type="submit">Search</button>
  </form>
  <div class="sub" id="summary">Enter a registration (spaces optional).</div>
  <div id="results"></div>
</main>
<script>
function fmtTime(iso) {
  if (!iso) return '—';
  return iso.replace('T', ' ').replace(/[+\\-]\\d\\d:\\d\\d$/, '');
}

function snapHref(name) {
  if (!name) return '';
  if (name.startsWith('veh_')) return '/vehicles/snapshot/' + encodeURIComponent(name);
  return '/plates/snapshot/' + encodeURIComponent(name);
}

function render(events, plate) {
  const el = document.getElementById('results');
  if (!events || !events.length) {
    el.innerHTML = '<div class="empty">No matches in plate or vehicle logs.</div>';
    return;
  }
  el.innerHTML = `<table>
    <thead><tr>
      <th></th><th>When</th><th>Track</th><th>OCR mph</th><th>Pass mph</th>
      <th>Make</th><th>MOT</th><th>Direction</th>
    </tr></thead>
    <tbody>${events.map(e => {
      const thumb = e.plate_snapshot || e.vehicle_snapshot;
      const href = snapHref(thumb);
      const img = href
        ? `<a href="${href}" target="_blank" rel="noopener"><img class="thumb" src="${href}" alt=""></a>`
        : '<span class="muted">—</span>';
      const pass = e.pass_mph != null ? Number(e.pass_mph).toFixed(1) : '—';
      const ocr = e.ocr_mph != null ? Number(e.ocr_mph).toFixed(1) : '—';
      const mot = e.mot_status || '—';
      const flags = [];
      if (!e.has_plate_read) flags.push('no OCR');
      if (!e.has_vehicle_pass) flags.push('no pass log');
      const note = flags.length ? `<div class="muted">${flags.join(' · ')}</div>` : '';
      return `<tr>
        <td>${img}</td>
        <td>${fmtTime(e.time)}${note}</td>
        <td>${e.cls || 'car'} #${e.track_id ?? '—'}</td>
        <td class="num">${ocr}</td>
        <td class="num">${pass}</td>
        <td>${e.make || '—'}</td>
        <td>${mot}</td>
        <td>${e.direction || '—'}</td>
      </tr>`;
    }).join('')}</tbody>
  </table>`;
}

async function runSearch(q) {
  const summary = document.getElementById('summary');
  if (!q || !q.trim()) {
    summary.textContent = 'Enter a registration (spaces optional).';
    document.getElementById('results').innerHTML = '';
    return;
  }
  summary.textContent = 'Searching…';
  try {
    const r = await fetch('/api/search?q=' + encodeURIComponent(q.trim()));
    const d = await r.json();
    if (!r.ok) {
      summary.textContent = d.error || 'Search failed';
      return;
    }
    summary.innerHTML = `<span class="plate">${d.plate || q}</span> · ${d.count} hit(s)`;
    render(d.events, d.plate);
  } catch (e) {
    summary.textContent = 'Search failed';
  }
}

document.getElementById('form').addEventListener('submit', (ev) => {
  ev.preventDefault();
  const q = document.getElementById('q').value;
  const url = new URL(window.location.href);
  url.searchParams.set('q', q);
  history.replaceState(null, '', url);
  runSearch(q);
});

const params = new URLSearchParams(window.location.search);
const initial = params.get('q') || '';
if (initial) {
  document.getElementById('q').value = initial;
  runSearch(initial);
}
</script>
</body>
</html>"""


@app.get("/search", response_class=HTMLResponse)
def search_page():
    return SEARCH_HTML


@app.get("/api/search")
def api_search(q: str = "", limit: int = 50):
    q = (q or "").strip()
    if not q:
        return JSONResponse({"error": "missing query"}, status_code=400)
    if limit < 1 or limit > 200:
        limit = 50
    return JSONResponse(_search_plate(q, limit=limit))


def _recent_vehicles(limit: int = 5) -> list[dict]:
    """Last finished vehicles for the dashboard (plate optional)."""
    now = datetime.now().astimezone()
    date_raw = now.strftime("%Y%m%d")
    vehicles = pipeline.vehlog.day_vehicles(date_raw) or []
    out: list[dict] = []
    for v in vehicles[:limit]:
        tid = v.get("track_id")
        t_first = v.get("t_first")
        t_last = v.get("t_last")
        plate_info = None
        if tid is not None and t_first is not None and t_last is not None:
            try:
                plate_info = pipeline.platelog.for_pass(
                    int(tid), float(t_first), float(t_last),
                )
            except Exception:
                plate_info = None
        mph = v.get("speed_mph_best")
        if mph is None:
            mph = v.get("speed_mph_median")
        snap = v.get("snapshot")
        if not snap and plate_info:
            snap = plate_info.get("snapshot")
        if not snap:
            snap = v.get("plate_snapshot")
        out.append({
            "time": v.get("time"),
            "track_id": tid,
            "cls": v.get("cls"),
            "plate": (plate_info or {}).get("plate"),
            "mph": round(float(mph), 1) if mph is not None else None,
            "mot_status": (plate_info or {}).get("mot_status"),
            "mot_expiry": (plate_info or {}).get("mot_expiry"),
            "snapshot": snap,
            "direction": v.get("direction"),
        })
    return out


@app.get("/api/plates/recent")
def api_plates_recent(limit: int = 5):
    return JSONResponse({"plates": pipeline.platelog.recent(limit), "vehicles": _recent_vehicles(limit)})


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


OVER50_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Over 50 mph</title>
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
  .hot { color: #f07070; }
</style>
</head>
<body>
<header>
  <h1>Over 50 mph</h1>
  <div style="display:flex;gap:14px">
    <a href="/cars-with-issues">Cars with issues</a>
    <a href="/">live stream</a>
  </div>
</header>
<main>
  <p class="sub">Days with vehicles whose best estimated speed was over 50&nbsp;mph.</p>
  <table>
    <thead><tr><th>Date</th><th class="num">Vehicles</th></tr></thead>
    <tbody id="days"></tbody>
  </table>
  <div id="empty" class="empty" hidden>No over-50 mph passes logged yet.</div>
</main>
<script>
async function load() {
  const r = await fetch('/api/over-50');
  const data = await r.json();
  const tbody = document.getElementById('days');
  if (!data.days.length) {
    document.getElementById('empty').hidden = false;
    return;
  }
  tbody.innerHTML = data.days.map(d =>
    `<tr><td><a href="/over-50/${d.date}">${d.date}</a></td>` +
    `<td class="num hot">${d.count}</td></tr>`
  ).join('');
}
load();
</script>
</body>
</html>"""


OVER50_DAY_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Over 50 mph</title>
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
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; }
  .tile { background: #181a1c; border-radius: 8px; overflow: hidden;
          border: 1px solid #2a2d30; display: block; color: inherit; }
  .tile:hover { border-color: #f07070; }
  .tile img { display: block; width: 100%; aspect-ratio: 4/3; object-fit: cover;
              background: #0c0d0e; }
  .tile .cap { padding: 8px 10px; font-size: 12px; line-height: 1.4; }
  .plate { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
           font-weight: 700; letter-spacing: .04em; font-size: 15px; }
  .mph { color: #f07070; font-weight: 700; font-variant-numeric: tabular-nums; }
  .muted { color: #9aa4ad; }
  .badge { display: inline-block; margin-top: 4px; padding: 2px 7px; border-radius: 4px;
           background: #3a2020; border: 1px solid #704040; color: #f0a0a0; font-size: 11px; }
  .empty { color: #9aa4ad; padding: 40px 0; text-align: center; }
  .ph { aspect-ratio: 4/3; background: #0c0d0e; display: flex; align-items: center;
        justify-content: center; color: #555; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Over 50 mph &mdash; <span id="dateLabel"></span></h1>
    <div class="meta" id="meta"></div>
  </div>
  <a href="/over-50">&larr; all days</a>
</header>
<main id="list"><div class="empty">Loading&hellip;</div></main>
<script>
const day = location.pathname.split('/').pop();
document.getElementById('dateLabel').textContent = day;
document.title = 'Over 50 mph — ' + day;
function fmtTime(iso) {
  if (!iso) return '—';
  return iso.replace('T', ' ').replace(/[+\\-]\\d\\d:\\d\\d$/, '');
}
async function load() {
  const r = await fetch('/api/over-50/' + day);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  const data = await r.json();
  document.getElementById('meta').textContent =
    data.count + ' vehicle' + (data.count === 1 ? '' : 's') + ' over 50 mph';
  if (!data.vehicles.length) {
    document.getElementById('list').innerHTML =
      '<div class="empty">No vehicles over 50 mph this day.</div>';
    return;
  }
  document.getElementById('list').innerHTML =
    '<div class="grid">' + data.vehicles.map(v => {
      const snap = v.snapshot || v.plate_snapshot;
      const thumb = v.snapshot
        ? '/vehicles/thumb/' + encodeURIComponent(v.snapshot)
        : (v.plate_snapshot
          ? '/plates/snapshot/' + encodeURIComponent(v.plate_snapshot)
          : null);
      const full = snap
        ? (v.snapshot
          ? '/vehicles/snapshot/' + encodeURIComponent(v.snapshot)
          : '/plates/snapshot/' + encodeURIComponent(v.plate_snapshot))
        : null;
      const img = thumb
        ? `<img src="${thumb}" alt="${v.plate || 'vehicle'}" loading="lazy">`
        : '<div class="ph">no image</div>';
      const times = v.over50_count != null
        ? `<div class="badge">${v.over50_count}× over 50</div>`
        : '';
      const body =
        `<div class="cap">` +
        `<div class="plate">${v.plate || '—'}</div>` +
        `<div class="mph">${v.speed_mph != null ? v.speed_mph : '—'} mph</div>` +
        `<div class="muted">${v.cls || 'car'} #${v.track_id}` +
        (v.direction ? ` · ${v.direction}` : '') + `</div>` +
        `<div class="muted">${fmtTime(v.time)}</div>` +
        times +
        `</div>`;
      return full
        ? `<a class="tile" href="${full}" target="_blank" rel="noopener">${img}${body}</a>`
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


CALIBRATION_HTML_PATH = Path(__file__).with_name("calibration.html")


@app.get("/calibration", response_class=HTMLResponse)
def calibration_page():
    return HTMLResponse(CALIBRATION_HTML_PATH.read_text(encoding="utf-8"))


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
        return JSONResponse({"frame_size": [2560, 1920], "lines": []})
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return JSONResponse({"frame_size": [2560, 1920], "lines": []})
    return JSONResponse(data)


@app.put("/api/calibration/marks")
async def api_calibration_marks_put(request: Request):
    try:
        data = await request.json()
    except Exception:
        return Response("invalid JSON", status_code=400)
    lines = data.get("lines")
    if not isinstance(lines, list) or not (2 <= len(lines) <= 4):
        return Response("lines must be a list of 2–4 cross-road lines", status_code=400)
    clean = []
    cum = 0.0
    for i, line in enumerate(lines):
        try:
            a = line["a"]
            b = line["b"]
            ax, ay = float(a[0]), float(a[1])
            bx, by = float(b[0]), float(b[1])
        except (KeyError, TypeError, ValueError, IndexError):
            return Response(f"bad line endpoints at index {i}", status_code=400)
        if i == 0:
            segment_m = 0.0
        elif "segment_m" in line:
            try:
                segment_m = float(line["segment_m"])
            except (TypeError, ValueError):
                return Response(f"bad segment_m for line {i+1}", status_code=400)
            if segment_m < 0:
                return Response(f"segment_m must be >= 0 for line {i+1}", status_code=400)
        elif "meters" in line:
            try:
                segment_m = float(line["meters"]) - cum
            except (TypeError, ValueError):
                return Response(f"bad meters for line {i+1}", status_code=400)
            if segment_m < 0:
                return Response(f"meters not increasing at line {i+1}", status_code=400)
        else:
            return Response(f"segment_m required for line {i+1}", status_code=400)
        segment_m = round(float(segment_m), 3)
        cum = round(cum + segment_m, 3)
        clean.append({
            "label": str(line.get("label") or f"P{i+1}")[:8],
            "a": [round(ax, 1), round(ay, 1)],
            "b": [round(bx, 1), round(by, 1)],
            "segment_m": segment_m,
            "meters": cum,
        })
    out = {
        "frame_size": [2560, 1920],
        "lines": clean,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path = pipeline.marks_path
    path.write_text(json.dumps(out, indent=2) + '\n', encoding="utf-8")
    if pipeline.speed is not None:
        pipeline.speed._ruler.reload(force=True)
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


@app.get("/over-50", response_class=HTMLResponse)
def over50_index():
    return OVER50_INDEX_HTML


@app.get("/over-50/{date}", response_class=HTMLResponse)
def over50_day(date: str):
    if len(date) != 10 or date[4] != "-" or date[7] != "-":
        return Response("Use /over-50/YYYY-MM-DD", status_code=400)
    return OVER50_DAY_HTML


@app.get("/api/over-50")
def api_over50():
    return JSONResponse({"days": pipeline.vehlog.list_over_speed_days(min_mph=50.0)})


@app.get("/api/over-50/{date}")
def api_over50_day(date: str):
    raw = date.replace("-", "")
    if len(raw) != 8 or not raw.isdigit():
        return Response(status_code=400)
    vehicles = pipeline.vehlog.day_over_speed(raw, min_mph=50.0)
    plate_map = pipeline.platelog.day_best_by_track(raw)
    counts = pipeline.vehlog.over50_plate_counts(pipeline.platelog.day_best_by_track)
    out = []
    for v in vehicles:
        row = dict(v)
        tid = v.get("track_id")
        plate = v.get("plate")
        plate_snapshot = v.get("plate_snapshot")
        if tid is not None:
            info = plate_map.get(int(tid))
            if info:
                if not plate:
                    plate = info.get("plate")
                if not plate_snapshot:
                    plate_snapshot = info.get("snapshot")
        row["plate"] = plate
        row["plate_snapshot"] = plate_snapshot
        if plate:
            key = str(plate).upper().replace(" ", "")
            row["over50_count"] = counts.get(key, 1)
        else:
            row["over50_count"] = None
        out.append(row)
    return JSONResponse({"date": date, "count": len(out), "vehicles": out})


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
