# yolo - live car detection stream

Phase 1 of a live traffic-analysis project: detect vehicles in the Reolink
camera feed with YOLO11 and serve the annotated video on a web page.
Later phases add per-vehicle speed estimation and license-plate reading.

## Where it runs

| Component | Location |
|-----------|----------|
| Proxmox host | `overlord`, 192.168.1.139 (RTX 4080 SUPER passed through) |
| VM | `yolo`, VMID 200, Ubuntu 24.04, 192.168.1.240 |
| Camera | Reolink RLC-510A, `rtsp://192.168.1.26:554/h264Preview_01_main` (2560x1920 @ 25 fps; switched from sub after WLAN extender was moved) |
| Viewer (LAN) | http://192.168.1.240:8000/ |
| Viewer (internet) | https://cam.raymondshill.co.uk/ (HTTP basic auth) |

## Architecture

RTSP reader thread (always latest frame, auto-reconnect) -> YOLO11s tracking
(ByteTrack, vehicle classes only) -> box/label drawing -> MJPEG over FastAPI.

- `app/stream.py` - resilient RTSP reader
- `app/detector.py` - detection + tracking + annotation
- `app/main.py` - FastAPI app: `/` viewer, `/video` MJPEG, `/health` stats
- `config.yaml` - model, thresholds, output settings
- `deploy/` - systemd unit and deploy script
- `scripts/` - Proxmox API helpers and VM provisioning script

## Deploy

From the repo root on Windows:

```powershell
.\deploy\deploy.ps1
```

Copies the code to `/opt/yolo` on the VM, installs deps into a venv, and
restarts the `yolo-stream` systemd service. Camera credentials live in
`/etc/yolo-stream.env` on the VM (`YOLO_RTSP_URL=...`), not in the repo.

## VM notes

- The camera does not answer ARP requests from the VM (switch/camera quirk);
  a permanent static ARP entry is installed by `camera-arp.service`
  (`ip neigh replace 192.168.1.26 lladdr 68:15:79:06:dd:d1 dev eth0 nud permanent`).
  If the camera's MAC ever changes, update that service.
- NVIDIA driver: 595-server (headless), installed via `ubuntu-drivers install --gpgpu`
  plus `nvidia-utils-595-server`.
- The service uses the **main stream** (`h264Preview_01_main`, 2560x1920 @
  25 fps). Earlier the WLAN extender could not sustain it (~0.65x realtime);
  after relocating the extender it delivers at full rate (~1.05x). Fall back
  to `h264Preview_01_sub` in `/etc/yolo-stream.env` if the link degrades again.
- Service logs: `journalctl -u yolo-stream -f`

## Public HTTPS access

The stream is published at https://cam.raymondshill.co.uk/ via a Cloudflare
Tunnel (no router port forwarding):

- Domain `raymondshill.co.uk` is on Cloudflare (free plan); DNS record `cam`
  is a proxied CNAME to the tunnel `yolo-cam`
  (ID `c2c5543f-284c-4ba3-a732-d9b7eb31f25a`).
- `cloudflared` runs as a systemd service on the VM and forwards
  `cam.raymondshill.co.uk` to `http://localhost:8000`.
- Access requires HTTP basic auth. Credentials are set via `YOLO_AUTH=user:password`
  in `/etc/yolo-stream.env` on the VM (restart `yolo-stream` after changing).
- Tunnel logs: `journalctl -u cloudflared -f`

## Speed estimation (phase 2)

Each tracked vehicle's speed (mph) is shown in its label on the stream.

- `calibration.json` holds a homography mapping pixels to road-plane metres.
  It was   fitted (`scripts/calib_fit.py`) from the centre-line paint stripes
  (tape-measured: 4 m marks, 2 m gaps, i.e. UK warning line, 6 m module) and
  the measured road width (5.2 m, 2.6 m per side), using endpoints located in
  a full-res still (`scripts/calib_detect.py`, `scripts/calib_crop.py`).
  **Recalibrate after any camera movement** (capture a new still, update
  endpoint coordinates in `scripts/calib_fit.py`, re-run, redeploy).
- `app/speed.py` projects each box's bottom-centre onto the road plane and
  least-squares fits displacement over a 1.5 s sliding window; light
  exponential smoothing stabilises the displayed value.
- The calibrated zone now covers roughly 0-22 m of road (extended after the
  mirror was moved out of frame on 2026-07-15).
  Accuracy is expected within ~10%; not yet validated against a known-speed
  drive-through.
- If the camera moves even slightly, the calibration must be redone
  (recapture a still, re-run `scripts/calib_fit.py`, redeploy).
- Known systematic error: the road climbs away from the camera, but the
  homography assumes a flat plane, so speed readings vary with distance.
  To be corrected with ground-truth data (speed gun / constant-speed
  drive-through) using the logged per-vehicle samples.

## Vehicle log

Every tracked vehicle that crosses the calibrated zone is registered:

- `GET /vehicles?limit=50` - recent transits: local timestamp, class,
  direction, distance range, median/min/max mph, snapshot filename.
- `GET /vehicles/snapshot/<name>` - the saved frame of that vehicle (taken
  nearest the middle of the zone, best view for identification).
- Full records including per-frame road-plane samples (t, X, Y, mph) are
  appended to `/opt/yolo/logs/vehicles-YYYYMMDD.jsonl` on the VM - this is
  the data for calibration correction against speed-gun readings.
- The VM clock is set to Europe/London so log times match local time.

## Next phase

Plates: crop vehicle detections from full-res frames in the near field
(within ~10 m), run a plate detector + OCR. Requires the main stream
(network fix) for enough resolution.
