#!/bin/bash
set -e
RTSP=$(sudo grep ^YOLO_RTSP_URL= /etc/yolo-stream.env | cut -d= -f2- | tr -d '"')
export RTSP
export OPENCV_FFMPEG_CAPTURE_OPTIONS='rtsp_transport;tcp'
echo "=== raw main stream FPS (while service running) ==="
/opt/yolo/venv/bin/python /tmp/measure_rtsp_fps.py || true
echo
SUB=$(printf '%s' "$RTSP" | sed 's/h264Preview_01_main/h264Preview_01_sub/')
export RTSP="$SUB"
echo "=== raw SUB stream FPS ==="
/opt/yolo/venv/bin/python /tmp/measure_rtsp_fps.py || true
echo
echo "=== iface / routes ==="
ip -s link show eth0 | head -20
ip route
echo
echo "=== camera TCP 554 ==="
timeout 3 bash -c 'echo >/dev/tcp/192.168.1.26/554' && echo '554 open' || echo '554 closed/timeout'
echo
echo "=== ffprobe main (5s) ==="
timeout 8 ffprobe -rtsp_transport tcp -i "$RTSP" -hide_banner 2>&1 | head -30 || true
