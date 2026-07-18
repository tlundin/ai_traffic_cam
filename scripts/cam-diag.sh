#!/usr/bin/env bash
# Camera diagnostics: probe alternate streams and open ports.
set -u
URL_BASE="rtsp://admin:6exyAimee@192.168.1.26:554"

echo "--- ext stream ---"
ffprobe -v error -rtsp_transport tcp -show_entries stream=codec_name,width,height,avg_frame_rate \
  -of default=noprint_wrappers=1 "$URL_BASE/h264Preview_01_ext" 2>&1 | head -6

echo "--- ports ---"
for p in 80 443 8000 9000; do
  if timeout 3 bash -c "echo > /dev/tcp/192.168.1.26/$p" 2>/dev/null; then
    echo "port $p open"
  else
    echo "port $p closed"
  fi
done
