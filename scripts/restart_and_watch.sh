#!/bin/bash
set -e
AUTH=$(sudo grep ^YOLO_AUTH= /etc/yolo-stream.env | cut -d= -f2-)
echo "=== force restart service ==="
sudo pkill -9 -f 'uvicorn app.main:app' || true
sleep 2
sudo systemctl start yolo-stream.service
sleep 8
echo "=== health samples (20s) ==="
for i in 1 2 3 4 5; do
  curl -s -u "$AUTH" http://127.0.0.1:8000/health
  echo
  sleep 4
done
echo "=== recent RTSP lines ==="
journalctl -u yolo-stream --since "1 min ago" --no-pager | grep -E 'RTSP|timeout|connected|WARNING|error while' | tail -30
