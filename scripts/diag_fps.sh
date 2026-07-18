#!/bin/bash
set -e
echo "=== env (redacted) ==="
sudo grep -E '^(YOLO_|OPENCV)' /etc/yolo-stream.env | sed -E 's#(rtsp://[^:]+:)[^@]+#\1***#'
echo
echo "=== ARP / neigh ==="
ip neigh show 192.168.1.26 || true
systemctl is-active camera-arp.service || true
echo
echo "=== ping camera ==="
ping -c 5 -W 1 192.168.1.26 || true
echo
echo "=== health x2 ==="
AUTH=$(sudo grep ^YOLO_AUTH= /etc/yolo-stream.env | cut -d= -f2-)
USER=$(printf '%s' "$AUTH" | cut -d: -f1)
PASS=$(printf '%s' "$AUTH" | cut -d: -f2-)
curl -s -u "$USER:$PASS" http://127.0.0.1:8000/health; echo
sleep 5
curl -s -u "$USER:$PASS" http://127.0.0.1:8000/health; echo
echo
echo "=== recent stream warnings ==="
journalctl -u yolo-stream --since "5 min ago" --no-pager | grep -E 'RTSP|timeout|fps|WARNING|error|connected' | tail -40
