#!/bin/bash
set -e
RTSP=$(sudo grep ^YOLO_RTSP_URL= /etc/yolo-stream.env | cut -d= -f2- | tr -d '"')
export RTSP
/opt/yolo/venv/bin/python /tmp/grab_guide_frame.py
chmod 644 /tmp/guide_full.jpg
