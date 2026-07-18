#!/bin/bash
AUTH=$(sudo grep ^YOLO_AUTH= /etc/yolo-stream.env | cut -d= -f2-)
for i in 1 2 3; do curl -s -u "$AUTH" http://127.0.0.1:8000/health; echo; sleep 3; done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
