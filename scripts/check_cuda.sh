#!/bin/bash
/opt/yolo/venv/bin/python - <<'PY'
import torch
print("cuda", torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("devices", torch.cuda.device_count())
PY
nvidia-smi
AUTH=$(sudo grep ^YOLO_AUTH= /etc/yolo-stream.env | cut -d= -f2-)
curl -s -u "$AUTH" http://127.0.0.1:8000/health; echo
journalctl -u yolo-stream -n 20 --no-pager
