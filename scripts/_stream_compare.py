"""Compare current calib (scaled) vs white paint in live annotated stream."""
import json

import cv2
import numpy as np
import requests
from requests.auth import HTTPBasicAuth

# fresh frame
r = requests.get(
    "http://192.168.1.240:8000/video",
    auth=HTTPBasicAuth("crew", "kerne"),
    stream=True,
    timeout=10,
)
buf = b""
img = None
for chunk in r.iter_content(4096):
    buf += chunk
    start = buf.find(b"\xff\xd8")
    end = buf.find(b"\xff\xd9")
    if start != -1 and end != -1 and end > start:
        jpg = buf[start : end + 2]
        open("stream_annotated.jpg", "wb").write(jpg)
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        break
assert img is not None
print("stream", img.shape)

c = json.load(open("calibration.json"))
sx = img.shape[1] / 2560.0
sy = img.shape[0] / 1920.0
b, g, rch = cv2.split(img.astype(np.float32))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

vis = img.copy()
for s in c["stripes"]:
    n = [int(s["near"][0] * sx), int(s["near"][1] * sy)]
    f = [int(s["far"][0] * sx), int(s["far"][1] * sy)]
    print(f"=== L{s['line']} stream {n}->{f} ===")
    for t in (0.25, 0.5, 0.75):
        p = np.array(n, float) + (np.array(f, float) - n) * t
        x0, y0 = int(p[0]), int(p[1])
        xs = list(range(max(0, x0 - 45), min(img.shape[1], x0 + 46)))
        best_x, best_v = x0, -1.0
        for x in xs:
            # skip saturated red overlay pixels
            if rch[y0, x] > g[y0, x] + 50 and rch[y0, x] > b[y0, x] + 50:
                continue
            v = float(gray[y0, x])
            if v > best_v:
                best_v, best_x = v, x
        print(
            f"  t={t:.2f} line_x={x0} paint_x={best_x} dx={best_x-x0} "
            f"line_bri={gray[y0,x0]:.0f} paint_bri={best_v:.0f}"
        )
        cv2.circle(vis, (x0, y0), 3, (255, 0, 255), -1)
        cv2.circle(vis, (best_x, y0), 3, (0, 255, 255), -1)

cv2.imwrite("stream_paint_vs_line.jpg", vis[280:780, 0:720])
print("wrote stream_paint_vs_line.jpg")
