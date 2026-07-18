"""Save annotated frames from the local MJPEG stream while vehicles are tracked.

Polls /health; when detections > 0, saves frames from /video to /tmp/pass_NNN.jpg.
Stops after max_frames saved or timeout.
"""

import sys
import time
import urllib.request

BASE = "http://crew:kerne@localhost:8000"
TIMEOUT_S = int(sys.argv[1]) if len(sys.argv) > 1 else 300
MAX_FRAMES = 30

pm = urllib.request.HTTPPasswordMgrWithDefaultRealm()
pm.add_password(None, "http://localhost:8000", "crew", "kerne")
opener = urllib.request.build_opener(urllib.request.HTTPBasicAuthHandler(pm))

import json


def detections() -> int:
    with opener.open("http://localhost:8000/health", timeout=5) as r:
        return json.loads(r.read())["detections"]


def grab_frame(path: str) -> None:
    with opener.open("http://localhost:8000/video", timeout=10) as r:
        buf = b""
        while True:
            buf += r.read(4096)
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start)
            if start != -1 and end != -1:
                with open(path, "wb") as f:
                    f.write(buf[start:end + 2])
                return


saved = 0
deadline = time.time() + TIMEOUT_S
while time.time() < deadline and saved < MAX_FRAMES:
    try:
        if detections() > 0:
            grab_frame(f"/tmp/pass_{saved:03d}.jpg")
            print(f"saved pass_{saved:03d}.jpg", flush=True)
            saved += 1
            time.sleep(0.35)
        else:
            time.sleep(0.5)
    except Exception as e:
        print("err", e, flush=True)
        time.sleep(2)
print("done, saved", saved)
