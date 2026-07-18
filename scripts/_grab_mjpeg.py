"""Save one annotated JPEG from the live MJPEG stream."""
import cv2
import numpy as np
import requests
from requests.auth import HTTPBasicAuth

r = requests.get(
    "http://192.168.1.240:8000/video",
    auth=HTTPBasicAuth("crew", "kerne"),
    stream=True,
    timeout=10,
)
buf = b""
for chunk in r.iter_content(4096):
    buf += chunk
    start = buf.find(b"\xff\xd8")
    end = buf.find(b"\xff\xd9")
    if start != -1 and end != -1 and end > start:
        jpg = buf[start : end + 2]
        open("stream_annotated.jpg", "wb").write(jpg)
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        print("saved stream_annotated.jpg", None if img is None else img.shape)
        break
