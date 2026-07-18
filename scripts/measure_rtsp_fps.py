"""Measure raw RTSP read FPS for a few seconds (no YOLO)."""
import os
import time

import cv2

rtsp = os.environ["RTSP"]
print("opening", rtsp.split("@")[-1] if "@" in rtsp else rtsp)
cap = cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG)
if not cap.isOpened():
    raise SystemExit("open failed")
ok, frame = cap.read()
if not ok:
    raise SystemExit("first read failed")
print("frame", None if frame is None else frame.shape)
n = 0
t0 = time.time()
while time.time() - t0 < 8.0:
    ok, frame = cap.read()
    if not ok:
        print("read failed at n=", n)
        break
    n += 1
dt = time.time() - t0
print(f"raw_rtsp_fps={n/dt:.2f} frames={n} dt={dt:.2f}s")
cap.release()
