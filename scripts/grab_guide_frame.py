"""Grab one full RTSP frame for guide-line tuning."""
import os

import cv2

rtsp = os.environ["RTSP"]
cap = cv2.VideoCapture(rtsp)
ok, full = cap.read()
cap.release()
assert ok, "rtsp read failed"
cv2.imwrite("/tmp/guide_full.jpg", full)
print("full frame", full.shape)
