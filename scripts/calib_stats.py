"""Print V-channel percentiles of the road region to pick a paint threshold."""

import cv2
import numpy as np

img = cv2.imread("/tmp/snap.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
v = hsv[1080:1500, 100:1400, 2].astype(np.float32)
s = hsv[1080:1500, 100:1400, 1].astype(np.float32)
for p in (50, 75, 90, 95, 98, 99, 99.5, 99.9):
    print(f"V p{p}: {np.percentile(v, p):.0f}   S p{p}: {np.percentile(s, p):.0f}")
