"""List all bright blobs in the road region for manual inspection."""

import cv2
import numpy as np

img = cv2.imread("/tmp/snap.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
mask = (tophat > 35).astype(np.uint8) * 255
region = np.zeros(mask.shape, np.uint8)
region[1050:1550, 200:1450] = 255
mask &= region
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
rows = []
for i in range(1, n):
    area = stats[i, cv2.CC_STAT_AREA]
    if area < 150:
        continue
    cx, cy = centroids[i]
    rows.append((cy, cx, area, stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]))
rows.sort()
for cy, cx, area, bw, bh in rows[:40]:
    print(f"y={cy:4.0f} x={cx:4.0f} area={area:4d} w={bw} h={bh}")
