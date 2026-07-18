"""Detect white centre-line paint stripes in the calibration still.

Finds bright, low-saturation blobs in the road region, fits a rotated
rectangle to each, and prints the two short-edge midpoints (= stripe
endpoints) in full-resolution pixel coordinates. Writes an annotated
image for visual verification.
"""

import sys

import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
out_path = sys.argv[2]

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Top-hat: stripes are locally brighter than the surrounding tarmac,
# even where the whole road is sunlit.
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
mask = (tophat > 45).astype(np.uint8) * 255

# Road region only (excludes sky, hedges, wall, pavement)
region = np.zeros(mask.shape, np.uint8)
region[1080:1500, 100:1400] = 255
mask &= region

mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
ann = img.copy()
results = []
for i in range(1, n):
    area = stats[i, cv2.CC_STAT_AREA]
    if area < 300:
        continue
    pts = np.column_stack(np.nonzero(labels == i))[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, hh), ang = rect
    box = cv2.boxPoints(rect)
    # endpoints = midpoints of the two short edges
    d01 = np.linalg.norm(box[0] - box[1])
    d12 = np.linalg.norm(box[1] - box[2])
    if d01 < d12:
        e1, e2 = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    else:
        e1, e2 = (box[1] + box[2]) / 2, (box[3] + box[0]) / 2
    # order: nearest to camera (larger y) first
    if e1[1] < e2[1]:
        e1, e2 = e2, e1
    results.append((area, e1, e2))
    cv2.drawContours(ann, [box.astype(np.int32)], 0, (0, 0, 255), 2)
    for e, col in ((e1, (0, 255, 0)), (e2, (255, 0, 0))):
        cv2.circle(ann, tuple(e.astype(int)), 8, col, -1)

results.sort(key=lambda r: -r[1][1])  # nearest stripe first
for k, (area, e1, e2) in enumerate(results):
    print(f"stripe {k}: area={area} near=({e1[0]:.0f},{e1[1]:.0f}) far=({e2[0]:.0f},{e2[1]:.0f})")

cv2.imwrite(out_path, ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("annotated ->", out_path)
