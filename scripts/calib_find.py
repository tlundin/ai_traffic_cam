"""Find centre-line stripe endpoints along the road corridor.

Uses top-hat + connected components, keeps elongated blobs in a narrow
corridor along the expected centre-line path, fits min-area rectangles,
and prints endpoint pairs ordered nearest-first.
"""

import json
import sys

import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
mask = (tophat > 40).astype(np.uint8) * 255
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

# Centre-line corridor (approximate path in new camera view)
corridor = np.zeros((h, w), np.uint8)
pts = np.array([[650, 1520], [1380, 1120], [1320, 1080], [600, 1480]], np.int32)
cv2.fillPoly(corridor, [pts], 255)
mask &= corridor

n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
ann = img.copy()
stripes = []
for i in range(1, n):
    area = stats[i, cv2.CC_STAT_AREA]
    if area < 200 or area > 8000:
        continue
    ys, xs = np.nonzero(labels == i)
    rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    (cx, cy), (rw, rh), _ = rect
    long_side = max(rw, rh)
    short_side = min(rw, rh)
    if long_side < 30 or short_side < 5 or long_side / short_side < 2.5:
        continue
    box = cv2.boxPoints(rect)
    d01 = np.linalg.norm(box[0] - box[1])
    d12 = np.linalg.norm(box[1] - box[2])
    if d01 < d12:
        e1, e2 = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    else:
        e1, e2 = (box[1] + box[2]) / 2, (box[3] + box[0]) / 2
    if e1[1] < e2[1]:  # larger y = nearer camera
        e1, e2 = e2, e1
    stripes.append((area, e1, e2))
    cv2.drawContours(ann, [box.astype(np.int32)], 0, (0, 0, 255), 2)
    for e, col in ((e1, (0, 255, 0)), (e2, (255, 0, 0))):
        cv2.circle(ann, tuple(e.astype(int)), 6, col, -1)

stripes.sort(key=lambda s: -s[1][1])
print(f"found {len(stripes)} stripes")
for k, (area, e1, e2) in enumerate(stripes):
    print(f"  {k}: area={area} near=({e1[0]:.0f},{e1[1]:.0f}) far=({e2[0]:.0f},{e2[1]:.0f})")

cv2.imwrite("/tmp/ann2.jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])

# Build calibration points: assign Y along centre line from stripe index
# Stripe k near end at Y = 2 + 6*k (module = 6 m: 4 m mark + 2 m gap)
centre_pts = []
for k, (_, e1, e2) in enumerate(stripes):
    if k >= 5:
        break
    centre_pts.append([round(e2[0]), round(e2[1]), 2.0 + 6.0 * k])      # far end
    centre_pts.append([round(e1[0]), round(e1[1]), 4.0 + 6.0 * k])      # near end

# Kerb points (right road edge) - manual from kerb crop
kerb_pts = [[1280, 1500], [1310, 1450], [1335, 1400], [1360, 1350]]
kerb_y_pin = [1280, 1500, 1.0]

out = {"centre_pts": centre_pts, "kerb_pts": kerb_pts, "kerb_y_pin": kerb_y_pin}
with open("/tmp/calib_pts.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote /tmp/calib_pts.json")
