"""Detect the 4 centre-line stripes in a full-res road frame.

Method:
 1. Work on a road corridor ROI (masks out sky/hedges/mirror).
 2. White-top-hat filtering (bright things narrower than the structuring
    element) - road paint pops out, broad glare mostly does not.
 3. Threshold relative to local percentile, then connected components.
 4. Keep elongated components whose orientation roughly matches the
    road direction; merge fragments on the same line, order by distance.

Outputs an annotated image with each stripe's endpoints and index.
"""

import sys

import cv2
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "road_now.jpg"
out = sys.argv[2] if len(sys.argv) > 2 else "stripes_annotated.jpg"

img = cv2.imread(src)
assert img is not None, src
h, w = img.shape[:2]

# Road corridor polygon (full-res 2560x1920), generous around the centre line.
# Covers from the near-left road edge up to the hedge gap where road vanishes.
corridor = np.array([
    [80, 1500],    # near, left of first stripe (below mirror blob)
    [420, 1180],
    [900, 1020],
    [1300, 960],
    [1560, 960],
    [1560, 1080],
    [1050, 1400],
    [700, 1750],
    [80, 1750],
], dtype=np.int32)

mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [corridor], 255)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Top-hat: keep bright structures thinner than ~35 px (stripe width range).
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
tophat = cv2.bitwise_and(tophat, tophat, mask=mask)

vals = tophat[mask > 0]
thr = np.percentile(vals, 99.0)
_, bw = cv2.threshold(tophat, max(thr, 18), 255, cv2.THRESH_BINARY)

bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5)))

n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)

cands = []
for i in range(1, n):
    x, y, bw_, bh_, area = stats[i]
    if area < 120:
        continue
    pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), ang = rect
    long_side, short_side = max(rw, rh), min(rw, rh)
    if long_side < 40 or short_side > 45:
        continue
    if long_side / max(short_side, 1) < 2.2:
        continue
    # Direction of the long axis
    box = cv2.boxPoints(rect)
    d = None
    e01 = np.linalg.norm(box[0] - box[1])
    e12 = np.linalg.norm(box[1] - box[2])
    if e01 >= e12:
        d = box[1] - box[0]
    else:
        d = box[2] - box[1]
    ang_deg = np.degrees(np.arctan2(d[1], d[0])) % 180
    # Road direction in image: roughly 15-40 deg (down-right to up-left)
    if not (5 <= ang_deg <= 60 or 120 <= ang_deg <= 175):
        continue
    cands.append({
        "rect": rect, "box": box.astype(int), "area": int(area),
        "c": (float(cx), float(cy)), "len": float(long_side),
        "wid": float(short_side), "ang": float(ang_deg),
    })

# Merge fragments: cluster by centre distance along the corridor.
cands.sort(key=lambda c: c["c"][0])

ann = img.copy()
cv2.polylines(ann, [corridor], True, (255, 120, 0), 3)
for i, c in enumerate(cands):
    cv2.drawContours(ann, [c["box"]], 0, (0, 0, 255), 3)
    cx, cy = int(c["c"][0]), int(c["c"][1])
    cv2.putText(ann, f"{i}: L={c['len']:.0f} w={c['wid']:.0f} a={c['ang']:.0f}",
                (cx - 60, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    print(i, "centre", (cx, cy), "len", round(c["len"], 1),
          "wid", round(c["wid"], 1), "ang", round(c["ang"], 1), "area", c["area"])

cv2.imwrite(out, ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite("stripes_bw.jpg", bw)
print("candidates:", len(cands))
