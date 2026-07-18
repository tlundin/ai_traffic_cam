"""Careful centre-line stripe detection on a median road frame."""
import sys

import cv2
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/road_median_now.jpg"
img = cv2.imread(src)
assert img is not None, src
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

corridor = np.array(
    [
        [200, 1600],
        [500, 1300],
        [850, 1150],
        [1200, 1050],
        [1400, 1000],
        [1450, 1080],
        [1200, 1200],
        [900, 1400],
        [550, 1650],
        [250, 1700],
    ],
    dtype=np.int32,
)
mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [corridor], 255)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
tophat = cv2.bitwise_and(tophat, tophat, mask=mask)
vals = tophat[mask > 0]
print(
    "tophat p50/p90/p95/p99",
    [round(float(np.percentile(vals, p)), 1) for p in (50, 90, 95, 99)],
)


def endpoints(rect):
    box = cv2.boxPoints(rect)
    e01 = np.linalg.norm(box[0] - box[1])
    e12 = np.linalg.norm(box[1] - box[2])
    if e01 >= e12:
        mids = ((box[0] + box[3]) / 2, (box[1] + box[2]) / 2)
    else:
        mids = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
    a, b = mids
    return (a, b) if a[1] >= b[1] else (b, a)


cands = []
for pct in (99.7, 99.5, 99.2, 99.0, 98.5, 98.0, 97.0, 96.0, 95.0):
    thr = max(np.percentile(vals, pct), 8)
    _, bw = cv2.threshold(tophat, thr, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 5))
    )
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    for i in range(1, n):
        area = stats[i][4]
        if area < 50 or area > 8000:
            continue
        pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
        rect = cv2.minAreaRect(pts)
        (cx, cy), (rw, rh), _ = rect
        L, W = max(rw, rh), min(rw, rh)
        if L < 30 or W > 45 or L / max(W, 1) < 2.2:
            continue
        near, far = endpoints(rect)
        dang = np.degrees(np.arctan2(far[1] - near[1], far[0] - near[0])) % 180
        if not (130 <= dang <= 179):
            continue
        cands.append(
            dict(
                c=(float(cx), float(cy)),
                L=float(L),
                W=float(W),
                near=tuple(map(float, near)),
                far=tuple(map(float, far)),
                pct=pct,
                area=int(area),
                ang=float(dang),
            )
        )

dedup = []
for c in sorted(cands, key=lambda x: -x["pct"]):
    if any(
        np.hypot(c["c"][0] - d["c"][0], c["c"][1] - d["c"][1])
        < 0.55 * max(c["L"], d["L"])
        for d in dedup
    ):
        continue
    dedup.append(c)
dedup.sort(key=lambda x: -x["c"][1])

print("candidates", len(dedup))
for i, c in enumerate(dedup[:15]):
    print(
        f"{i}: cy={c['c'][1]:.0f} cx={c['c'][0]:.0f} L={c['L']:.0f} W={c['W']:.1f} "
        f"ang={c['ang']:.0f} near=({c['near'][0]:.0f},{c['near'][1]:.0f}) "
        f"far=({c['far'][0]:.0f},{c['far'][1]:.0f})"
    )

vis = img.copy()
cv2.polylines(vis, [corridor], True, (0, 255, 255), 2)
for i, c in enumerate(dedup[:12]):
    n = tuple(map(int, c["near"]))
    f = tuple(map(int, c["far"]))
    cv2.line(vis, n, f, (0, 0, 255), 3)
    cv2.putText(
        vis, str(i), (n[0] - 10, n[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
    )
cv2.imwrite("/tmp/stripe_cands.jpg", vis)

# Also save a zoomed crop of the road corridor for manual inspection
x0, x1 = 400, 1400
y0, y1 = 950, 1500
crop = img[y0:y1, x0:x1].copy()
cv2.imwrite("/tmp/stripe_zoom.jpg", crop)
print("wrote /tmp/stripe_cands.jpg and /tmp/stripe_zoom.jpg")
