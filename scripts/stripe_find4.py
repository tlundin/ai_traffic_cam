"""Find the 4 centre-line stripes (4 m paint, 2 m gaps) in a car-free
median background image.

Multi-threshold top-hat: stripes vary in contrast (worn paint, glare),
so collect candidates at several thresholds, dedupe, then pick a chain
of 4 whose spacing best matches the module under perspective
(each next stripe is ~0.55-0.75x the pixel length of the previous).
"""

import sys

import cv2
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "road_median.jpg"
out = sys.argv[2] if len(sys.argv) > 2 else "stripes4.jpg"

img = cv2.imread(src)
assert img is not None, src
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

corridor = np.array([
    [80, 1500], [420, 1180], [900, 1020], [1250, 980],
    [1250, 1100], [1050, 1400], [700, 1750], [80, 1750],
], dtype=np.int32)
mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [corridor], 255)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
tophat = cv2.bitwise_and(tophat, tophat, mask=mask)
vals = tophat[mask > 0]

def endpoints(rect):
    box = cv2.boxPoints(rect)
    e01 = np.linalg.norm(box[0] - box[1])
    e12 = np.linalg.norm(box[1] - box[2])
    if e01 >= e12:
        mids = ((box[0] + box[3]) / 2, (box[1] + box[2]) / 2)
    else:
        mids = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
    a, b = mids
    # near end = larger v (lower in image)
    return (a, b) if a[1] >= b[1] else (b, a)

cands = []
for pct in (99.5, 99.0, 98.0, 96.5, 95.0):
    thr = max(np.percentile(vals, pct), 10)
    _, bw = cv2.threshold(tophat, thr, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 5)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    for i in range(1, n):
        if stats[i][4] < 60:
            continue
        pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
        rect = cv2.minAreaRect(pts)
        (cx, cy), (rw, rh), _ = rect
        L, W_ = max(rw, rh), min(rw, rh)
        if L < 35 or W_ > 40 or L / max(W_, 1) < 2.5:
            continue
        near, far = endpoints(rect)
        ang = np.degrees(np.arctan2(far[1] - near[1], far[0] - near[0])) % 180
        if not (135 <= ang <= 178):  # up-right direction in image
            continue
        cands.append({
            "c": (float(cx), float(cy)), "L": float(L), "W": float(W_),
            "near": tuple(map(float, near)), "far": tuple(map(float, far)),
            "pct": pct,
        })

# dedupe by centre distance (keep highest-threshold version = crispest)
dedup = []
for c in cands:
    for d0 in dedup:
        if np.hypot(c["c"][0] - d0["c"][0], c["c"][1] - d0["c"][1]) < 0.6 * max(c["L"], d0["L"]):
            break
    else:
        dedup.append(c)

# order along road: near stripes have larger v
dedup.sort(key=lambda c: -c["c"][1])
print(f"{len(dedup)} unique candidates:")
for i, c in enumerate(dedup):
    print(f"  {i}: c=({c['c'][0]:.0f},{c['c'][1]:.0f}) L={c['L']:.0f} W={c['W']:.0f} "
          f"near=({c['near'][0]:.0f},{c['near'][1]:.0f}) far=({c['far'][0]:.0f},{c['far'][1]:.0f}) pct={c['pct']}")

# pick best chain of 4: successive pixel-length ratio 0.45..0.85,
# gap between far end of one and near end of next ~ 0.4-0.7x stripe length
best_chain = None
def chain_score(chain):
    s = 0.0
    for a, b in zip(chain, chain[1:]):
        r = b["L"] / a["L"]
        s -= abs(r - 0.65)
        gap = np.hypot(b["near"][0] - a["far"][0], b["near"][1] - a["far"][1])
        s -= abs(gap / a["L"] - 0.55)
    return s

from itertools import combinations
for combo in combinations(range(len(dedup)), min(4, len(dedup))):
    chain = [dedup[i] for i in combo]
    ok = True
    for a, b in zip(chain, chain[1:]):
        if not (b["c"][1] < a["c"][1] and b["c"][0] > a["c"][0]):
            ok = False; break
        r = b["L"] / a["L"]
        if not (0.3 <= r <= 1.0):
            ok = False; break
    if not ok:
        continue
    sc = chain_score(chain)
    if best_chain is None or sc > best_chain[0]:
        best_chain = (sc, chain)

assert best_chain, "no valid chain"
chain = best_chain[1]
print("\nchosen chain:")
ann = img.copy()
cv2.polylines(ann, [corridor], True, (200, 200, 0), 2)
for k, c in enumerate(chain):
    y0 = k * 6.0
    print(f"  line {k+1}: near({c['near'][0]:.0f},{c['near'][1]:.0f})={y0}m "
          f"far({c['far'][0]:.0f},{c['far'][1]:.0f})={y0+4}m  L={c['L']:.0f}px")
    cv2.line(ann, tuple(map(int, c["near"])), tuple(map(int, c["far"])), (0, 0, 255), 5)
    cv2.drawMarker(ann, tuple(map(int, c["near"])), (0, 255, 255), cv2.MARKER_CROSS, 26, 3)
    cv2.drawMarker(ann, tuple(map(int, c["far"])), (255, 0, 255), cv2.MARKER_CROSS, 26, 3)
    cv2.putText(ann, f"L{k+1} {y0:.0f}-{y0+4:.0f}m",
                (int(c["c"][0]) - 60, int(c["c"][1]) - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)
cv2.imwrite(out, ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("wrote", out)
