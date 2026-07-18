"""Find the 4 centre-line stripes along a fitted centre-line curve.

No homography needed:
 1. Top-hat filter the road corridor (paint pops out of glare).
 2. Collect bright-pixel fragments, fit a quadratic curve v(u) through
    them = the centre-line path in the image.
 3. Walk along the curve, average the top-hat response in a small
    window normal to the curve -> 1-D paint profile.
 4. Threshold -> runs = stripes. Each stripe's near/far end in curve
    arc-length parameter; the known 4 m paint / 2 m gap module then
    gives a piecewise metre scale along the curve.

Outputs stripes_curve.jpg with the curve, stripe runs and endpoints.
"""

import sys

import cv2
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "road_now.jpg"
img = cv2.imread(src)
assert img is not None, src
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

corridor = np.array([
    [80, 1500], [420, 1180], [900, 1020], [1300, 960], [1560, 960],
    [1560, 1080], [1050, 1400], [700, 1750], [80, 1750],
], dtype=np.int32)
mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [corridor], 255)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
tophat = cv2.bitwise_and(tophat, tophat, mask=mask)

# --- fragments for curve fit -------------------------------------------------
vals = tophat[mask > 0]
thr = max(np.percentile(vals, 99.0), 16)
_, bw = cv2.threshold(tophat, thr, 255, cv2.THRESH_BINARY)
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5)))
n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)

frag_pts = []
for i in range(1, n):
    x, y, bw_, bh_, area = stats[i]
    if area < 100:
        continue
    pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), ang = rect
    long_side, short_side = max(rw, rh), min(rw, rh)
    if long_side < 40 or short_side > 45 or long_side / max(short_side, 1) < 2.2:
        continue
    frag_pts.append(pts)

assert frag_pts, "no stripe fragments found"
allpts = np.vstack(frag_pts)
u, v = allpts[:, 0], allpts[:, 1]

# robust quadratic fit v(u) with 2 reweighting passes
wgt = np.ones(len(u))
for _ in range(3):
    A = np.vstack([u**2, u, np.ones_like(u)]).T * wgt[:, None]
    coef = np.linalg.lstsq(A, v * wgt, rcond=None)[0]
    resid = np.abs(np.polyval(coef, u) - v)
    s = max(np.median(resid) * 1.48, 1.0)
    wgt = 1.0 / (1.0 + (resid / (2.5 * s))**2)

print("curve coef", coef)

# --- walk the curve ----------------------------------------------------------
u_lo, u_hi = float(u.min() - 40), float(u.max() + 220)
u_lo = max(u_lo, 40)
u_hi = min(u_hi, w - 10)

us = np.linspace(u_lo, u_hi, 1400)
vs = np.polyval(coef, us)
ok = (vs > 900) & (vs < 1700)
us, vs = us[ok], vs[ok]

# arc length parameter
d = np.hstack([[0], np.cumsum(np.hypot(np.diff(us), np.diff(vs)))])

# sample top-hat response in a window normal to the curve
dv = np.gradient(vs, us)
prof = np.zeros(len(us))
for i in range(len(us)):
    # normal direction
    t = np.array([1.0, dv[i]])
    t /= np.linalg.norm(t)
    nrm = np.array([-t[1], t[0]])
    samples = []
    for off in np.linspace(-6, 6, 7):
        x = int(round(us[i] + nrm[0] * off))
        y = int(round(vs[i] + nrm[1] * off))
        if 0 <= x < w and 0 <= y < h:
            samples.append(tophat[y, x])
    prof[i] = np.mean(samples) if samples else 0

# smooth and threshold
prof_s = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 31), 0).ravel()
pthr = max(6.0, 0.25 * prof_s.max())
on = prof_s > pthr

runs = []
i = 0
while i < len(on):
    if on[i]:
        j = i
        while j < len(on) and on[j]:
            j += 1
        runs.append((i, j - 1))
        i = j
    else:
        i += 1

# merge close runs (gap < 25 px arc) and drop tiny ones
merged = []
for a, b in runs:
    if merged and d[a] - d[merged[-1][1]] < 25:
        merged[-1] = (merged[-1][0], b)
    else:
        merged.append((a, b))
merged = [(a, b) for a, b in merged if d[b] - d[a] > 30]

print(f"{len(merged)} stripe runs (arc px):")
for k, (a, b) in enumerate(merged):
    print(f"  S{k+1}: arc {d[a]:.0f}..{d[b]:.0f}  len {d[b]-d[a]:.0f} px  "
          f"px ({us[a]:.0f},{vs[a]:.0f}) -> ({us[b]:.0f},{vs[b]:.0f})")

# --- annotate ----------------------------------------------------------------
ann = img.copy()
for i in range(1, len(us)):
    cv2.line(ann, (int(us[i - 1]), int(vs[i - 1])), (int(us[i]), int(vs[i])),
             (255, 160, 0), 2)
for k, (a, b) in enumerate(merged):
    for i in range(a, b):
        cv2.line(ann, (int(us[i]), int(vs[i])), (int(us[i + 1]), int(vs[i + 1])),
                 (0, 0, 255), 6)
    cv2.drawMarker(ann, (int(us[a]), int(vs[a])), (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
    cv2.drawMarker(ann, (int(us[b]), int(vs[b])), (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
    cv2.putText(ann, f"S{k+1}", (int(us[(a + b) // 2]) - 20, int(vs[(a + b) // 2]) - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
cv2.imwrite("stripes_curve.jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
