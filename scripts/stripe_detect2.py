"""Find centre-line stripes via bird's-eye warp + 1-D profile analysis.

1. Warp the road plane to a metric top-down view using H_full
   (X across road, Y along road; 2 cm/px).
2. The centre line lives in a narrow X band. Scan X offsets to find the
   band with the strongest stripe response (tolerates camera drift).
3. Collapse that band to a 1-D brightness profile along Y, background-
   subtract with a rolling median, threshold, and extract runs.
4. Runs are stripe candidates; snap them to the known 4 m mark / 2 m gap
   module and report each stripe's [y_start, y_end] in metres.

Annotates both the warped view and the original frame.
"""

import json
import sys

import cv2
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "road_now.jpg"
calib_path = sys.argv[2] if len(sys.argv) > 2 else "calibration.json"

img = cv2.imread(src)
assert img is not None, src
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

with open(calib_path) as f:
    calib = json.load(f)
H = np.array(calib["H_full"], dtype=float)

# --- bird's-eye warp ---------------------------------------------------------
M_PER_PX = 0.02
X_MIN, X_MAX = -2.0, 2.0
Y_MIN, Y_MAX = -2.0, 30.0
W = int((X_MAX - X_MIN) / M_PER_PX)
Hh = int((Y_MAX - Y_MIN) / M_PER_PX)

# world (X,Y) -> warped px: u = (X - X_MIN)/m, v = (Y_MAX - Y)/m  (far = top)
S = np.array([
    [1 / M_PER_PX, 0, -X_MIN / M_PER_PX],
    [0, -1 / M_PER_PX, Y_MAX / M_PER_PX],
    [0, 0, 1],
])
W_H = S @ H  # image px -> warped px
warp = cv2.warpPerspective(gray, W_H, (W, Hh))
cv2.imwrite("warp_topdown.jpg", warp)

# --- find the stripe band ----------------------------------------------------
def band_profile(x_lo, x_hi):
    c0 = int((x_lo - X_MIN) / M_PER_PX)
    c1 = int((x_hi - X_MIN) / M_PER_PX)
    band = warp[:, c0:c1].astype(np.float32)
    prof = np.median(band, axis=1)
    med = cv2.medianBlur(prof.reshape(-1, 1).astype(np.float32), 1).ravel()
    # rolling median background over ~8 m
    k = int(8.0 / M_PER_PX) | 1
    bg = np.array([np.median(prof[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(prof))])
    return prof - bg

best = None
for xc in np.arange(-0.8, 0.85, 0.1):
    p = band_profile(xc - 0.25, xc + 0.25)
    score = np.percentile(p, 98)
    if best is None or score > best[1]:
        best = (xc, score, p)
xc, score, prof = best
print(f"stripe band at X={xc:+.2f} m (response {score:.1f})")

# --- extract runs ------------------------------------------------------------
thr = max(6.0, 0.35 * prof.max())
on = prof > thr
runs = []
i = 0
while i < len(on):
    if on[i]:
        j = i
        while j < len(on) and on[j]:
            j += 1
        y_hi = Y_MAX - i * M_PER_PX      # top of run = far end
        y_lo = Y_MAX - (j - 1) * M_PER_PX
        runs.append([y_lo, y_hi])
        i = j
    else:
        i += 1

# merge runs separated by < 0.7 m (paint wear)
merged = []
for r in sorted(runs):
    if merged and r[0] - merged[-1][1] < 0.7:
        merged[-1][1] = r[1]
    else:
        merged.append(list(r))
merged = [r for r in merged if r[1] - r[0] >= 1.2]  # at least 1.2 m of paint
print("stripe runs (m):", [[round(a, 2), round(b, 2)] for a, b in merged])

# --- annotate ----------------------------------------------------------------
ann_w = cv2.cvtColor(warp, cv2.COLOR_GRAY2BGR)
c0 = int((xc - 0.25 - X_MIN) / M_PER_PX)
c1 = int((xc + 0.25 - X_MIN) / M_PER_PX)
cv2.rectangle(ann_w, (c0, 0), (c1, Hh - 1), (255, 150, 0), 2)
for k, (a, b) in enumerate(merged):
    v0 = int((Y_MAX - b) / M_PER_PX)
    v1 = int((Y_MAX - a) / M_PER_PX)
    cv2.rectangle(ann_w, (c0 - 8, v0), (c1 + 8, v1), (0, 0, 255), 2)
    cv2.putText(ann_w, f"{k + 1}: {a:.1f}-{b:.1f}m ({b - a:.1f})",
                (c1 + 14, (v0 + v1) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
cv2.imwrite("warp_annotated.jpg", ann_w)

# project stripe ends back to the original frame
Hinv = np.linalg.inv(H)
ann = img.copy()
for k, (a, b) in enumerate(merged):
    for yv, col in ((a, (0, 200, 255)), (b, (0, 0, 255))):
        p = Hinv @ np.array([xc, yv, 1.0])
        u, v = int(p[0] / p[2]), int(p[1] / p[2])
        cv2.drawMarker(ann, (u, v), col, cv2.MARKER_CROSS, 26, 3)
    p = Hinv @ np.array([xc, (a + b) / 2, 1.0])
    u, v = int(p[0] / p[2]), int(p[1] / p[2])
    cv2.putText(ann, f"S{k + 1}", (u - 10, v - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
cv2.imwrite("stripes_annotated2.jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
