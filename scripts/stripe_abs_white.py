"""Full white dashes via absolute brightness along the centre line."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Centre-line spine through the dashed marks (from user-validated geometry)
spine_ctrl = np.array(
    [
        [80, 1450],
        [160, 1385],
        [250, 1335],
        [340, 1290],
        [420, 1255],
        [500, 1220],
        [580, 1188],
        [660, 1160],
        [740, 1130],
        [820, 1100],
        [900, 1070],
        [980, 1040],
        [1060, 1010],
        [1140, 980],
        [1220, 950],
    ],
    dtype=np.float64,
)

# Dense samples
pts = []
for i in range(len(spine_ctrl) - 1):
    a, b = spine_ctrl[i], spine_ctrl[i + 1]
    n = max(int(np.linalg.norm(b - a)), 1)
    for t in range(n):
        pts.append(a + (b - a) * (t / n))
pts = np.array(pts)

# At each point, take max brightness in a small lateral window (paint ridge)
bri = []
for p in pts:
    x, y = int(p[0]), int(p[1])
    # direction approx
    window = gray[max(0, y - 3) : y + 4, max(0, x - 8) : x + 9]
    bri.append(float(window.max()) if window.size else 0)
bri = np.array(bri)
sm = np.convolve(bri, np.ones(5) / 5, mode="same")

# White paint is bright in absolute terms
# Asphalt ~70-140, paint ~180-255 in this evening frame
paint_thr = 175
on = sm >= paint_thr

# Also require local peak vs neighbours 15px away along path
peak = np.zeros_like(on)
for i in range(15, len(sm) - 15):
    if sm[i] >= paint_thr and sm[i] >= sm[i - 15] - 5 and sm[i] >= sm[i + 15] - 5:
        peak[i] = True
on = on & (peak | on)  # keep sustained bright runs
# simpler: just absolute
on = sm >= paint_thr

segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    if j - i >= 20:
        segs.append((i, j))
    i = j

print(f"samples={len(pts)} thr={paint_thr} segs={len(segs)}")
for a, b in segs:
    print(
        f"  idx {a}-{b}  ({pts[a][0]:.0f},{pts[a][1]:.0f})"
        f"->({pts[b-1][0]:.0f},{pts[b-1][1]:.0f}) "
        f"len={np.linalg.norm(pts[b-1]-pts[a]):.0f} meanbri={sm[a:b].mean():.0f}"
    )

# Print brightness profile summary for tuning
print("bri percentiles", [round(float(np.percentile(sm, p)), 1) for p in (50, 75, 90, 95, 99)])

# Try several thresholds and pick the one yielding 4 reasonable dashes
best = None
for thr in range(160, 210, 5):
    on = sm >= thr
    segs = []
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        length = np.linalg.norm(pts[j - 1] - pts[i])
        if j - i >= 18 and 50 <= length <= 450:
            segs.append((i, j, length))
        i = j
    # nearest 4
    segs = segs[:6]
    print(f"thr={thr} n={len(segs)} lens={[round(s[2]) for s in segs]}")
    if len(segs) >= 4:
        # prefer thr that gives decreasing-ish lengths and ~4 segs
        score = abs(len(segs) - 4) * 100
        # prefer first 4 having decent lengths
        lens = [s[2] for s in segs[:4]]
        if min(lens) < 55:
            score += 50
        if best is None or score < best[0]:
            best = (score, thr, segs[:4])

assert best is not None, "no thr found 4 dashes"
score, thr, segs = best
print(f"selected thr={thr} score={score}")

stripes = []
for a, b, L in segs:
    p0, p1 = pts[a], pts[b - 1]
    # snap endpoints to brightest nearby
    def snap(p):
        x0, y0 = int(p[0]), int(p[1])
        best_p, best_v = p, -1
        for dy in range(-4, 5):
            for dx in range(-6, 7):
                x, y = x0 + dx, y0 + dy
                if 0 <= x < 2560 and 0 <= y < 1920:
                    v = gray[y, x]
                    if v > best_v:
                        best_v = v
                        best_p = np.array([x, y], float)
        return best_p

    near, far = snap(p0), snap(p1)
    if near[1] < far[1]:
        near, far = far, near
    stripes.append((near, far, L))

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (near, far, L) in enumerate(stripes):
    n = [int(round(near[0])), int(round(near[1]))]
    f = [int(round(far[0])), int(round(far[1]))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f} ({np.hypot(f[0]-n[0], f[1]-n[1]):.0f}px)")

# Draw spine lightly for debug in a separate image
dbg = vis.copy()
for p in pts[::3]:
    cv2.circle(dbg, (int(p[0]), int(p[1])), 1, (255, 200, 0), -1)
cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[850:1500, 40:1250])
cv2.imwrite("stripe_spine_debug.jpg", dbg[850:1500, 40:1250])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": f"Full dashes via absolute brightness thr={thr}; each = 4m paint",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
