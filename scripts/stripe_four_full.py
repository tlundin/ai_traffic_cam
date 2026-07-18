"""Set L1-L4 to full white dashes (absolute brightness thr=170)."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

spine = np.array(
    [
        [80, 1450],
        [250, 1335],
        [420, 1255],
        [580, 1188],
        [740, 1130],
        [900, 1070],
        [1060, 1010],
        [1180, 960],
        [1280, 920],
        [1360, 890],
    ],
    dtype=np.float64,
)
pts = []
for i in range(len(spine) - 1):
    a, b = spine[i], spine[i + 1]
    n = max(int(np.linalg.norm(b - a)), 1)
    for t in range(n):
        pts.append(a + (b - a) * (t / n))
pts = np.array(pts)

bri = []
for p in pts:
    x, y = int(p[0]), int(p[1])
    bri.append(float(gray[max(0, y - 3) : y + 4, max(0, x - 8) : x + 9].max()))
sm = np.convolve(np.array(bri), np.ones(5) / 5, mode="same")

thr = 170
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
    L = float(np.linalg.norm(pts[j - 1] - pts[i]))
    if j - i >= 15 and L >= 80:
        segs.append((i, j, L))
    i = j

segs = segs[:4]
assert len(segs) == 4, segs


def snap(p):
    x0, y0 = int(p[0]), int(p[1])
    best_p, best_v = p, -1.0
    for dy in range(-5, 6):
        for dx in range(-8, 9):
            x, y = x0 + dx, y0 + dy
            if 0 <= x < 2560 and 0 <= y < 1920:
                v = float(gray[y, x])
                if v > best_v:
                    best_v = v
                    best_p = np.array([x, y], float)
    return best_p


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (a, b, L) in enumerate(segs):
    near, far = snap(pts[a]), snap(pts[b - 1])
    if near[1] < far[1]:
        near, far = far, near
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

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[820:1500, 40:1400])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Full white centre dashes (abs brightness); each segment = 4m paint, 2m gaps",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
