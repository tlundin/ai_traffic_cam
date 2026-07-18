"""Extend stripe endpoints to full paint length, write calibration, deploy-ready."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Current best (on-centre) seeds
seeds = [
    ([157, 1379], [341, 1300]),
    ([418, 1265], [493, 1236]),
    ([688, 1147], [760, 1118]),
    # prefer the clearer farther dash as L4 (skip short 833 fragment)
    ([973, 1025], [1037, 995]),
]


def extend(near, far):
    near = np.array(near, dtype=np.float64)
    far = np.array(far, dtype=np.float64)
    u = far - near
    L = np.linalg.norm(u)
    u /= L
    n = np.array([-u[1], u[0]])

    def score(p):
        x, y = int(round(p[0])), int(round(p[1]))
        if not (2 <= x < 2558 and 2 <= y < 1918):
            return -1e9
        patch = gray[y - 2 : y + 3, x - 2 : x + 3].mean()
        ring = gray[max(0, y - 14) : y + 15, max(0, x - 14) : x + 15]
        return float(patch - np.percentile(ring, 45))

    # extend near (backward)
    p = near.copy()
    for _ in range(80):
        nxt = p - u * 3.0
        if score(nxt) < 8:
            break
        p = nxt
    near2 = p
    # extend far (forward)
    p = far.copy()
    for _ in range(80):
        nxt = p + u * 3.0
        if score(nxt) < 8:
            break
        p = nxt
    far2 = p
    # snap laterally at ends
    def snap(p):
        best, bs = p, score(p)
        for off in range(-12, 13):
            q = p + off * n
            s = score(q)
            if s > bs:
                best, bs = q, s
        return best

    near2, far2 = snap(near2), snap(far2)
    if near2[1] < far2[1]:
        near2, far2 = far2, near2
    return near2, far2


stripes = []
for i, (a, b) in enumerate(seeds, 1):
    n, f = extend(a, b)
    nn = [int(round(n[0])), int(round(n[1]))]
    ff = [int(round(f[0])), int(round(f[1]))]
    print(f"L{i}: {nn} -> {ff}  ({np.hypot(ff[0]-nn[0], ff[1]-nn[1]):.0f}px)")
    stripes.append((nn, ff))

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (n, f) in enumerate(stripes):
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[880:1480, 100:1200])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre-line L1-L4 evening refit 2026-07-17 — awaiting accept",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("updated calibration.json")
