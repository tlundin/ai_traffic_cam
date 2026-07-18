"""Force verified L1, then find L2-L4 along the same centre band."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

L1 = ([157, 1379], [341, 1300])
u = np.array(L1[1], dtype=np.float64) - np.array(L1[0], dtype=np.float64)
paint1 = np.linalg.norm(u)
u /= paint1
nvec = np.array([-u[1], u[0]])

# Build path starting from L1 near through far and beyond
path = []
pos = np.array(L1[0], dtype=np.float64)
# include L1 itself
for t in np.linspace(0, 1, int(paint1)):
    path.append(np.array(L1[0]) + t * (np.array(L1[1]) - np.array(L1[0])))
pos = np.array(L1[1], dtype=np.float64)
for _ in range(200):
    pos = pos + u * 5.0
    best_off, best_score = 0, -1e9
    for off in range(-35, 36):
        p = pos + off * nvec
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < 2560 and 0 <= y < 1920):
            continue
        patch = gray[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
        ring = gray[max(0, y - 16) : y + 17, max(0, x - 16) : x + 17]
        if patch.size == 0 or ring.size < 50:
            continue
        score = float(patch.mean() - np.percentile(ring, 40))
        if score > best_score:
            best_score, best_off = score, off
    snapped = pos + best_off * nvec
    path.append(snapped.copy())
    if len(path) >= 8:
        u2 = path[-1] - path[-8]
        if np.linalg.norm(u2) > 1:
            u = 0.92 * u + 0.08 * (u2 / np.linalg.norm(u2))
            u /= np.linalg.norm(u)
            nvec = np.array([-u[1], u[0]])
    if snapped[1] < 900:
        break

path = np.array(path)
bri = np.array(
    [
        float(gray[int(p[1]) - 2 : int(p[1]) + 3, int(p[0]) - 2 : int(p[0]) + 3].mean())
        for p in path
    ]
)
sm = np.convolve(bri, np.ones(9) / 9, mode="same")
base = np.convolve(bri, np.ones(41) / 41, mode="same")
resid = sm - base

# Lower threshold to catch full dash length
on = resid > max(6.0, np.percentile(resid, 55))
segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    if j - i >= 8:
        segs.append((i, j))
    i = j

print("raw segs", len(segs))
for a, b in segs[:8]:
    p0, p1 = path[a], path[b - 1]
    if p0[1] < p1[1]:
        p0, p1 = p1, p0
    print(
        f"  ({p0[0]:.0f},{p0[1]:.0f})->({p1[0]:.0f},{p1[1]:.0f}) "
        f"npts={b-a} resid={resid[a:b].mean():.1f}"
    )

# First segment should be L1; replace endpoints with verified L1
chosen = [(np.array(L1[0], float), np.array(L1[1], float))]
# Subsequent: skip anything that overlaps L1, take next 3
for a, b in segs:
    p0, p1 = path[a], path[b - 1]
    if p0[1] < p1[1]:
        p0, p1 = p1, p0
    # skip if mostly within L1 y-range
    if p0[1] > 1280:
        continue
    # skip tiny
    if np.linalg.norm(p1 - p0) < 35:
        continue
    # gap from previous far
    if np.linalg.norm(p0 - chosen[-1][1]) < 25:
        continue
    chosen.append((p0, p1))
    if len(chosen) == 4:
        break

print("chosen", len(chosen))
vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (near, far) in enumerate(chosen[:4]):
    n = [int(round(near[0])), int(round(near[1]))]
    f = [int(round(far[0])), int(round(far[1]))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 15, n[1] + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f}")

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[880:1480, 100:1200])
# close-ups of L2/L3/L4 regions
for i, (near, far) in enumerate(chosen[1:4], start=2):
    mid = 0.5 * (near + far)
    x, y = int(mid[0]), int(mid[1])
    crop = vis[max(0, y - 80) : y + 80, max(0, x - 120) : x + 120].copy()
    cv2.imwrite(f"stripe_close_L{i}.jpg", crop)

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "L1 verified; L2-L4 band-follow 2026-07-17 evening",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
print("done")
