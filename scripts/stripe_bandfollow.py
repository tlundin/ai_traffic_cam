"""Find dashes 2-4 in a narrow band continuing from verified L1."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Verified L1
l1_near = np.array([157.0, 1379.0])
l1_far = np.array([341.0, 1300.0])
u = l1_far - l1_near
paint_len = np.linalg.norm(u)
u = u / paint_len
# perpendicular (left/right in image)
n = np.array([-u[1], u[0]])

# Walk along the road from L1 far, measure brightness in a narrow band
# Use adaptive: at each step, search ±25px laterally for peak contrast
pos = l1_far.copy()
path = [l1_near, l1_far]
for _ in range(120):
    pos = pos + u * 6.0
    x0 = int(pos[0])
    y0 = int(pos[1])
    if not (50 < x0 < 2500 and 850 < y0 < 1900):
        break
    best_off = 0
    best_score = -1e9
    for off in range(-30, 31):
        p = pos + off * n
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < 2560 and 0 <= y < 1920):
            continue
        # local contrast vs neighbourhood
        patch = gray[y - 4 : y + 5, x - 4 : x + 5]
        ring = gray[max(0, y - 18) : y + 19, max(0, x - 18) : x + 19]
        if patch.size == 0 or ring.size == 0:
            continue
        score = float(patch.mean() - ring.mean())
        if score > best_score:
            best_score = score
            best_off = off
    snapped = pos + best_off * n
    path.append(snapped)
    # update direction slowly using last chord
    if len(path) >= 5:
        u2 = path[-1] - path[-5]
        if np.linalg.norm(u2) > 1:
            u = 0.9 * u + 0.1 * (u2 / np.linalg.norm(u2))
            u /= np.linalg.norm(u)
            n = np.array([-u[1], u[0]])

path = np.array(path)

# Brightness along path
bri = []
for p in path:
    x, y = int(p[0]), int(p[1])
    bri.append(float(gray[y - 2 : y + 3, x - 2 : x + 3].mean()))
bri = np.array(bri)
sm = np.convolve(bri, np.ones(7) / 7, mode="same")
base = np.convolve(bri, np.ones(31) / 31, mode="same")
resid = sm - base

# Paint = high residual stretches
on = resid > max(8.0, np.percentile(resid, 65))
segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    if j - i >= 6:
        segs.append((i, j))
    i = j

print("segments", len(segs))
stripes = []
for a, b in segs:
    p0, p1 = path[a], path[b - 1]
    if p0[1] < p1[1]:
        p0, p1 = p1, p0
    L = float(np.linalg.norm(p1 - p0))
    print(
        f"  ({p0[0]:.0f},{p0[1]:.0f})->({p1[0]:.0f},{p1[1]:.0f}) "
        f"len={L:.0f} resid={resid[a:b].mean():.1f} idx={a}-{b}"
    )
    stripes.append((p0, p1, L, resid[a:b].mean()))

# Merge very close segments / take top 4 by being first along path
# Filter: keep segments with decent length (perspective: allow shorter far away)
chosen = []
for s in stripes:
    if s[2] < 25 and len(chosen) > 0:
        continue
    # skip if overlaps previous
    if chosen:
        prev = chosen[-1]
        if np.linalg.norm(s[0] - prev[1]) < 20:
            continue
    chosen.append(s)
    if len(chosen) == 4:
        break

print("chosen", len(chosen))
vis = img.copy()
# draw path faintly
for p in path[::2]:
    cv2.circle(vis, (int(p[0]), int(p[1])), 1, (0, 180, 180), -1)

guides = []
calib = []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (near, far, L, _) in enumerate(chosen[:4]):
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
    print(f"L{i+1}: {n} -> {f} ({L:.0f}px)")

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[880:1480, 120:1200])
payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre-line band-follow from verified L1, 2026-07-17 evening",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
print("done", len(calib))
