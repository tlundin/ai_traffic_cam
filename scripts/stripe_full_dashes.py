"""Fit full-length centre dashes using user feedback.

User: L1+L2 fragments were both on white stripe 1; L3 = start of stripe 2;
L4 ≈ stripe 3. Need 4 full paint segments matching white dashes.
"""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
assert img is not None
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Approximate centre-line direction from the known near dash region
u = np.array([341 - 157, 1300 - 1379], dtype=np.float64)
u /= np.linalg.norm(u)
nvec = np.array([-u[1], u[0]])


def contrast(p):
    x, y = int(round(p[0])), int(round(p[1]))
    if not (5 <= x < 2555 and 5 <= y < 1915):
        return -1e9
    patch = gray[y - 2 : y + 3, x - 2 : x + 3].mean()
    ring = gray[max(0, y - 16) : y + 17, max(0, x - 16) : x + 17]
    return float(patch - np.percentile(ring, 40))


def snap(p):
    best, bs = p, contrast(p)
    for off in range(-20, 21):
        q = p + off * nvec
        s = contrast(q)
        if s > bs:
            best, bs = q, s
    return best, bs


# Build a dense centre path by walking from near camera up the road,
# always snapping to the paint ridge.
path = []
pos = np.array([200.0, 1420.0])
pos, _ = snap(pos)
for _ in range(280):
    path.append(pos.copy())
    pos = pos + u * 4.0
    pos, sc = snap(pos)
    if sc < 3:
        # free-wheel a bit if contrast dips (gap / cats eye)
        pos = path[-1] + u * 4.0
    if len(path) >= 10:
        u2 = path[-1] - path[-10]
        if np.linalg.norm(u2) > 1:
            u = 0.93 * u + 0.07 * (u2 / np.linalg.norm(u2))
            u /= np.linalg.norm(u)
            nvec = np.array([-u[1], u[0]])
    if pos[1] < 880:
        break

path = np.array(path)
bri = np.array([contrast(p) for p in path])
# Smooth contrast along path
sm = np.convolve(bri, np.ones(9) / 9, mode="same")

# Paint = sustained high contrast. Use hysteresis.
hi, lo = 12.0, 6.0
on = np.zeros(len(sm), dtype=bool)
active = False
for i, v in enumerate(sm):
    if not active and v >= hi:
        active = True
    elif active and v < lo:
        active = False
    on[i] = active

segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    if j - i >= 12:  # long enough to be a real dash
        segs.append((i, j))
    i = j

print(f"path={len(path)} paint_segs={len(segs)}")
raw = []
for a, b in segs:
    # trim weak tips
    while a < b - 5 and sm[a] < hi * 0.85:
        a += 1
    while b > a + 5 and sm[b - 1] < hi * 0.85:
        b -= 1
    p0, p1 = path[a], path[b - 1]
    if p0[1] < p1[1]:
        p0, p1 = p1, p0
    L = float(np.linalg.norm(p1 - p0))
    print(
        f"  ({p0[0]:.0f},{p0[1]:.0f})->({p1[0]:.0f},{p1[1]:.0f}) "
        f"len={L:.0f}px n={b-a} mean={sm[a:b].mean():.1f}"
    )
    raw.append((p0, p1, L, sm[a:b].mean()))

# Take the first 4 substantial dashes (nearest → far)
# Prefer longer ones; merge if two fragments are almost contiguous (gap < 25px)
merged = []
for p0, p1, L, m in raw:
    if L < 40:
        continue
    if merged:
        prev0, prev1, prevL, prevm = merged[-1]
        # if this continues the previous with a tiny gap, merge
        gap = np.linalg.norm(p0 - prev1)
        if gap < 35 and p0[1] < prev0[1]:
            # extend previous far toward this far
            merged[-1] = (prev0, p1, float(np.linalg.norm(p1 - prev0)), (prevm + m) / 2)
            continue
    merged.append((p0, p1, L, m))

chosen = merged[:4]
assert len(chosen) >= 4, f"only {len(chosen)} dashes: {merged}"

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (near, far, L, _) in enumerate(chosen):
    # final lateral snap of endpoints
    n, _ = snap(near)
    f, _ = snap(far)
    if n[1] < f[1]:
        n, f = f, n
    nn = [int(round(n[0])), int(round(n[1]))]
    ff = [int(round(f[0])), int(round(f[1]))]
    cv2.line(vis, tuple(nn), tuple(ff), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (nn[0] - 12, nn[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": nn, "p2": ff, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": nn, "far": ff})
    print(f"L{i+1}: {nn} -> {ff} ({np.hypot(ff[0]-nn[0], ff[1]-nn[1]):.0f}px)")

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[850:1500, 50:1250])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Full-length centre dashes L1-L4; each maps to 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
