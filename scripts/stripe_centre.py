"""Find the 4 centre-line paint dashes (not right-lane reflections)."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
assert img is not None
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = img.shape[:2]

# L1 from earlier solid detection on the near centre dash
l1_near = np.array([350.0, 1295.0])
l1_far = np.array([505.0, 1230.0])
# Re-fit L1 tightly
def fit_in_box(y_near, y_far, x0, x1, thr=26):
    y0, y1 = int(y_near), int(y_far)
    x0, x1 = int(x0), int(x1)
    roi = gray[y1 : y0 + 1, x0 : x1 + 1]
    blur = cv2.GaussianBlur(roi, (21, 21), 0)
    diff = roi - blur
    _, bw = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    bw = bw.astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 4))
    )
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    best = None
    best_a = 0
    for i in range(1, n):
        a = int(st[i][4])
        if a < 70:
            continue
        ys, xs = np.where(lab == i)
        pts = np.column_stack([xs.astype(np.float32) + x0, ys.astype(np.float32) + y1])
        rect = cv2.minAreaRect(pts)
        (_, _), (rw, rh), _ = rect
        L, W = max(rw, rh), min(rw, rh)
        if L < 45 or W > 38 or L / max(W, 1) < 2.5:
            continue
        if a > best_a:
            best_a = a
            box = cv2.boxPoints(rect)
            e01 = np.linalg.norm(box[0] - box[1])
            e12 = np.linalg.norm(box[1] - box[2])
            if e01 >= e12:
                mids = ((box[0] + box[3]) / 2, (box[1] + box[2]) / 2)
            else:
                mids = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
            aa, bb = mids
            near, far = (aa, bb) if aa[1] >= bb[1] else (bb, aa)
            best = (near, far, float(L))
    return best


l1 = fit_in_box(1320, 1210, 280, 560, 24)
print("L1", l1)
assert l1
l1_near = np.array(l1[0])
l1_far = np.array(l1[1])
u = l1_far - l1_near
u = u / np.linalg.norm(u)

# Build a centre-line corridor spine by walking up-road from L1,
# always snapping to the brightest local contrast near the predicted x.
spine = [l1_near, l1_far]
pos = l1_far.copy()
for step in range(80):
    pos = pos + u * 8.0
    x, y = int(pos[0]), int(pos[1])
    if y < 920 or y >= h - 5 or x < 200 or x >= w - 5:
        break
    # search laterally ±40px for paint peak
    x0, x1 = max(0, x - 40), min(w, x + 40)
    row = gray[y, x0:x1]
    base = np.convolve(row, np.ones(15) / 15, mode="same")
    d = row - base
    j = int(np.argmax(d))
    if d[j] > 18:
        snapped = np.array([x0 + j, y], dtype=np.float64)
        spine.append(snapped)
        # gently update direction
        if len(spine) >= 3:
            u2 = spine[-1] - spine[-3]
            nrm = np.linalg.norm(u2)
            if nrm > 1:
                u = 0.85 * u + 0.15 * (u2 / nrm)
                u = u / np.linalg.norm(u)
    else:
        spine.append(pos.copy())

spine = np.array(spine, dtype=np.float64)
print("spine points", len(spine), "end", spine[-1])

# Dense samples along spine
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
    bri.append(float(gray[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].mean()))
bri = np.array(bri)
sm = np.convolve(bri, np.ones(11) / 11, mode="same")
road = np.convolve(bri, np.ones(61) / 61, mode="same")
resid = sm - road
on = resid > max(12.0, np.percentile(resid, 70))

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

print("paint segments", len(segs))
stripes = []
for a, b in segs[:6]:
    p0, p1 = pts[a], pts[b - 1]
    if p0[1] < p1[1]:
        p0, p1 = p1, p0
    L = float(np.linalg.norm(p1 - p0))
    print(
        f"  near=({p0[0]:.0f},{p0[1]:.0f}) far=({p1[0]:.0f},{p1[1]:.0f}) len={L:.0f} "
        f"resid={resid[a:b].mean():.1f}"
    )
    stripes.append((p0, p1, L))

# Keep 4 strongest / longest among first ones along the road (near to far)
stripes = stripes[:4]
assert len(stripes) >= 4, stripes

vis = img.copy()
guides = []
calib = []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (near, far, L) in enumerate(stripes[:4]):
    n = [int(round(near[0])), int(round(near[1]))]
    f = [int(round(far[0])), int(round(far[1]))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, str(i + 1), (n[0] - 10, n[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f} ({L:.0f}px)")

# Draw spine lightly in cyan for debug
for p in spine[::2]:
    cv2.circle(vis, (int(p[0]), int(p[1])), 2, (255, 255, 0), -1)

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[900:1450, 250:1300])
payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 120,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre-line dashes refit 2026-07-17 evening; snapped along road spine",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
print("done")
