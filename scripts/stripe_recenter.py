"""Build dashes from contrast peaks, then recenter to full paint band midpoint."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur


def contrast_peak(y, x_seed, search=50):
    xs = list(range(max(20, x_seed - search), min(w - 20, x_seed + search)))
    cons = np.array([float(diff[y, x]) for x in xs])
    bris = np.array([float(gray[y, x]) for x in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    best_i, best = None, -1e9
    for i in range(2, len(sm) - 2):
        if sm[i] < 25 or bris[i] < 180:
            continue
        if sm[i] > best:
            best, best_i = float(sm[i]), i
    return None if best_i is None else xs[best_i]


def full_band_mid(y, x_peak, search=40):
    """Expand around peak to full bright paint; return midpoint."""
    # Walk left/right while still "paint-like" (relative to local asphalt)
    def is_paint(x):
        if not (0 <= x < w):
            return False
        # paint: bright OR strong local contrast
        return float(gray[y, x]) >= 150 and float(diff[y, x]) >= 5

    if x_peak is None or not is_paint(x_peak):
        return None
    L = x_peak
    while L > x_peak - search and is_paint(L - 1):
        L -= 1
    R = x_peak
    while R < x_peak + search and is_paint(R + 1):
        R += 1
    if R - L < 4:
        return x_peak, x_peak, x_peak
    return (L + R) / 2.0, L, R


# Gap-aware spine on contrast peaks, then recenter each point
spine = []
x, y = 180.0, 1405
vx = 2.3
step = 2
lost = 0
while y > 880:
    yi = int(y)
    search = 40 + min(50, lost * 10)
    pk = contrast_peak(yi, int(x), search)
    if pk is not None:
        mid = full_band_mid(yi, pk)
        if mid is not None:
            xm, L, R = mid
            x = float(xm)
            spine.append([x, float(yi), L, R, 1.0, float(gray[yi, int(x)])])
            hits = [p for p in spine[-6:] if p[4] > 0.5]
            if len(hits) >= 2:
                vx = (hits[-1][0] - hits[0][0]) / max(1.0, hits[0][1] - hits[-1][1]) * step
            lost = 0
            y -= step
            continue
    x = x + vx
    spine.append([x, float(yi), x, x, 0.0, float(gray[yi, int(np.clip(x, 0, w - 1))])])
    lost += 1
    y -= step

spine = np.array(spine)
print(f"spine hits={int(spine[:,4].sum())}/{len(spine)}")

# Segment by hit runs with bri
hit = spine[:, 4] > 0.5
bri = spine[:, 5]
on = hit & (bri >= 175)
# fill tiny holes
for i in range(1, len(on) - 1):
    if on[i - 1] and on[i + 1] and bri[i] >= 160:
        on[i] = True

segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    L = float(np.linalg.norm(spine[j - 1, :2] - spine[i, :2]))
    if j - i >= 8 and L >= 50:
        segs.append((i, j, L))
        print(
            f"seg y={spine[i,1]:.0f}-{spine[j-1,1]:.0f} L={L:.0f} "
            f"mean_w={(spine[i:j,3]-spine[i:j,2]).mean():.1f}"
        )
    i = j

# Take first 4 natural segs (no split)
picked = segs[:4]
assert len(picked) == 4, picked

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (a, b, L) in enumerate(picked):
    seg = spine[a:b]
    # fit through midpoints
    p1, p0 = np.polyfit(seg[:, 1], seg[:, 0], 1)
    y_n, y_f = seg[0, 1], seg[-1, 1]
    n = [int(round(p1 * y_n + p0)), int(round(y_n))]
    f = [int(round(p1 * y_f + p0)), int(round(y_f))]
    if n[1] < f[1]:
        n, f = f, n

    for t in (0.25, 0.5, 0.75):
        p = np.array(n, float) + (np.array(f, float) - n) * t
        y0, x0 = int(p[1]), int(p[0])
        pk = contrast_peak(y0, x0, 35)
        mid = full_band_mid(y0, pk) if pk else None
        if mid:
            print(
                f"L{i+1} t={t:.2f}: line={x0} mid={mid[0]:.0f} "
                f"band=[{mid[1]},{mid[2]}] dx={mid[0]-x0:.0f}"
            )

    print(f"L{i+1}: {n} -> {f}")
    # draw band edges faintly
    for p in seg[::2]:
        cv2.line(vis, (int(p[2]), int(p[1])), (int(p[3]), int(p[1])), (0, 200, 0), 1)
        cv2.circle(vis, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 3)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 70
    crop = vis[max(0, ys[0] - pad) : ys[1] + pad, max(0, xs[0] - pad) : xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{i+1}.jpg", crop)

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
    "note": "Contrast peak then recenter to full paint band midline; 4m/2m",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
