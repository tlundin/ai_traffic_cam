"""4 natural dashes on gap-aware leftmost white-paint spine."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur


def find_peak(y, x_pred, search):
    x0 = int(round(x_pred))
    xs = list(range(max(30, x0 - search), min(w - 30, x0 + search)))
    if len(xs) < 8:
        return None
    cons = np.array([float(diff[y, xx]) for xx in xs])
    bris = np.array([float(gray[y, xx]) for xx in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    peaks = []
    for i in range(2, len(sm) - 2):
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 18:
            peaks.append((xs[i], float(sm[i]), float(bris[i])))
    if not peaks:
        return None
    strong = [p for p in peaks if p[1] >= 28 and p[2] >= 185]
    if not strong:
        strong = [p for p in peaks if p[1] >= 20 and p[2] >= 165]
    if not strong:
        p = max(peaks, key=lambda t: t[1])
        if abs(p[0] - x_pred) < search * 0.35 and p[1] > 15:
            return p
        return None
    max_c = max(p[1] for p in strong)
    strong = [p for p in strong if p[1] >= 0.5 * max_c]
    return min(
        strong,
        key=lambda p: abs(p[0] - x_pred) * 0.5
        + 0.15 * max(0, p[0] - x_pred)
        - 0.02 * p[1],
    )


spine = []
x, y = 175.0, 1410
vx = 2.2
step = 2
lost = 0
while y > 875:
    yi = int(y)
    search = 35 + min(55, lost * 8)
    peak = find_peak(yi, x, search)
    if peak is not None and peak[2] >= 170:
        x = float(peak[0])
        spine.append([x, float(yi), peak[1], peak[2], 1.0])
        hits = [p for p in spine[-8:] if p[4] > 0.5]
        if len(hits) >= 2:
            vx = (hits[-1][0] - hits[0][0]) / max(1.0, hits[0][1] - hits[-1][1]) * step
        lost = 0
    else:
        x = x + vx
        spine.append([x, float(yi), 0.0, float(gray[yi, int(np.clip(x, 0, w - 1))]), 0.0])
        lost += 1
    y -= step

spine = np.array(spine)
bri = spine[:, 3]
con = spine[:, 2]
hit = spine[:, 4] > 0.5
sm_bri = np.convolve(bri, np.ones(5) / 5, mode="same")
base = np.convolve(bri, np.ones(31) / 31, mode="same")
resid = sm_bri - base
on = (hit & (bri >= 200) & (con >= 25)) | ((resid > 25) & (bri >= 200))

# Slightly dilate on-paint to bridge tiny holes inside a dash
on2 = on.copy()
for i in range(2, len(on) - 2):
    if on[i - 1] or on[i + 1]:
        if bri[i] >= 180:
            on2[i] = True
on = on2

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
        segs.append((i, j, L, float(bri[i:j].mean())))
        print(f"seg y={spine[i,1]:.0f}-{spine[j-1,1]:.0f} L={L:.0f} bri={bri[i:j].mean():.0f}")
    i = j

# Prefer exactly 4: if we have more, keep longest in successive y-bands;
# if fewer, lower threshold.
if len(segs) > 4:
    # merge if gap between segs is tiny
    merged = [segs[0]]
    for s in segs[1:]:
        prev = merged[-1]
        gap = float(np.linalg.norm(spine[s[0], :2] - spine[prev[1] - 1, :2]))
        if gap < 30:
            a = prev[0]
            b = s[1]
            L = float(np.linalg.norm(spine[b - 1, :2] - spine[a, :2]))
            merged[-1] = (a, b, L, float(bri[a:b].mean()))
        else:
            merged.append(s)
    segs = merged

# If still >4, take first 4 (near→far)
# If L4 is short, try to extend using later hits on spine
picked = segs[:4]
assert len(picked) >= 3, picked

# Ensure we have 4: if only 3, find another bright run further along spine
if len(picked) == 3:
    last_b = picked[-1][1]
    # search remaining spine for another run
    i = last_b + 5
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        L = float(np.linalg.norm(spine[j - 1, :2] - spine[i, :2]))
        if j - i >= 6 and L >= 40:
            picked.append((i, j, L, float(bri[i:j].mean())))
            break
        i = j

# Extend each segment endpoints slightly while still on strong paint
def polish(a, b):
    # expand backward
    while a > 0 and hit[a - 1] and bri[a - 1] >= 190 and con[a - 1] >= 20:
        a -= 1
    while b < len(spine) and b < len(hit) and hit[b] and bri[b] >= 190 and con[b] >= 20:
        b += 1
    return a, b


vis = img.copy()
for p in spine[::2]:
    col = (0, 255, 255) if p[4] > 0.5 else (160, 160, 60)
    cv2.circle(vis, (int(p[0]), int(p[1])), 1, col, -1)

guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
# If we have 5+, pick 4 with best spacing matching 6m modules roughly
if len(picked) >= 4:
    picked = picked[:4]
else:
    raise SystemExit(f"only {len(picked)} dashes: {picked}")

for i, (a, b, L, _) in enumerate(picked):
    a, b = polish(a, b)
    near = spine[a, :2]
    far = spine[min(b - 1, len(spine) - 1), :2]
    if near[1] < far[1]:
        near, far = far, near
    n = [int(round(near[0])), int(round(near[1]))]
    f = [int(round(far[0])), int(round(far[1]))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f} ({np.hypot(f[0]-n[0], f[1]-n[1]):.0f}px)")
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
    "note": "Natural dashes on gap-aware leftmost white ridge; 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
