"""Shift live-fit chords left onto paint center; restore full dash lengths."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_live_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

# Live-fit endpoints, expanded along paint, then shifted left to band center
seeds = [
    ([233, 1345], [408, 1269]),
    ([770, 1113], [877, 1065]),
    ([969, 1026], [1052, 988]),
    ([1170, 935], [1245, 905]),  # lengthen L4 toward far paint
]
LEFT = 10


def peak(y, x_seed, search=45):
    xs = list(range(max(20, x_seed - search), min(w - 20, x_seed + search)))
    cons = np.array([float(diff[y, x]) for x in xs])
    bris = np.array([float(gray[y, x]) for x in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    best_i, best = None, -1e9
    for i in range(2, len(sm) - 2):
        if sm[i] < 18 or bris[i] < 160:
            continue
        sc = float(sm[i]) + 0.03 * float(bris[i])
        if sc > best:
            best, best_i = sc, i
    return xs[best_i] if best_i is not None else int(x_seed)


def band_mid(y, x_peak, search=40):
    def ok(x):
        return 0 <= x < w and float(gray[y, x]) >= 150 and float(diff[y, x]) >= 6

    if not ok(x_peak):
        x_peak = peak(y, x_peak, 55)
    L = R = x_peak
    while L > x_peak - search and ok(L - 1):
        L -= 1
    while R < x_peak + search and ok(R + 1):
        R += 1
    return (L + R) / 2.0


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (near, far) in enumerate(seeds):
    # Expand y range a bit for L1/L2
    y_n = near[1] + (30 if i == 0 else 15 if i == 1 else 5)
    y_f = far[1] - (15 if i < 2 else 5 if i == 3 else 0)
    x = float(near[0])
    pts = []
    for y in range(y_n, y_f, -2):
        pk = peak(y, int(x), 45)
        mid = band_mid(y, pk) - LEFT
        x = mid + LEFT
        pts.append([mid, y, float(gray[y, int(np.clip(mid + LEFT, 0, w - 1))])])
    pts = np.array(pts)
    on = pts[:, 2] >= 175
    runs = []
    j = 0
    while j < len(on):
        if not on[j]:
            j += 1
            continue
        k = j
        while k < len(on) and on[k]:
            k += 1
        if k - j >= 6:
            runs.append((j, k))
        j = k
    if not runs:
        runs = [(0, len(pts))]
    a, b = max(runs, key=lambda r: r[1] - r[0])
    seg = pts[a:b]
    p1, p0 = np.polyfit(seg[:, 1], seg[:, 0], 1)
    n = [int(round(p1 * seg[0, 1] + p0)), int(round(seg[0, 1]))]
    f = [int(round(p1 * seg[-1, 1] + p0)), int(round(seg[-1, 1]))]
    if n[1] < f[1]:
        n, f = f, n
    print(f"L{i+1}: {n} -> {f}")

    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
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
    "note": "Live-frame paint mid with 10px left (right-edge bias); 4m/2m",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("updated")
