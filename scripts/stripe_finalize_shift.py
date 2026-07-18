"""Finalize calib: paint-band midlines with small left correction for stroke bias."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

# From stripe_recenter natural segs (good tracking), with L4 = farther dash
# Manually set from last good spine-based endpoints, then shift left
# L1 shortened to better match single dash (avoid mega-chord curve error)
raw = [
    ([170, 1375], [430, 1260]),   # L1 — shortened near dash
    ([689, 1149], [890, 1061]),   # L2
    ([967, 1027], [1062, 985]),   # L3
    ([1160, 930], [1260, 900]),   # L4 — far dash around y=930
]

LEFT_SHIFT = 8  # px — thick stroke + residual right bias


def peak(y, x_seed, search=45):
    xs = list(range(max(20, x_seed - search), min(w - 20, x_seed + search)))
    cons = np.array([float(diff[y, x]) for x in xs])
    bris = np.array([float(gray[y, x]) for x in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    best_i, best = None, -1e9
    for i in range(2, len(sm) - 2):
        if sm[i] < 22 or bris[i] < 175:
            continue
        if sm[i] > best:
            best, best_i = float(sm[i]), i
    return xs[best_i] if best_i is not None else x_seed


def band_mid(y, x_peak, search=35):
    def ok(x):
        return 0 <= x < w and float(gray[y, x]) >= 150 and float(diff[y, x]) >= 5

    if not ok(x_peak):
        return x_peak
    L = R = x_peak
    while L > x_peak - search and ok(L - 1):
        L -= 1
    while R < x_peak + search and ok(R + 1):
        R += 1
    return (L + R) / 2.0


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (near, far) in enumerate(raw):
    # Resample midline along band, then fit
    n0, f0 = np.array(near, float), np.array(far, float)
    pts = []
    x = n0[0]
    for t in np.linspace(0, 1, 40):
        p = n0 + (f0 - n0) * t
        y = int(round(p[1]))
        pk = peak(y, int(x), 40)
        xm = band_mid(y, pk)
        x = xm
        pts.append([xm - LEFT_SHIFT, y])
    pts = np.array(pts)
    p1, p0 = np.polyfit(pts[:, 1], pts[:, 0], 1)
    y_n, y_f = pts[0, 1], pts[-1, 1]
    # trim to high-bri span
    bri = np.array([float(gray[int(p[1]), int(np.clip(p[0] + LEFT_SHIFT, 0, w - 1))]) for p in pts])
    on = bri >= 190
    if on.sum() >= 8:
        idx = np.where(on)[0]
        # longest contiguous
        runs = []
        j = int(idx[0])
        while j <= idx[-1]:
            if not on[j]:
                j += 1
                continue
            k = j
            while k < len(on) and on[k]:
                k += 1
            runs.append((j, k))
            j = k
        a, b = max(runs, key=lambda r: r[1] - r[0])
        y_n, y_f = pts[a, 1], pts[b - 1, 1]
        p1, p0 = np.polyfit(pts[a:b, 1], pts[a:b, 0], 1)

    n = [int(round(p1 * y_n + p0)), int(round(y_n))]
    f = [int(round(p1 * y_f + p0)), int(round(y_f))]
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
    "note": f"Paint-band midlines with {LEFT_SHIFT}px left correction; 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
