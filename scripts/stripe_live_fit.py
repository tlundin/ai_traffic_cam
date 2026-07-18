"""Fit L1-L4 on fresh live frame to white paint band midlines."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_live_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

bands = [
    (1375, 1260, 200),
    (1145, 1065, 760),
    (1030, 985, 1000),
    (935, 900, 1185),
]


def peak(y, x_seed, search=50):
    xs = list(range(max(20, x_seed - search), min(w - 20, x_seed + search)))
    cons = np.array([float(diff[y, x]) for x in xs])
    bris = np.array([float(gray[y, x]) for x in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    best_i, best = None, -1e9
    for i in range(2, len(sm) - 2):
        if sm[i] < 20 or bris[i] < 170:
            continue
        sc = float(sm[i]) + 0.03 * float(bris[i])
        if sc > best:
            best, best_i = sc, i
    return xs[best_i] if best_i is not None else int(x_seed)


def band_mid(y, x_peak, search=40):
    def ok(x):
        return 0 <= x < w and float(gray[y, x]) >= 155 and float(diff[y, x]) >= 8

    if not ok(x_peak):
        # seek nearby
        x_peak = peak(y, x_peak, 60)
        if not ok(x_peak):
            return float(x_peak), x_peak, x_peak
    L = R = x_peak
    while L > x_peak - search and ok(L - 1):
        L -= 1
    while R < x_peak + search and ok(R + 1):
        R += 1
    return (L + R) / 2.0, L, R


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (y_near, y_far, x_seed) in enumerate(bands):
    pts = []
    x = float(x_seed)
    for y in range(y_near, y_far - 1, -2):
        pk = peak(y, int(x), 45)
        mid, L, R = band_mid(y, pk)
        x = mid
        pts.append([mid, y, L, R, float(gray[y, int(mid)]), float(diff[y, int(mid)])])
    pts = np.array(pts)
    on = (pts[:, 4] >= 180) & (pts[:, 5] >= 15) & ((pts[:, 3] - pts[:, 2]) >= 4)
    runs = []
    j = 0
    while j < len(on):
        if not on[j]:
            j += 1
            continue
        k = j
        while k < len(on) and on[k]:
            k += 1
        if k - j >= 5:
            runs.append((j, k))
        j = k
    if not runs:
        on = pts[:, 4] >= 165
        j = 0
        while j < len(on):
            if not on[j]:
                j += 1
                continue
            k = j
            while k < len(on) and on[k]:
                k += 1
            if k - j >= 4:
                runs.append((j, k))
            j = k
    a, b = max(runs, key=lambda r: r[1] - r[0])
    seg = pts[a:b]
    p1, p0 = np.polyfit(seg[:, 1], seg[:, 0], 1)
    y_n, y_f = seg[0, 1], seg[-1, 1]
    n = [int(round(p1 * y_n + p0)), int(round(y_n))]
    f = [int(round(p1 * y_f + p0)), int(round(y_f))]
    if n[1] < f[1]:
        n, f = f, n

    # verify
    for t in (0.3, 0.5, 0.7):
        p = np.array(n, float) + (np.array(f, float) - n) * t
        y0, x0 = int(p[1]), int(p[0])
        print(
            f"L{i+1} t={t:.1f}: x={x0} bri={gray[y0,x0]:.0f} con={diff[y0,x0]:.0f}"
        )
    print(f"L{i+1}: {n} -> {f}  w={(seg[:,3]-seg[:,2]).mean():.1f}")

    for p in seg[::2]:
        cv2.line(vis, (int(p[2]), int(p[1])), (int(p[3]), int(p[1])), (0, 220, 0), 1)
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
cv2.imwrite("stripe_live_zoom.jpg", vis[820:1500, 40:1400])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Refit on live frame 2026-07-17; paint band midlines; 4m/2m",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
