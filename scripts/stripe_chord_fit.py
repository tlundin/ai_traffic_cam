"""Fit straight chords maximizing contrast on white paint (no left bias)."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

# Tighter bands matching visible dashes
bands = [
    (1385, 1255, 160),   # L1
    (1150, 1070, 700),   # L2
    (1030, 990, 970),    # L3
    (960, 905, 1120),    # L4
]


def score_line(n, f, n_samp=50):
    n = np.asarray(n, float)
    f = np.asarray(f, float)
    vals = []
    for t in np.linspace(0, 1, n_samp):
        p = n + (f - n) * t
        x, y = int(round(p[0])), int(round(p[1]))
        if 0 <= x < w and 0 <= y < h:
            vals.append(float(diff[y, x]))
    return float(np.mean(vals)) if vals else -1e9


def peak_x_at_y(y, x_seed, search=55):
    xs = list(range(max(30, x_seed - search), min(w - 30, x_seed + search)))
    cons = np.array([float(diff[y, x]) for x in xs])
    bris = np.array([float(gray[y, x]) for x in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    best_i, best = None, -1e9
    for i in range(2, len(sm) - 2):
        if sm[i] < 22 or bris[i] < 175:
            continue
        sc = float(sm[i]) + 0.02 * float(bris[i])
        if sc > best:
            best, best_i = sc, i
    return xs[best_i] if best_i is not None else x_seed


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (y_near, y_far, x_seed) in enumerate(bands):
    x_n = peak_x_at_y(y_near, x_seed, 60)
    x_pred = x_n
    for y in range(y_near, y_far - 1, -3):
        x_pred = peak_x_at_y(y, int(x_pred), 35)
    x_f = peak_x_at_y(y_far, int(x_pred), 45)

    best, best_sc = None, -1e9
    # Optimize chord lateral offsets — pure score, tiny regularizer
    for dn in range(-25, 26):
        for df in range(-25, 26):
            n = [x_n + dn, y_near]
            f = [x_f + df, y_far]
            sc = score_line(n, f)
            sc -= 0.03 * (abs(dn) + abs(df))
            if sc > best_sc:
                best_sc = sc
                best = (n, f, dn, df)

    n, f, dn, df = best
    n = [int(round(n[0])), int(round(n[1]))]
    f = [int(round(f[0])), int(round(f[1]))]
    if n[1] < f[1]:
        n, f = f, n

    # Verify midpoints
    mid_scores = []
    na, fa = np.array(n, float), np.array(f, float)
    for t in (0.25, 0.5, 0.75):
        p = na + (fa - na) * t
        x0, y0 = int(p[0]), int(p[1])
        xs = range(max(0, x0 - 30), min(w, x0 + 31))
        cons = [float(diff[y0, x]) for x in xs]
        peak = list(xs)[int(np.argmax(cons))]
        mid_scores.append((t, x0, peak, peak - x0, float(diff[y0, x0])))

    print(f"L{i+1}: {n}->{f} dn={dn} df={df} score={best_sc:.1f}")
    print(f"      mids={[(t, 'dx='+str(dx), 'con='+str(round(c,1))) for t,_,peak,dx,c in mid_scores]}")

    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    cv2.circle(vis, (x_n, y_near), 4, (255, 255, 0), -1)
    cv2.circle(vis, (x_f, y_far), 4, (255, 255, 0), -1)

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
    "note": "Max-contrast straight chords on white dashes; 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
