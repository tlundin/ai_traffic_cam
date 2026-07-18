"""Snap chords to MIDLINE of white paint bands (not contrast edge)."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

bands = [
    (1385, 1255, 160),
    (1150, 1070, 700),
    (1030, 990, 970),
    (955, 910, 1125),
]


def paint_band_mid(y, x_seed, search=55, bri_thr=175, con_thr=18):
    """Return midline x of the bright paint run nearest x_seed."""
    xs = list(range(max(20, x_seed - search), min(w - 20, x_seed + search)))
    on = []
    for x in xs:
        on.append(float(gray[y, x]) >= bri_thr and float(diff[y, x]) >= con_thr)
    runs = []
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        if j - i >= 3:
            runs.append((i, j))
        i = j
    if not runs:
        # fallback: brightest x
        bris = [float(gray[y, x]) for x in xs]
        return xs[int(np.argmax(bris))]
    # pick run whose midpoint is closest to seed
    def mid_of(r):
        return (xs[r[0]] + xs[r[1] - 1]) / 2

    a, b = min(runs, key=lambda r: abs(mid_of(r) - x_seed))
    # Also require decent mean brightness
    return int(round((xs[a] + xs[b - 1]) / 2.0))


def sample_mids(y_near, y_far, x_seed):
    pts = []
    x = x_seed
    for y in range(y_near, y_far - 1, -2):
        x = paint_band_mid(y, int(x), search=50)
        pts.append([x, y, float(gray[y, x]), float(diff[y, x])])
        # keep seed tracking
    return np.array(pts, float)


def fit_chord(pts):
    """Least-squares line through midline points; return near/far endpoints."""
    # Keep only strong paint samples
    keep = (pts[:, 2] >= 180) & (pts[:, 3] >= 15)
    if keep.sum() < 6:
        keep = pts[:, 2] >= np.percentile(pts[:, 2], 40)
    good = pts[keep]
    # near = max y, far = min y among good
    order = np.argsort(-good[:, 1])
    good = good[order]
    # Fit x = a + b*y  (stable for nearly vertical-ish in image... actually x increases as y decreases)
    ys = good[:, 1]
    xs = good[:, 0]
    b, a = np.polyfit(ys, xs, 1)  # x = b*y + a
    y_n, y_f = float(good[0, 1]), float(good[-1, 1])
    # Only use continuous run: longest contiguous keep block in original pts order
    # Re-extract contiguous from pts by y
    on = keep
    runs = []
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        runs.append((i, j))
        i = j
    if runs:
        a_i, b_i = max(runs, key=lambda r: r[1] - r[0])
        seg = pts[a_i:b_i]
        y_n = float(seg[0, 1])  # pts go near→far (decreasing y)
        y_f = float(seg[-1, 1])
        # refit on seg
        b, a = np.polyfit(seg[:, 1], seg[:, 0], 1)
    x_n = b * y_n + a
    x_f = b * y_f + a
    n = [int(round(x_n)), int(round(y_n))]
    f = [int(round(x_f)), int(round(y_f))]
    if n[1] < f[1]:
        n, f = f, n
    return n, f, seg if runs else good


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (y_near, y_far, x_seed) in enumerate(bands):
    pts = sample_mids(y_near, y_far, x_seed)
    n, f, seg = fit_chord(pts)

    # Measure: at mid, compare line to band mid and to left/right edges
    mid = (np.array(n, float) + np.array(f, float)) / 2
    y0 = int(mid[1])
    x_line = int(mid[0])
    x_mid = paint_band_mid(y0, x_line, 40)
    # edges
    xs = list(range(x_mid - 40, x_mid + 41))
    on = [float(gray[y0, x]) >= 175 and float(diff[y0, x]) >= 15 for x in xs]
    if any(on):
        left = xs[on.index(True)]
        right = xs[len(on) - 1 - on[::-1].index(True)]
    else:
        left = right = x_mid

    print(
        f"L{i+1}: {n}->{f}  mid_line={x_line} band_mid={x_mid} "
        f"edges=[{left},{right}] dx_to_mid={x_mid-x_line} width={right-left}"
    )

    # If systematic left of mid, shift chord by dx
    dx = x_mid - x_line
    if abs(dx) >= 2:
        n = [n[0] + dx, n[1]]
        f = [f[0] + dx, f[1]]
        print(f"      shifted by dx={dx} -> {n}->{f}")

    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    for p in seg[::3]:
        cv2.circle(vis, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)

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
    "note": "Midline of white paint bands (not contrast edge); 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
