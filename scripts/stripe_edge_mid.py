"""Center chords on (left_edge+right_edge)/2 of white paint; verify overlay."""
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
    (1385, 1255, 200),
    (1150, 1070, 750),
    (1030, 990, 1000),
    (955, 910, 1170),
]


def band_edges(y, x_seed, search=50, bri_thr=155, con_thr=8):
    xs = list(range(max(20, x_seed - search), min(w - 20, x_seed + search)))
    on = [
        (float(gray[y, x]) >= bri_thr and float(diff[y, x]) >= con_thr) for x in xs
    ]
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
            runs.append((xs[i], xs[j - 1]))
        i = j
    if not runs:
        return None
    # pick run closest to seed
    left, right = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - x_seed))
    return left, right, (left + right) / 2


def sample(y_near, y_far, x_seed):
    pts = []
    x = float(x_seed)
    for y in range(y_near, y_far - 1, -2):
        e = band_edges(y, int(x))
        if e is None:
            # coast
            pts.append([x, y, 0, 0, 0])
            continue
        left, right, mid = e
        x = mid
        pts.append([mid, y, left, right, float(gray[y, int(mid)])])
    return np.array(pts, float)


vis = img.copy()
# green paint mask for verify
for y in range(900, 1450):
    for x0 in range(80, 1400, 40):
        e = band_edges(y, x0, search=25, bri_thr=155, con_thr=8)
        if e and 4 <= e[1] - e[0] <= 55:
            for x in range(int(e[0]), int(e[1]) + 1):
                vis[y, x] = (vis[y, x] * 0.5 + np.array([0, 180, 0])).astype(np.uint8)

guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (y_near, y_far, x_seed) in enumerate(bands):
    pts = sample(y_near, y_far, x_seed)
    good = pts[pts[:, 4] >= 155]
    if len(good) < 5:
        good = pts[pts[:, 4] > 0]
    # contiguous: pts where width reasonable
    widths = pts[:, 3] - pts[:, 2]
    ok = (pts[:, 4] >= 155) & (widths >= 5) & (widths <= 55)
    # longest run
    runs, j = [], 0
    while j < len(ok):
        if not ok[j]:
            j += 1
            continue
        k = j
        while k < len(ok) and ok[k]:
            k += 1
        runs.append((j, k))
        j = k
    assert runs, f"no paint for L{i+1}"
    a, b = max(runs, key=lambda r: r[1] - r[0])
    seg = pts[a:b]
    # fit x = p1*y + p0
    p1, p0 = np.polyfit(seg[:, 1], seg[:, 0], 1)
    y_n, y_f = seg[0, 1], seg[-1, 1]
    n = [int(round(p1 * y_n + p0)), int(round(y_n))]
    f = [int(round(p1 * y_f + p0)), int(round(y_f))]
    if n[1] < f[1]:
        n, f = f, n

    # Check mid vs edge-mid
    for t in (0.25, 0.5, 0.75):
        p = np.array(n, float) + (np.array(f, float) - n) * t
        e = band_edges(int(p[1]), int(p[0]))
        if e:
            print(
                f"L{i+1} t={t:.2f}: line_x={p[0]:.0f} mid={e[2]:.0f} "
                f"edges=[{e[0]},{e[1]}] dx={e[2]-p[0]:.0f}"
            )

    print(f"L{i+1}: {n} -> {f}  n={b-a} samples mean_w={(seg[:,3]-seg[:,2]).mean():.1f}")

    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 3)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    for p in seg[::2]:
        cv2.circle(vis, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
        cv2.circle(vis, (int(p[2]), int(p[1])), 1, (255, 0, 255), -1)  # left edge
        cv2.circle(vis, (int(p[3]), int(p[1])), 1, (255, 0, 255), -1)  # right edge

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
    "note": "Centered on white paint band edges; 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
