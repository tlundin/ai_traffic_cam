"""Shift each guide left/right to max contrast on white paint, then grow to full dash."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (31, 31), 0)
diff = gray - blur

# Original (right-biased) segments from before tonight's failed snaps
seeds = [
    ([171, 1379], [483, 1233]),
    ([681, 1149], [856, 1079]),
    ([909, 1064], [1149, 965]),
    ([1193, 947], [1357, 898]),
]


def score_shift(near, far, dx):
    n = np.array(near, float) + [dx, 0]
    f = np.array(far, float) + [dx, 0]
    vals = []
    for t in np.linspace(0, 1, 40):
        p = n + (f - n) * t
        x, y = int(round(p[0])), int(round(p[1]))
        if 0 <= x < w and 0 <= y < h:
            vals.append(float(diff[y, x]))
    return float(np.mean(vals)) if vals else -1e9


def ridge(x0, y0, search=22):
    best_x, best = x0, -1e9
    for dx in range(-search, search + 1):
        x = x0 + dx
        if 0 <= x < w and 0 <= y0 < h:
            # Prefer left when nearly tied — centre line is left of right-lane marks
            s = float(diff[y0, x]) - 0.08 * max(0, dx)
            if s > best:
                best = s
                best_x = x
    return best_x


def grow(near, far):
    """Re-center on ridge then grow to paint ends."""
    n = np.array(near, float)
    f = np.array(far, float)
    # re-center several samples
    pts = []
    for t in np.linspace(0, 1, 25):
        p = n + (f - n) * t
        y = int(round(p[1]))
        x = ridge(int(round(p[0])), y, 30)
        pts.append([x, y])
    pts = np.array(pts, float)
    # fit line through bright points
    bri = np.array([float(diff[int(p[1]), int(p[0])]) for p in pts])
    keep = bri >= max(20.0, np.percentile(bri, 35))
    if keep.sum() < 5:
        keep = bri >= np.median(bri)
    good = pts[keep]
    # order by y descending (near first)
    order = np.argsort(-good[:, 1])
    good = good[order]
    mid = good[len(good) // 2]
    # direction from PCA / far-near of kept points
    if len(good) >= 2:
        direction = good[-1] - good[0]  # toward far (lower y)
        if direction[1] > 0:
            direction = -direction
    else:
        direction = f - n
    L = np.linalg.norm(direction)
    u = direction / max(L, 1)

    thr = max(18.0, float(np.percentile(bri[keep], 25)))

    def walk(start, step_dir):
        p = np.array(start, float)
        last = p.copy()
        dark = 0
        for _ in range(450):
            p = p + step_dir
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < w and 0 <= y < h):
                break
            xr = ridge(x, y, 16)
            p[0] = xr
            if float(diff[y, xr]) >= thr and float(gray[y, xr]) >= 135:
                last = p.copy()
                dark = 0
            else:
                dark += 1
                if dark > 5:
                    break
        return [int(round(last[0])), int(round(last[1]))]

    # near = higher y
    nn = walk(mid, -u)  # opposite of far direction
    ff = walk(mid, u)
    if nn[1] < ff[1]:
        nn, ff = ff, nn
    return nn, ff


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (near, far) in enumerate(seeds):
    scores = [(score_shift(near, far, dx), dx) for dx in range(-55, 25)]
    scores.sort(reverse=True)
    best_score, best_dx = scores[0]
    # Also report top few
    top = scores[:5]
    print(f"L{i+1} best_dx={best_dx} score={best_score:.1f} top={[(d, round(s,1)) for s,d in top]}")

    n = [near[0] + best_dx, near[1]]
    f = [far[0] + best_dx, far[1]]
    n, f = grow(n, f)
    print(f"  grown: {n} -> {f}  len={np.hypot(f[0]-n[0], f[1]-n[1]):.0f}")

    # old cyan
    cv2.line(vis, tuple(near), tuple(far), (255, 255, 0), 2)
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 80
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
    "note": "Max-contrast lateral snap + ridge grow onto white dashes; 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
