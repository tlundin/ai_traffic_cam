"""Snap L1-L4 left onto white paint ridges (fix systematic right offset)."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
assert img is not None
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
calib = json.load(open("calibration.json"))


def ridge_x(x0: int, y0: int, search: int = 45) -> tuple[int, float]:
    """Find brightest local ridge near (x0,y0), bias left if ties."""
    best_x, best_v = x0, -1.0
    y0 = int(np.clip(y0, 2, h - 3))
    for dx in range(-search, search + 1):
        x = x0 + dx
        if not (2 <= x < w - 2):
            continue
        # small vertical average to reduce noise
        v = float(gray[y0 - 2 : y0 + 3, x - 1 : x + 2].mean())
        # slight preference for left (negative dx) when nearly equal
        score = v - 0.02 * max(0, dx)
        if score > best_v:
            best_v = score
            best_x = x
    return best_x, float(gray[y0, best_x])


def sample_line(near, far, n_samp=40):
    a = np.asarray(near, float)
    b = np.asarray(far, float)
    ts = np.linspace(0, 1, n_samp)
    return np.stack([a + (b - a) * t for t in ts])


new_stripes = []
guides = []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
vis = img.copy()

for s in calib["stripes"]:
    pts = sample_line(s["near"], s["far"], 50)
    snapped = []
    dxs = []
    for p in pts:
        x0, y0 = int(round(p[0])), int(round(p[1]))
        xr, bri = ridge_x(x0, y0, search=50)
        dxs.append(xr - x0)
        snapped.append([xr, y0])
    snapped = np.array(snapped, float)
    med = float(np.median(dxs))
    print(f"L{s['line']} median_dx={med:.1f}  dx_range=[{min(dxs)},{max(dxs)}]  "
          f"mean_bri={np.mean([gray[int(p[1]), int(p[0])] for p in snapped]):.0f}")

    # Keep only points that landed on bright paint
    bri = np.array([float(gray[int(p[1]), int(p[0])]) for p in snapped])
    thr = max(150.0, float(np.percentile(bri, 40)))
    mask = bri >= thr
    if mask.sum() < 8:
        mask = bri >= np.percentile(bri, 25)
    good = snapped[mask]

    # Fit robust line: near = highest y, far = lowest y among good points
    # Use endpoints of bright run along the ordered samples
    idxs = np.where(mask)[0]
    # find longest contiguous bright run
    runs = []
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    if not runs:
        a, b = 0, len(snapped) - 1
    else:
        a, b = max(runs, key=lambda r: r[1] - r[0])
    near_p = snapped[a]
    far_p = snapped[b - 1]
    if near_p[1] < far_p[1]:
        near_p, far_p = far_p, near_p

    # Fine-snap endpoints to brightest local paint
    def snap_ep(p, win=12):
        x0, y0 = int(p[0]), int(p[1])
        best, bv = (x0, y0), -1.0
        for dy in range(-win, win + 1):
            for dx in range(-win, win + 1):
                x, y = x0 + dx, y0 + dy
                if 0 <= x < w and 0 <= y < h:
                    v = float(gray[y, x])
                    if v > bv:
                        bv = v
                        best = (x, y)
        return list(best)

    n = snap_ep(near_p)
    f = snap_ep(far_p)
    if n[1] < f[1]:
        n, f = f, n

    # Grow along paint: from midpoint walk toward near/far along fitted direction
    # until brightness drops (full dash coverage)
    mid = ((n[0] + f[0]) / 2, (n[1] + f[1]) / 2)
    d = np.array([f[0] - n[0], f[1] - n[1]], float)
    L = np.linalg.norm(d)
    if L < 1:
        d = np.array([1.0, -0.4])
        L = np.linalg.norm(d)
    u = d / L

    def walk(start, direction, max_steps=400):
        p = np.array(start, float)
        last_good = p.copy()
        dark = 0
        for _ in range(max_steps):
            p = p + direction
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < w and 0 <= y < h):
                break
            # re-center laterally on ridge each step
            xr, _ = ridge_x(x, y, search=18)
            p[0] = xr
            v = float(gray[y, xr])
            if v >= thr - 10:
                last_good = p.copy()
                dark = 0
            else:
                dark += 1
                if dark > 8:
                    break
        return [int(round(last_good[0])), int(round(last_good[1]))]

    # direction toward higher y = near (camera), lower y = far
    toward_near = u if u[1] > 0 else -u
    toward_far = -toward_near
    n = walk(mid, toward_near)
    f = walk(mid, toward_far)
    if n[1] < f[1]:
        n, f = f, n

    print(f"  -> {n} -> {f}  len={np.hypot(f[0]-n[0], f[1]-n[1]):.0f}px")
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{s['line']}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    # also draw old in cyan for comparison
    cv2.line(vis, tuple(s["near"]), tuple(s["far"]), (255, 255, 0), 2)

    li = s["line"] - 1
    new_stripes.append({"line": s["line"], "y_m": ym[li], "near": n, "far": f})
    guides.append(
        {"label": f"L{s['line']}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[820:1500, 40:1400])
# crop close-ups
for i, s in enumerate(new_stripes):
    n, f = s["near"], s["far"]
    xs = sorted([n[0], f[0]])
    ys = sorted([n[1], f[1]])
    pad = 60
    crop = vis[max(0, ys[0] - pad): ys[1] + pad, max(0, xs[0] - pad): xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{s['line']}.jpg", crop)

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": new_stripes,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Snapped left onto white paint ridges; each segment = 4m paint, 2m gaps",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
