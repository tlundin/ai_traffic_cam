"""Place L1-L4 on white-dash midlines; no aggressive grow (endpoints = bright run)."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (31, 31), 0)
diff = gray - blur

seeds = [
    ([171, 1379], [483, 1233]),
    ([681, 1149], [856, 1079]),
    ([909, 1064], [1149, 965]),
    ([1193, 947], [1357, 898]),
]


def paint_midline(x0, y0, search=50, con_thr=22.0, bri_thr=145.0):
    xs, vs = [], []
    for dx in range(-search, search + 1):
        x = x0 + dx
        if 0 <= x < w:
            xs.append(x)
            ok = float(gray[y0, x]) >= bri_thr
            vs.append(float(diff[y0, x]) if ok else -999.0)
    on = [v >= con_thr for v in vs]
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
    if not runs:
        best_i = int(np.argmax(vs))
        return xs[best_i], vs[best_i]
    def score(r):
        a, b = r
        mid = (xs[a] + xs[b - 1]) / 2
        return -abs(mid - x0) + 0.4 * (b - a) + 0.04 * float(np.mean(vs[a:b])) - 0.03 * max(0, mid - x0)
    a, b = max(runs, key=score)
    mid = int(round((xs[a] + xs[b - 1]) / 2))
    return mid, float(np.mean(vs[a:b]))


vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]

for i, (near, far) in enumerate(seeds):
    best_pts, best_sc, best_dx = None, -1e9, 0
    for pre_dx in range(-45, 12, 1):
        a = np.array([near[0] + pre_dx, near[1]], float)
        b = np.array([far[0] + pre_dx, far[1]], float)
        pts = []
        for t in np.linspace(0, 1, 45):
            p = a + (b - a) * t
            y = int(round(p[1]))
            if not (0 <= y < h):
                continue
            x, c = paint_midline(int(round(p[0])), y)
            pts.append([x, y, c, float(gray[y, x])])
        pts = np.array(pts, float)
        # score continuous bright coverage near seed
        thr = max(20.0, float(np.percentile(pts[:, 2], 50)))
        on = pts[:, 2] >= thr
        # longest run
        runs, j0 = [], 0
        while j0 < len(on):
            if not on[j0]:
                j0 += 1
                continue
            j1 = j0
            while j1 < len(on) and on[j1]:
                j1 += 1
            runs.append((j0, j1))
            j0 = j1
        if not runs:
            continue
        ra, rb = max(runs, key=lambda r: r[1] - r[0])
        run_len = rb - ra
        run_con = float(pts[ra:rb, 2].mean())
        # prefer left shift (negative pre_dx) when scores close — user: red was right of white
        sc = run_len * 2.0 + run_con - 0.15 * abs(pre_dx) - 0.25 * max(0, pre_dx)
        if sc > best_sc:
            best_sc = sc
            best_pts = (pts, ra, rb, thr)
            best_dx = pre_dx

    pts, ra, rb, thr = best_pts
    seg = pts[ra:rb]
    # lightly extend a few steps while still on paint midline
    def try_extend(idx, step):
        cur = pts[idx].copy()
        last = cur[:2].copy()
        # direction along seed
        u = np.array([far[0] - near[0], far[1] - near[1]], float)
        u = u / max(np.linalg.norm(u), 1) * step
        p = last.copy()
        dark = 0
        for _ in range(80):
            p = p + u
            y = int(round(p[1]))
            if not (0 <= y < h):
                break
            x, c = paint_midline(int(round(p[0])), y, search=24, con_thr=max(16, thr - 6))
            if c >= thr - 6 and float(gray[y, x]) >= 135:
                last = np.array([x, y], float)
                dark = 0
            else:
                dark += 1
                if dark > 3:
                    break
        return last

    near_p = try_extend(ra, -1)  # toward near (if seed near->far, -u increases y)
    far_p = try_extend(rb - 1, +1)
    # Ensure orientation from actual y
    if near_p[1] < far_p[1]:
        # try_extend directions might be wrong; use seg endpoints + correct extend
        p0 = seg[0, :2]
        p1 = seg[-1, :2]
        if p0[1] >= p1[1]:
            near_p, far_p = p0, p1
        else:
            near_p, far_p = p1, p0
        # extend properly by y
        u = far_p - near_p
        u = u / max(np.linalg.norm(u), 1)

        def walk(start, direction):
            p = np.array(start, float)
            last = p.copy()
            dark = 0
            for _ in range(100):
                p = p + direction * 2
                y = int(round(p[1]))
                if not (0 <= y < h):
                    break
                x, c = paint_midline(int(round(p[0])), y, search=22, con_thr=max(16, thr - 6))
                p[0] = x
                if c >= thr - 6 and gray[y, x] >= 135:
                    last = p.copy()
                    dark = 0
                else:
                    dark += 1
                    if dark > 3:
                        break
            return last

        near_p = walk(near_p, -u)
        far_p = walk(far_p, u)

    n = [int(round(near_p[0])), int(round(near_p[1]))]
    f = [int(round(far_p[0])), int(round(far_p[1]))]
    if n[1] < f[1]:
        n, f = f, n

    print(
        f"L{i+1} pre_dx={best_dx} sc={best_sc:.1f} thr={thr:.1f} "
        f"{n}->{f} len={np.hypot(f[0]-n[0], f[1]-n[1]):.0f}"
    )

    cv2.line(vis, tuple(near), tuple(far), (255, 255, 0), 2)
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    for p in pts[ra:rb:2]:
        cv2.circle(vis, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)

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
    "note": "White-dash midlines (left-biased); 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
