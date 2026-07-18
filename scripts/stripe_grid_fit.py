"""Fit centre-line stripes from manually estimated boxes (grid-assisted)."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def fit_box(y_near, y_far, x0, x1, thr=24):
    y0, y1 = int(y_near), int(y_far)
    x0, x1 = int(x0), int(x1)
    roi = gray[y1 : y0 + 1, x0 : x1 + 1]
    blur = cv2.GaussianBlur(roi, (17, 17), 0)
    diff = roi - blur
    _, bw = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    bw = bw.astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 5))
    )
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    best = None
    best_a = 0
    for i in range(1, n):
        a = int(st[i][4])
        if a < 80:
            continue
        ys, xs = np.where(lab == i)
        pts = np.column_stack([xs.astype(np.float32) + x0, ys.astype(np.float32) + y1])
        rect = cv2.minAreaRect(pts)
        (_, _), (rw, rh), _ = rect
        L, W = max(rw, rh), min(rw, rh)
        if L < 50 or W > 36 or L / max(W, 1) < 2.8:
            continue
        ang = rect[-1]
        # accept elongated dashes along road (roughly)
        if a > best_a:
            best_a = a
            box = cv2.boxPoints(rect)
            e01 = np.linalg.norm(box[0] - box[1])
            e12 = np.linalg.norm(box[1] - box[2])
            if e01 >= e12:
                mids = ((box[0] + box[3]) / 2, (box[1] + box[2]) / 2)
            else:
                mids = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
            aa, bb = mids
            near, far = (aa, bb) if aa[1] >= bb[1] else (bb, aa)
            best = dict(near=near, far=far, L=float(L), W=float(W), area=a)
    return best


# Boxes from grid reading of centre dashes (full-res coords)
boxes = [
    # L1 near bottom-left centre dash
    (1400, 1250, 180, 320, 22),
    # L2
    (1230, 1110, 360, 620, 22),
    # L3
    (1100, 990, 640, 850, 22),
    # L4
    (1000, 900, 860, 1050, 20),
]

stripes = []
for i, b in enumerate(boxes, 1):
    r = fit_box(*b)
    print(f"seed{i}", r)
    if r is None:
        # fallback to box centre line estimate
        y_near, y_far, x0, x1, _ = b
        r = dict(
            near=np.array([(x0 + x1) / 2 - 40, y_near], dtype=np.float32),
            far=np.array([(x0 + x1) / 2 + 40, y_far], dtype=np.float32),
            L=0,
            W=0,
            area=0,
        )
        print("  fallback", r)
    stripes.append(r)

vis = img.copy()
guides = []
calib = []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, s in enumerate(stripes):
    n = [int(round(float(s["near"][0]))), int(round(float(s["near"][1])))]
    f = [int(round(float(s["far"][0]))), int(round(float(s["far"][1])))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, str(i + 1), (n[0] - 10, n[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f}")

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[880:1450, 150:1200])
# grid zoom with lines for verification
grid = vis.copy()
for x in range(0, 2560, 100):
    cv2.line(grid, (x, 880), (x, 1450), (60, 60, 60), 1)
for y in range(880, 1450, 50):
    cv2.line(grid, (150, y), (1200, y), (60, 60, 60), 1)
cv2.imwrite("stripe_proposed_grid.jpg", grid[880:1450, 150:1200])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre-line L1-L4 from grid-assisted fit 2026-07-17 evening median",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
print("wrote files")
