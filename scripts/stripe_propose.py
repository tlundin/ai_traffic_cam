"""Fit 4 centre-line stripes and write proposed calibration + annotated image."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def fit_stripe(y_near, y_far, x0, x1, thr=28):
    y0, y1 = y_near, y_far
    roi = gray[y1 : y0 + 1, x0 : x1 + 1]
    blur = cv2.GaussianBlur(roi, (21, 21), 0)
    diff = roi - blur
    _, bw = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    bw = bw.astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 3))
    )
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    best = None
    best_a = 0
    for i in range(1, n):
        a = int(st[i][4])
        if a < 60:
            continue
        ys, xs = np.where(lab == i)
        pts = np.column_stack([xs.astype(np.float32) + x0, ys.astype(np.float32) + y1])
        rect = cv2.minAreaRect(pts)
        (cx, cy), (rw, rh), _ = rect
        L, W = max(rw, rh), min(rw, rh)
        if L < 40 or W > 40 or L / max(W, 1) < 2.2:
            continue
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
            best = dict(near=near, far=far, L=float(L), W=float(W))
    return best


specs = [
    (1320, 1210, 250, 560, 26),
    (1160, 1050, 650, 920, 30),
    (1040, 980, 930, 1080, 28),
    (985, 940, 1070, 1165, 28),
]
stripes = []
for i, sp in enumerate(specs, 1):
    r = fit_stripe(*sp)
    assert r is not None, f"failed L{i}"
    stripes.append(r)

vis = img.copy()
guides = []
calib_stripes = []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, s in enumerate(stripes):
    n = [int(round(s["near"][0])), int(round(s["near"][1]))]
    f = [int(round(s["far"][0])), int(round(s["far"][1]))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, str(i), (n[0] - 8, n[1] + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 3
    )
    calib_stripes.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f}  ({s['L']:.0f}px)")
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[900:1400, 250:1300])
payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib_stripes,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 120,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Stripe ruler re-fit from evening median 2026-07-17; red lines = paint dashes L1..L4",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
print("wrote stripe_proposed.jpg / .json")
