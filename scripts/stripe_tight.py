"""Place red lines on the 4 centre dashes using tight boxes from grid reading."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def fit_tight(y_near, y_far, x0, x1, thr=20):
    y0, y1 = int(y_near), int(y_far)
    x0, x1 = int(x0), int(x1)
    roi = gray[y1 : y0 + 1, x0 : x1 + 1]
    blur = cv2.GaussianBlur(roi, (11, 11), 0)
    diff = roi - blur
    _, bw = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    bw = bw.astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 5))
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
        # reject if centroid too close to left curb (x small relative to y)
        cx, cy = pts.mean(axis=0)
        rect = cv2.minAreaRect(pts)
        (_, _), (rw, rh), _ = rect
        L, W = max(rw, rh), min(rw, rh)
        if L < 40 or W > 30 or L / max(W, 1) < 2.5:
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
            best = dict(near=near, far=far, L=float(L), W=float(W), cx=float(cx), cy=float(cy))
    return best


# Tight boxes around the centre dashes from grid inspection.
# L1 already verified correct by eye.
manual = [
    # (y_near, y_far, x0, x1, thr)  OR hardcoded near/far
    {"box": (1385, 1295, 160, 340, 18)},
    {"box": (1225, 1120, 380, 600, 18)},
    {"box": (1095, 1000, 650, 830, 16)},
    {"box": (990, 910, 870, 1030, 14)},
]

# Hardcoded fallbacks from grid reading if fit fails
fallbacks = [
    ([179, 1372], [322, 1310]),
    ([400, 1210], [580, 1130]),
    ([680, 1080], [810, 1010]),
    ([900, 975], [1010, 915]),
]

stripes = []
for i, m in enumerate(manual):
    r = fit_tight(*m["box"])
    if r is None:
        print(f"L{i+1} fit failed, using fallback")
        n, f = fallbacks[i]
        stripes.append({"near": n, "far": f})
    else:
        print(
            f"L{i+1} fit near=({r['near'][0]:.0f},{r['near'][1]:.0f}) "
            f"far=({r['far'][0]:.0f},{r['far'][1]:.0f}) L={r['L']:.0f} "
            f"cx={r['cx']:.0f}"
        )
        stripes.append(
            {
                "near": [int(round(r["near"][0])), int(round(r["near"][1]))],
                "far": [int(round(r["far"][0])), int(round(r["far"][1]))],
            }
        )

vis = img.copy()
guides = []
calib = []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, s in enumerate(stripes):
    n = list(s["near"])
    f = list(s["far"])
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    mid = ((n[0] + f[0]) // 2, (n[1] + f[1]) // 2)
    cv2.putText(
        vis, f"L{i+1}", (mid[0] - 20, mid[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[880:1450, 150:1150])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre-line L1-L4 grid-assisted 2026-07-17 evening; awaiting user accept",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
print(json.dumps(calib, indent=2))
