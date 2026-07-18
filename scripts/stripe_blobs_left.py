"""Detect 4 centre-line dashes via contrast blobs (tight, left corridor)."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (31, 31), 0)
diff = gray - blur

mask = np.zeros((h, w), np.uint8)
left = np.array(
    [
        [60, 1450],
        [140, 1360],
        [250, 1280],
        [400, 1200],
        [560, 1135],
        [720, 1080],
        [880, 1025],
        [1020, 975],
        [1140, 935],
        [1240, 905],
        [1320, 880],
    ],
    dtype=np.int32,
)
right = np.array(
    [
        [260, 1450],
        [340, 1360],
        [440, 1280],
        [580, 1200],
        [730, 1135],
        [880, 1080],
        [1020, 1025],
        [1140, 975],
        [1240, 935],
        [1320, 905],
        [1380, 880],
    ],
    dtype=np.int32,
)
cv2.fillPoly(mask, [np.vstack([left, right[::-1]])], 255)

# Slightly higher contrast; less aggressive close so dashes don't merge
bw = ((diff > 32) & (gray > 145) & (mask > 0)).astype(np.uint8) * 255
bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
bw = cv2.morphologyEx(
    bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 3))
)

nlab, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
cands = []
for i in range(1, nlab):
    x, y, bw_, bh_, area = st[i]
    if area < 60 or area > 8000:
        continue
    ys, xs = np.where(lab == i)
    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), _ = rect
    L, W = max(rw, rh), min(rw, rh)
    if L < 50 or W > 40 or L / max(W, 1) < 2.5:
        continue
    # Reject absurdly long merges (one dash ~80-350px in this view)
    if L > 380:
        continue
    box = cv2.boxPoints(rect)
    e01 = np.linalg.norm(box[0] - box[1])
    e12 = np.linalg.norm(box[1] - box[2])
    if e01 >= e12:
        mids = ((box[0] + box[3]) / 2, (box[1] + box[2]) / 2)
    else:
        mids = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
    a, b = mids
    near, far = (a, b) if a[1] >= b[1] else (b, a)
    mean_c = float(diff[ys, xs].mean())
    cands.append(
        {
            "near": np.asarray(near, float),
            "far": np.asarray(far, float),
            "L": float(L),
            "W": float(W),
            "cy": float(cy),
            "cx": float(cx),
            "area": int(area),
            "con": mean_c,
        }
    )

cands.sort(key=lambda c: -c["cy"])
print(f"candidates={len(cands)}")
for i, c in enumerate(cands):
    n, f = c["near"], c["far"]
    print(
        f"  [{i}] cy={c['cy']:.0f} cx={c['cx']:.0f} "
        f"({n[0]:.0f},{n[1]:.0f})->({f[0]:.0f},{f[1]:.0f}) "
        f"L={c['L']:.0f} W={c['W']:.0f} con={c['con']:.1f} area={c['area']}"
    )


def lateral_left(prev, cand):
    direction = prev["far"] - prev["near"]
    nrm = np.linalg.norm(direction)
    if nrm < 1:
        return 0.0
    u = direction / nrm
    perp_left = np.array([-u[1], u[0]])
    v = cand["near"] - prev["far"]
    return float(np.dot(v, perp_left))


picked = []
used = set()
for c in cands:
    if id(c) in used:
        continue
    if not picked:
        if c["L"] < 70 or c["con"] < 25:
            continue
        picked.append(c)
        used.add(id(c))
        continue
    prev = picked[-1]
    if c["cy"] > prev["far"][1] + 5:
        continue
    gap = np.hypot(c["near"][0] - prev["far"][0], c["near"][1] - prev["far"][1])
    if gap < 25 or gap > 300:
        continue
    # Among peers at similar distance, pick leftmost
    peers = []
    for p in cands:
        if id(p) in used:
            continue
        if abs(p["cy"] - c["cy"]) > 50:
            continue
        if p["cy"] > prev["far"][1] + 5:
            continue
        g = np.hypot(p["near"][0] - prev["far"][0], p["near"][1] - prev["far"][1])
        if 25 <= g <= 300 and lateral_left(prev, p) > -40:
            peers.append(p)
    if not peers:
        continue
    # leftmost, then highest contrast
    choice = min(peers, key=lambda p: (p["cx"], -p["con"]))
    picked.append(choice)
    used.add(id(choice))
    if len(picked) == 4:
        break

print(f"picked={len(picked)}")
if len(picked) < 4:
    print("FALLBACK: take first 4 by y among reasonable")
    picked = [c for c in cands if c["L"] >= 55 and c["con"] >= 20][:4]

assert len(picked) == 4

# Refine endpoints: walk along paint using contrast ridge
def ridge(x0, y0, search=25):
    best_x, best = x0, -1e9
    for dx in range(-search, search + 1):
        x = x0 + dx
        if 0 <= x < w and 0 <= y0 < h:
            # prefer left slightly
            score = float(diff[y0, x]) - 0.05 * max(0, dx)
            if score > best:
                best = score
                best_x = x
    return best_x


def refine(seg):
    n, f = seg["near"].copy(), seg["far"].copy()
    d = f - n
    L = np.linalg.norm(d)
    if L < 1:
        return [int(n[0]), int(n[1])], [int(f[0]), int(f[1])]
    u = d / L
    mid = (n + f) / 2
    thr = 18.0

    def walk(start, direction):
        p = np.array(start, float)
        last = p.copy()
        dark = 0
        for _ in range(500):
            p = p + direction * 1.5
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < w and 0 <= y < h):
                break
            xr = ridge(x, y, 20)
            p[0] = xr
            if float(diff[y, xr]) >= thr and float(gray[y, xr]) >= 140:
                last = p.copy()
                dark = 0
            else:
                dark += 1
                if dark > 6:
                    break
        return [int(round(last[0])), int(round(last[1]))]

    toward_near = u if u[1] > 0 else -u
    nn = walk(mid, toward_near)
    ff = walk(mid, -toward_near)
    if nn[1] < ff[1]:
        nn, ff = ff, nn
    return nn, ff


vis = img.copy()
vis[mask > 0] = (vis[mask > 0] * 0.9 + np.array([30, 30, 0])).astype(np.uint8)
for c in cands:
    cv2.line(
        vis,
        tuple(np.round(c["near"]).astype(int)),
        tuple(np.round(c["far"]).astype(int)),
        (180, 180, 0),
        1,
    )

guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, c in enumerate(picked):
    n, f = refine(c)
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f}")
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 70
    crop = vis[max(0, ys[0] - pad) : ys[1] + pad, max(0, xs[0] - pad) : xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{i+1}.jpg", crop)

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[820:1500, 40:1400])
cv2.imwrite("stripe_bw.jpg", bw)

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre dashes via tight contrast blobs + ridge grow; 4m paint / 2m gap",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
