"""Grow full white dashes from user-corrected seed fragments."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def contrast(x, y):
    x, y = int(round(x)), int(round(y))
    if not (5 <= x < 2555 and 5 <= y < 1915):
        return -1e9
    patch = gray[y - 2 : y + 3, x - 2 : x + 3].mean()
    ring = gray[max(0, y - 15) : y + 16, max(0, x - 15) : x + 16]
    return float(patch - np.percentile(ring, 40))


def grow_dash(near, far, min_score=14.0, max_steps=100):
    """Extend endpoints along the dash axis while still on bright paint."""
    near = np.array(near, dtype=np.float64)
    far = np.array(far, dtype=np.float64)
    u = far - near
    u /= np.linalg.norm(u)
    n = np.array([-u[1], u[0]])

    def snap(p):
        best, bs = p, contrast(p[0], p[1])
        for off in range(-10, 11):
            q = p + off * n
            s = contrast(q[0], q[1])
            if s > bs:
                best, bs = q, s
        return best, bs

    # extend backward (near end, higher y)
    p, s = snap(near)
    for _ in range(max_steps):
        nxt = p - u * 2.5
        nxt, ns = snap(nxt)
        if ns < min_score:
            break
        p, s = nxt, ns
    near2 = p

    # extend forward (far end)
    p, s = snap(far)
    for _ in range(max_steps):
        nxt = p + u * 2.5
        nxt, ns = snap(nxt)
        if ns < min_score:
            break
        p, s = nxt, ns
    far2 = p

    if near2[1] < far2[1]:
        near2, far2 = far2, near2
    return near2, far2


# --- Stripe 1: merge old L1+L2 fragments, then grow both ways ---
# Old L1 mid-fragment + old L2 tip of same white dash
s1_near_seed = [157, 1379]
s1_far_seed = [493, 1236]  # end of old L2 = end region of stripe 1
# Also push near further back: user said L1 started halfway in
s1_u = np.array(s1_far_seed, float) - np.array(s1_near_seed, float)
s1_u /= np.linalg.norm(s1_u)
# start a bit before the old mid point
s1_near_seed = (np.array(s1_near_seed, float) - 120 * s1_u).tolist()

# --- Stripe 2: old L3 starts exactly at beginning; grow forward only mostly ---
s2_near_seed = [688, 1147]
s2_far_seed = [760, 1118]

# --- Stripe 3: old L4 almost complete; grow back a little then forward ---
s3_near_seed = [950, 1035]  # a bit before old L4 near
s3_far_seed = [1037, 995]

# --- Stripe 4: search beyond stripe 3 along the same direction ---
s3_u = np.array(s3_far_seed, float) - np.array(s3_near_seed, float)
s3_u /= np.linalg.norm(s3_u)
# skip ~2m gap (~0.5 * typical dash length in px at this range ~50px)
gap = 55
s4_near_seed = (np.array(s3_far_seed, float) + gap * s3_u).tolist()
s4_far_seed = (np.array(s4_near_seed, float) + 90 * s3_u).tolist()

seeds = [
    (s1_near_seed, s1_far_seed, 13.0),
    (s2_near_seed, s2_far_seed, 13.0),
    (s3_near_seed, s3_far_seed, 12.0),
    (s4_near_seed, s4_far_seed, 11.0),
]

stripes = []
for i, (a, b, thr) in enumerate(seeds, 1):
    n, f = grow_dash(a, b, min_score=thr)
    nn = [int(round(n[0])), int(round(n[1]))]
    ff = [int(round(f[0])), int(round(f[1]))]
    # keep in frame
    nn[0] = int(np.clip(nn[0], 0, 2559))
    nn[1] = int(np.clip(nn[1], 0, 1919))
    ff[0] = int(np.clip(ff[0], 0, 2559))
    ff[1] = int(np.clip(ff[1], 0, 1919))
    L = float(np.hypot(ff[0] - nn[0], ff[1] - nn[1]))
    print(f"L{i}: {nn} -> {ff}  ({L:.0f}px) thr={thr}")
    stripes.append((nn, ff))

# Ensure they don't overlap oddly: each next should start further up-road
for i in range(1, 4):
    if stripes[i][0][1] > stripes[i - 1][1][1] - 10:
        print(f"WARNING: L{i+1} may overlap L{i}")

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (n, f) in enumerate(stripes):
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[850:1500, 40:1200])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Full white dashes L1-L4 from user feedback; each = 4m paint",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("updated calibration.json")
