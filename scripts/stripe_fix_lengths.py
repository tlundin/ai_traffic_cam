"""L1/L2: more far-end length; L4: short segment on 4th dash only."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_live_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

# Laterally-good short base
L1 = np.array([[160.0, 1373.0], [432.0, 1255.0]])
L2 = np.array([[727.0, 1128.0], [882.0, 1060.0]])
L3 = np.array([[960.0, 1027.0], [1043.0, 989.0]])
old_L4 = np.array([[1171.0, 935.0], [1251.0, 905.0]])


def unit(a, b):
    d = b - a
    return d / max(np.linalg.norm(d), 1.0)


def extend_chord(near, far, extra_near, extra_far):
    if near[1] < far[1]:
        near, far = far, near
    u = unit(near, far)
    n = near - u * extra_near
    f = far + u * extra_far
    return [int(round(n[0])), int(round(n[1]))], [int(round(f[0])), int(round(f[1]))]


def ridge(x0, y0, search=30):
    best_x, best = int(x0), -1e9
    for dx in range(-search, search + 1):
        x = int(x0) + dx
        if 0 <= x < w and 0 <= y0 < h:
            sc = float(diff[y0, x]) + 0.04 * float(gray[y0, x])
            if sc > best:
                best, best_x = sc, x
    return best_x


# L1: mostly extend FAR end (user: ends before white ends)
n1, f1 = extend_chord(L1[0], L1[1], extra_near=50, extra_far=120)
# L2: extend both, favour far
n2, f2 = extend_chord(L2[0], L2[1], extra_near=40, extra_far=90)
# L3 unchanged
n3, f3 = [960, 1027], [1043, 989]
u3 = unit(np.array(n3, float), np.array(f3, float))

# L4 = 4th dash: ~22% from L3.far toward old L4, length ~= L3 (~90px)
center = L3[1] + 0.22 * (old_L4[0] - L3[1])
cy = int(center[1])
cx = ridge(center[0], cy, 35)
half = 45.0  # ~90px
n4 = [int(round(cx - u3[0] * half)), int(round(cy - u3[1] * half))]
f4 = [int(round(cx + u3[0] * half)), int(round(cy + u3[1] * half))]
if n4[1] < f4[1]:
    n4, f4 = f4, n4

segs = [(n1, f1), (n2, f2), (n3, f3), (n4, f4)]
for i, (n, f) in enumerate(segs, 1):
    print(f"L{i}: {n} -> {f} ({np.hypot(f[0]-n[0], f[1]-n[1]):.0f}px)  "
          f"y={n[1]}..{f[1]}")

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
olds = [L1, L2, L3, old_L4]
for i, (n, f) in enumerate(segs):
    old = olds[i]
    cv2.line(
        vis,
        (int(old[0, 0]), int(old[0, 1])),
        (int(old[1, 0]), int(old[1, 1])),
        (255, 255, 0),
        2,
    )
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[800:1500, 40:1400])
for i, (n, f) in enumerate(segs, 1):
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 90
    crop = vis[max(0, ys[0] - pad) : ys[1] + pad, max(0, xs[0] - pad) : xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{i}.jpg", crop)

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "L1/L2 far-extended; L3 same; L4 short on 4th dash (22pct toward old L4)",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("updated")
