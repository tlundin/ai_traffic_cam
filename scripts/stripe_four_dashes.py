"""Take 4 spine dashes; soft-grow endpoints so full white paint is covered."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_live_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

anchors = np.array(
    [
        [40, 1480],   # extend spine closer to camera for full L1
        [160, 1373],
        [432, 1255],
        [727, 1128],
        [882, 1060],
        [960, 1027],
        [1043, 989],
        [1091, 970],
        [1140, 948],
        [1171, 935],
        [1251, 905],
        [1320, 880],
    ],
    float,
)


def ridge(x0, y0, search=22):
    best_x, best = int(x0), -1e9
    for dx in range(-search, search + 1):
        x = int(x0) + dx
        if 0 <= x < w and 0 <= y0 < h:
            sc = float(diff[y0, x]) + 0.05 * float(gray[y0, x])
            if sc > best:
                best, best_x = sc, x
    return best_x


spine = []
for i in range(len(anchors) - 1):
    a, b = anchors[i], anchors[i + 1]
    n = max(int(np.linalg.norm(b - a)), 1)
    for t in range(n):
        p = a + (b - a) * (t / n)
        y = int(round(p[1]))
        x = ridge(p[0], y, 18)
        spine.append([x, y, float(gray[y, x]), float(diff[y, x])])
spine = np.array(spine)

on = (spine[:, 2] >= 160) & (spine[:, 3] >= 8)
for i in range(1, len(on) - 1):
    if on[i - 1] and on[i + 1] and spine[i, 2] >= 150:
        on[i] = True

raw = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    L = float(np.linalg.norm(spine[j - 1, :2] - spine[i, :2]))
    if j - i >= 6 and L >= 40:
        raw.append((i, j))
    i = j

raw = raw[:4]
assert len(raw) == 4


def soft_grow(idx_a, idx_b, max_extra=80):
    """Expand indices along spine while weakly on paint."""
    a, b = idx_a, idx_b
    # grow toward near (lower index if spine is near->far)
    extra = 0
    while a > 0 and extra < max_extra:
        x, y, bri, con = spine[a - 1]
        if bri >= 135 and con >= 3:
            a -= 1
            extra += 1
        else:
            break
    extra = 0
    while b < len(spine) and extra < max_extra:
        x, y, bri, con = spine[b]
        if b >= len(spine):
            break
        if bri >= 135 and con >= 3:
            b += 1
            extra += 1
        else:
            break
    return a, b


# Soft-grow L1/L2 more; L3 little; L4 moderate
grow_budgets = [120, 90, 20, 55]
grown = []
for (a, b), budget in zip(raw, grow_budgets):
    grown.append(soft_grow(a, b, budget))

# Prevent overlap: trim so each ends before next starts
for i in range(3):
    a0, b0 = grown[i]
    a1, b1 = grown[i + 1]
    if b0 > a1 - 3:
        grown[i] = (a0, max(a0 + 5, a1 - 5))

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for li, (a, b) in enumerate(grown):
    run = spine[a:b]
    p1, p0 = np.polyfit(run[:, 1], run[:, 0], 1)
    n = [int(round(p1 * run[0, 1] + p0)), int(round(run[0, 1]))]
    f = [int(round(p1 * run[-1, 1] + p0)), int(round(run[-1, 1]))]
    if n[1] < f[1]:
        n, f = f, n
    print(
        f"L{li+1}: {n} -> {f} ({np.hypot(f[0]-n[0], f[1]-n[1]):.0f}px) "
        f"y={n[1]}..{f[1]}"
    )
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{li+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{li+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": li + 1, "y_m": ym[li], "near": n, "far": f})
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 80
    crop = vis[max(0, ys[0] - pad) : ys[1] + pad, max(0, xs[0] - pad) : xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{li+1}.jpg", crop)

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[800:1500, 40:1400])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "4 consecutive spine dashes with soft endpoint grow for full paint",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
