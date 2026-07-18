"""Follow leftmost strong white-paint ridge; extract 4 full dashes."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

# Seed on near dash (from profile: y=1370 peaks at 165/187)
spine = []
x = 180.0
for y in range(1420, 870, -2):
    x0 = int(round(x))
    # search window grows slightly with distance
    search = 45 if y > 1100 else 55
    xs = list(range(max(40, x0 - search), min(w - 40, x0 + search)))
    if len(xs) < 10:
        break
    cons = np.array([float(diff[y, xx]) for xx in xs])
    bris = np.array([float(gray[y, xx]) for xx in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    # peaks
    peaks = []
    for i in range(2, len(sm) - 2):
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 20 and bris[i] > 160:
            peaks.append((xs[i], sm[i], bris[i]))
    if not peaks:
        # relax
        for i in range(2, len(sm) - 2):
            if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 12:
                peaks.append((xs[i], sm[i], bris[i]))
    if not peaks:
        spine.append([x, y, 0.0, float(gray[y, x0])])
        # drift prediction: continue previous dx/dy
        continue
    # Prefer strong white paint; among strong ones pick leftmost
    strong = [p for p in peaks if p[1] >= 30 and p[2] >= 190]
    if not strong:
        strong = [p for p in peaks if p[1] >= 22 and p[2] >= 170]
    if not strong:
        strong = peaks
    # leftmost among those within 70% of max contrast in strong set
    max_c = max(p[1] for p in strong)
    strong = [p for p in strong if p[1] >= 0.55 * max_c]
    choice = min(strong, key=lambda p: p[0])
    x = float(choice[0])
    spine.append([x, float(y), float(choice[1]), float(choice[2])])

spine = np.array(spine)
print(f"spine points={len(spine)} start={spine[0,:2]} end={spine[-1,:2]}")

# Brightness / contrast along spine for dash segmentation
# Use contrast residual vs local baseline
con = spine[:, 2]
bri = spine[:, 3]
sm = np.convolve(bri, np.ones(7) / 7, mode="same")
base = np.convolve(bri, np.ones(41) / 41, mode="same")
resid = sm - base
# Paint: high absolute bri AND decent contrast
on = (bri >= 195) & (con >= 25)
# fill small holes
on2 = on.copy()
for i in range(2, len(on) - 2):
    if on[i - 2] and on[i + 2]:
        on2[i] = True
on = on2

segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    length = float(np.linalg.norm(spine[j - 1, :2] - spine[i, :2]))
    if j - i >= 8 and length >= 45:
        segs.append((i, j, length, float(bri[i:j].mean()), float(con[i:j].mean())))
    i = j

print(f"segments={len(segs)}")
for a, b, L, mb, mc in segs:
    print(
        f"  ({spine[a,0]:.0f},{spine[a,1]:.0f})->({spine[b-1,0]:.0f},{spine[b-1,1]:.0f}) "
        f"len={L:.0f} bri={mb:.0f} con={mc:.0f}"
    )

# Take first 4 near→far (spine is near→far because y decreases)
# spine is ordered high-y to low-y already
assert len(segs) >= 4, segs
chosen = segs[:4]

vis = img.copy()
for p in spine[::3]:
    cv2.circle(vis, (int(p[0]), int(p[1])), 2, (255, 200, 0), -1)

guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (a, b, L, _, _) in enumerate(chosen):
    # near = first in spine order (higher y), far = last
    near = spine[a, :2]
    far = spine[b - 1, :2]
    if near[1] < far[1]:
        near, far = far, near
    n = [int(round(near[0])), int(round(near[1]))]
    f = [int(round(far[0])), int(round(far[1]))]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f} ({L:.0f}px)")
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 70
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
    "note": "Leftmost strong white-paint ridge; 4 full dashes (4m paint / 2m gap)",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
