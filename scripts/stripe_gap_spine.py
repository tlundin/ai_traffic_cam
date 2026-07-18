"""Gap-aware spine + 4 dash modules on leftmost white paint."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur


def find_peak(y, x_pred, search, prefer_left=True):
    x0 = int(round(x_pred))
    xs = list(range(max(30, x0 - search), min(w - 30, x0 + search)))
    if len(xs) < 8:
        return None
    cons = np.array([float(diff[y, xx]) for xx in xs])
    bris = np.array([float(gray[y, xx]) for xx in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    peaks = []
    for i in range(2, len(sm) - 2):
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 18:
            peaks.append((xs[i], float(sm[i]), float(bris[i])))
    if not peaks:
        return None
    # Strong white paint candidates
    strong = [p for p in peaks if p[1] >= 28 and p[2] >= 185]
    if not strong:
        strong = [p for p in peaks if p[1] >= 20 and p[2] >= 165]
    if not strong:
        # weak — only accept if close to prediction
        p = max(peaks, key=lambda t: t[1])
        if abs(p[0] - x_pred) < search * 0.35 and p[1] > 15:
            return p
        return None
    max_c = max(p[1] for p in strong)
    strong = [p for p in strong if p[1] >= 0.5 * max_c]
    if prefer_left:
        # among strong, prefer closer to prediction, slight left bias
        return min(strong, key=lambda p: abs(p[0] - x_pred) * 0.5 + 0.15 * max(0, p[0] - x_pred) - 0.02 * p[1])
    return max(strong, key=lambda p: p[1])


# Walk spine with velocity prediction
spine = []
x, y = 175.0, 1410
# initial direction from first dash (up-right)
vx, vy = 2.2, -2.0  # per step of 2px in y → dx ≈ 2.2
step = 2
lost = 0
while y > 875:
    y = int(y)
    search = 35 + min(50, lost * 8)
    peak = find_peak(y, x, search)
    if peak is not None and peak[2] >= 170:
        x = float(peak[0])
        spine.append([x, float(y), peak[1], peak[2], 1.0])
        # update velocity from last few hits
        hits = [p for p in spine[-8:] if p[4] > 0.5]
        if len(hits) >= 2:
            dx = hits[-1][0] - hits[0][0]
            dy = hits[-1][1] - hits[0][1]
            if abs(dy) > 1:
                vx = dx / abs(dy) * step  # dy negative; use magnitude
                # since y decreases, dy negative: dx/dy_step
                vx = (hits[-1][0] - hits[0][0]) / max(1, (hits[0][1] - hits[-1][1])) * step
        lost = 0
    else:
        # coast on prediction
        x = x + vx
        spine.append([x, float(y), 0.0, float(gray[y, int(np.clip(x, 0, w - 1))]), 0.0])
        lost += 1
    y -= step

spine = np.array(spine)
print(f"spine={len(spine)} hits={int(spine[:,4].sum())}")
for p in spine[::15]:
    mark = "*" if p[4] > 0.5 else "."
    print(f"  {mark} y={p[1]:.0f} x={p[0]:.0f} con={p[2]:.0f} bri={p[3]:.0f}")

# Segment dashes: high bri contiguous where hit flag or bri high
bri = spine[:, 3]
con = spine[:, 2]
hit = spine[:, 4] > 0.5
sm_bri = np.convolve(bri, np.ones(5) / 5, mode="same")
base = np.convolve(bri, np.ones(31) / 31, mode="same")
resid = sm_bri - base

# On-paint: hit with strong bri, or strong residual
on = hit & (bri >= 200) & (con >= 25)
# also allow strong residual even if coasting near paint
on = on | ((resid > 25) & (bri >= 200))

segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    L = float(np.linalg.norm(spine[j - 1, :2] - spine[i, :2]))
    mb = float(bri[i:j].mean())
    if j - i >= 10 and L >= 55:
        segs.append((i, j, L, mb))
        print(f"seg y={spine[i,1]:.0f}-{spine[j-1,1]:.0f} L={L:.0f} bri={mb:.0f}")
    i = j

# If first mega-seg, split by expected module ~ paint length in px (near is longer)
def split_long(seg, max_len=280):
    a, b, L, mb = seg
    if L <= max_len:
        return [seg]
    # split into chunks of ~target_px along path
    target = 200
    out = []
    start = a
    acc = 0.0
    for k in range(a + 1, b):
        acc += float(np.linalg.norm(spine[k, :2] - spine[k - 1, :2]))
        if acc >= target:
            LL = float(np.linalg.norm(spine[k - 1, :2] - spine[start, :2]))
            out.append((start, k, LL, float(bri[start:k].mean())))
            start = k
            acc = 0.0
    if b - start >= 10:
        LL = float(np.linalg.norm(spine[b - 1, :2] - spine[start, :2]))
        out.append((start, b, LL, float(bri[start:b].mean())))
    return out


final = []
for s in segs:
    final.extend(split_long(s, max_len=300))

# Merge very short / drop weak; take 4 best spaced near→far
final = [s for s in final if s[2] >= 50]
print("after split", len(final))
for s in final:
    print(f"  y={spine[s[0],1]:.0f}-{spine[s[1]-1,1]:.0f} L={s[2]:.0f}")

# Pick 4: greedy by order, skip if too close to previous
picked = []
for s in final:
    if not picked:
        picked.append(s)
        continue
    prev = picked[-1]
    gap = float(np.linalg.norm(spine[s[0], :2] - spine[prev[1] - 1, :2]))
    # require some gap (2m ≈ half of paint len locally)
    if gap < 25:
        continue
    picked.append(s)
    if len(picked) == 4:
        break

print(f"picked={len(picked)}")
assert len(picked) == 4, picked

vis = img.copy()
for p in spine[::2]:
    col = (0, 255, 255) if p[4] > 0.5 else (180, 180, 80)
    cv2.circle(vis, (int(p[0]), int(p[1])), 1, col, -1)

guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (a, b, L, _) in enumerate(picked):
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
    print(f"L{i+1}: {n} -> {f}")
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
    "note": "Gap-aware leftmost white ridge; 4 dashes (4m paint / 2m gap)",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
