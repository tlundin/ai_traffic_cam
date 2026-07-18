"""Fit the known centre-line module (4 m paint / 2 m gap x4) to the
lateral-contrast signal along the fitted centre-line curve.

Arc length s (image px along curve) maps to road metres y via a 1-D
projective map:  y(s) = (a*s + b) / (c*s + 1)
(exact for a straight road under perspective; near-exact here).

We search (a, b, c) to maximise correlation between:
  - measured paint signal sig(s)
  - template paint(y): 1 on [0,4],[6,10],[12,16],[18,22], else 0

Then any point on the curve gets a metric distance, and any car bbox
bottom-centre can be expressed as 'line k, f% in' exactly as requested.
"""

import numpy as np

sig = np.load("sig_lat.npy")
d = np.load("d.npy")
us = np.load("us.npy")
vs = np.load("vs.npy")

# normalise signal: clip negatives, soft-normalise
s_sig = np.clip(sig, 0, None)
if s_sig.max() > 0:
    s_sig = s_sig / np.percentile(s_sig[s_sig > 0], 90)
s_sig = np.clip(s_sig, 0, 1.5)

PAINT = [(0.0, 4.0), (6.0, 10.0), (12.0, 16.0), (18.0, 22.0)]


def paint_at(y):
    for a, b in PAINT:
        if a <= y <= b:
            return 1.0
    return 0.0


def score(a, b, c):
    y = (a * d + b) / (c * d + 1.0)
    ok = (y >= -2.5) & (y <= 25)
    if ok.sum() < 200:
        return -1e9
    t = np.array([paint_at(v) for v in y[ok]])
    x = s_sig[ok]
    if t.std() < 1e-6 or x.std() < 1e-6:
        return -1e9
    return float(np.corrcoef(t, x)[0, 1])


# ---- grid search ------------------------------------------------------------
# s ranges 0..~1450 px covering roughly -1..24 m.
# near scale dy/ds|0 = a - b*c ~ 4m/300px ~ 0.013; far scale larger.
best = None
for c in np.linspace(0.0000, 0.0035, 36):
    for a in np.linspace(0.008, 0.05, 43):
        for b in np.linspace(-4.0, 3.0, 29):
            sc = score(a, b, c)
            if best is None or sc > best[0]:
                best = (sc, a, b, c)
print("grid best:", best)

sc0, a0, b0, c0 = best
# refine
for it in range(3):
    ra = np.linspace(a0 * 0.85, a0 * 1.15, 21)
    rb = np.linspace(b0 - 0.8, b0 + 0.8, 21)
    rc = np.linspace(max(0, c0 - 0.0004), c0 + 0.0004, 21)
    for c in rc:
        for a in ra:
            for b in rb:
                sc = score(a, b, c)
                if sc > sc0:
                    sc0, a0, b0, c0 = sc, a, b, c
print(f"refined: corr={sc0:.3f} a={a0:.5f} b={b0:.3f} c={c0:.6f}")

y = (a0 * d + b0) / (c0 * d + 1.0)
for m in [0, 4, 6, 10, 12, 16, 18, 22]:
    i = int(np.argmin(np.abs(y - m)))
    print(f"  y={m:>4} m -> arc {d[i]:6.0f}px  px ({us[i]:.0f},{vs[i]:.0f})")

np.save("module_map.npy", np.array([a0, b0, c0]))

# annotate
import cv2

img = cv2.imread("road_now.jpg")
for m in np.arange(0, 23, 1.0):
    i = int(np.argmin(np.abs(y - m)))
    if abs(y[i] - m) > 0.2:
        continue
    col = (0, 0, 255) if m % 2 == 0 else (0, 200, 255)
    big = m in (0, 4, 6, 10, 12, 16, 18, 22)
    cv2.drawMarker(img, (int(us[i]), int(vs[i])), col,
                   cv2.MARKER_TILTED_CROSS, 30 if big else 14, 4 if big else 2)
    if big:
        cv2.putText(img, f"{m:.0f}", (int(us[i]) - 14, int(vs[i]) - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
paint_mask = np.array([paint_at(v) for v in y])
for i in range(1, len(us)):
    col = (0, 0, 255) if paint_mask[i] else (255, 160, 0)
    cv2.line(img, (int(us[i - 1]), int(vs[i - 1])), (int(us[i]), int(vs[i])), col, 3)
cv2.imwrite("module_fit.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
