"""Debug spine tracking and bri profile for dash gaps."""
import cv2
import numpy as np

# reuse logic quickly
img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
h, w = gray.shape
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur

spine = []
x = 180.0
for y in range(1420, 870, -2):
    x0 = int(round(x))
    search = 45 if y > 1100 else 55
    xs = list(range(max(40, x0 - search), min(w - 40, x0 + search)))
    cons = np.array([float(diff[y, xx]) for xx in xs])
    bris = np.array([float(gray[y, xx]) for xx in xs])
    sm = np.convolve(cons, np.ones(5) / 5, mode="same")
    peaks = []
    for i in range(2, len(sm) - 2):
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 20 and bris[i] > 160:
            peaks.append((xs[i], sm[i], bris[i]))
    if not peaks:
        for i in range(2, len(sm) - 2):
            if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 12:
                peaks.append((xs[i], sm[i], bris[i]))
    if peaks:
        strong = [p for p in peaks if p[1] >= 30 and p[2] >= 190] or [
            p for p in peaks if p[1] >= 22 and p[2] >= 170
        ] or peaks
        max_c = max(p[1] for p in strong)
        strong = [p for p in strong if p[1] >= 0.55 * max_c]
        choice = min(strong, key=lambda p: p[0])
        x = float(choice[0])
        spine.append([x, float(y), float(choice[1]), float(choice[2])])
    else:
        spine.append([x, float(y), 0.0, float(gray[y, x0])])

spine = np.array(spine)
# print every ~20px in y
for p in spine[::10]:
    print(f"y={p[1]:.0f} x={p[0]:.0f} con={p[2]:.0f} bri={p[3]:.0f}")

# Find dash-like high bri runs with stricter gap detection
bri = spine[:, 3]
con = spine[:, 2]
on = (bri >= 210) & (con >= 35)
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
    print(f"run idx {i}-{j} y {spine[i,1]:.0f}-{spine[j-1,1]:.0f} L={L:.0f} bri={bri[i:j].mean():.0f}")
    if j - i >= 6 and 40 <= L <= 350:
        segs.append((i, j, L))
    i = j
print("kept", len(segs), segs)
