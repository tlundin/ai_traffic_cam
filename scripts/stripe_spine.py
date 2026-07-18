"""Save close-up crops of likely stripe regions for manual endpoint picking."""
import cv2
import numpy as np

img = cv2.imread("/tmp/road_median_now.jpg")
h, w = img.shape[:2]

# Approximate centre-line polyline through the dashed paint (full-res guess)
# based on visual inspection of the median frame.
spine = np.array(
    [
        [450, 1550],
        [620, 1400],
        [780, 1280],
        [900, 1200],
        [1000, 1140],
        [1080, 1100],
        [1150, 1065],
        [1220, 1035],
        [1280, 1010],
    ],
    dtype=np.float32,
)

# Sample perpendicular brightness to find bright paint blobs along spine
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Parameterize densely along spine
pts = []
for i in range(len(spine) - 1):
    a, b = spine[i], spine[i + 1]
    n = int(np.linalg.norm(b - a))
    for t in range(n):
        pts.append(a + (b - a) * (t / max(n, 1)))
pts = np.array(pts)

signal = []
for p in pts:
    # average a small window
    x, y = int(p[0]), int(p[1])
    patch = gray[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
    signal.append(float(patch.mean()) if patch.size else 0)
signal = np.array(signal)

# Smooth
k = 21
sm = np.convolve(signal, np.ones(k) / k, mode="same")
# Local peaks relative to neighbourhood
base = np.convolve(signal, np.ones(81) / 81, mode="same")
resid = sm - base

# Find stretches where resid is high = paint
on = resid > max(8.0, np.percentile(resid, 75))
# Group into segments
segs = []
i = 0
while i < len(on):
    if not on[i]:
        i += 1
        continue
    j = i
    while j < len(on) and on[j]:
        j += 1
    if j - i >= 25:  # long enough to be a 4m dash under perspective
        segs.append((i, j))
    i = j

print(f"spine samples={len(pts)} paint segments={len(segs)}")
vis = img.copy()
for k, (a, b) in enumerate(segs[:8]):
    p0 = tuple(map(int, pts[a]))
    p1 = tuple(map(int, pts[b - 1]))
    # near = higher y
    if p0[1] < p1[1]:
        p0, p1 = p1, p0
    cv2.line(vis, p0, p1, (0, 0, 255), 4)
    cv2.putText(
        vis, f"S{k+1}", (p0[0] - 20, p0[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2
    )
    print(f"S{k+1}: near={p0} far={p1} len_px={np.hypot(p1[0]-p0[0], p1[1]-p0[1]):.0f}")

cv2.imwrite("/tmp/stripe_spine.jpg", vis)

# Also dump zoom crops around each of first 4
for k, (a, b) in enumerate(segs[:4]):
    mid = pts[(a + b) // 2]
    x, y = int(mid[0]), int(mid[1])
    x0, x1 = max(0, x - 180), min(w, x + 180)
    y0, y1 = max(0, y - 120), min(h, y + 120)
    crop = img[y0:y1, x0:x1].copy()
    # mark mid
    cv2.drawMarker(crop, (x - x0, y - y0), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.imwrite(f"/tmp/stripe_close_{k+1}.jpg", crop)
    print(f"crop S{k+1} origin=({x0},{y0})")

cv2.imwrite("/tmp/stripe_spine_full.jpg", vis)
print("done")
