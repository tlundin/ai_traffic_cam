"""Find white paint x-ranges at key y rows; print and overlay."""
import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
blur = cv2.GaussianBlur(gray, (31, 31), 0)
diff = gray - blur
h, w = gray.shape

# Paint mask in corridor
mask = ((diff > 28) & (gray > 150)).astype(np.uint8) * 255
# restrict x roughly to road centre
band = np.zeros_like(mask)
cv2.fillPoly(
    band,
    [np.array([[50, 1500], [300, 1500], [1450, 880], [1250, 880]], np.int32)],
    255,
)
mask = cv2.bitwise_and(mask, band)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
mask = cv2.morphologyEx(
    mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 3))
)

vis = img.copy()
vis[mask > 0] = (0, 255, 0)  # green = detected paint

# For selected y, find paint runs
for y in [1400, 1350, 1300, 1250, 1200, 1150, 1100, 1050, 1000, 960, 920, 900]:
    row = mask[y]
    runs = []
    i = 0
    while i < w:
        if row[i] == 0:
            i += 1
            continue
        j = i
        while j < w and row[j]:
            j += 1
        if j - i >= 4:
            runs.append((i, j - 1, (i + j - 1) // 2))
        i = j
    # keep runs in centre-ish x
    runs = [r for r in runs if 50 < r[2] < 1450]
    print(f"y={y}: " + ", ".join(f"[{a}-{b}] mid={m}" for a, b, m in runs[:6]))
    for a, b, m in runs[:4]:
        cv2.circle(vis, (m, y), 4, (0, 0, 255), -1)

cv2.imwrite("stripe_paint_mask.jpg", vis)
cv2.imwrite("stripe_paint_mask_zoom.jpg", vis[820:1500, 40:1400])
print("wrote stripe_paint_mask_zoom.jpg")
