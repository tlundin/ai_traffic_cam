"""Print brightness/contrast profiles across known dash rows."""
import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur
img2 = cv2.imread("road_now_full.jpg")
g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float32)
b2 = cv2.GaussianBlur(g2, (21, 21), 0)
d2 = g2 - b2

for y, x0, x1 in [
    (1370, 80, 450),
    (1320, 150, 520),
    (1280, 220, 560),
    (1140, 550, 900),
    (1100, 620, 950),
    (1020, 850, 1150),
    (980, 950, 1200),
    (930, 1100, 1350),
    (900, 1150, 1400),
]:
    print(f"\n=== y={y} median ===")
    # find local maxima of contrast
    xs = list(range(x0, x1))
    cons = [float(diff[y, x]) for x in xs]
    bris = [float(gray[y, x]) for x in xs]
    # smooth
    k = 5
    sm = np.convolve(cons, np.ones(k) / k, mode="same")
    peaks = []
    for i in range(2, len(sm) - 2):
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 15:
            peaks.append((sm[i], xs[i], bris[i]))
    peaks.sort(reverse=True)
    print("top contrast peaks:", [(round(c, 1), x, round(b)) for c, x, b in peaks[:8]])
    # also absolute brightness peaks
    smb = np.convolve(bris, np.ones(k) / k, mode="same")
    bpeaks = []
    for i in range(2, len(smb) - 2):
        if smb[i] >= smb[i - 1] and smb[i] >= smb[i + 1] and smb[i] > 160:
            bpeaks.append((smb[i], xs[i]))
    bpeaks.sort(reverse=True)
    print("top bri peaks:", [(round(b), x) for b, x in bpeaks[:8]])

    print(f"--- y={y} single frame ---")
    cons2 = [float(d2[y, x]) for x in xs]
    bris2 = [float(g2[y, x]) for x in xs]
    sm2 = np.convolve(cons2, np.ones(k) / k, mode="same")
    peaks2 = []
    for i in range(2, len(sm2) - 2):
        if sm2[i] >= sm2[i - 1] and sm2[i] >= sm2[i + 1] and sm2[i] > 15:
            peaks2.append((sm2[i], xs[i], bris2[i]))
    peaks2.sort(reverse=True)
    print("top contrast peaks:", [(round(c, 1), x, round(b)) for c, x, b in peaks2[:8]])
