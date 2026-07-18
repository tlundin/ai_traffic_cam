"""Diagnose lateral brightness/contrast around previous (right-biased) lines."""
import json

import cv2
import numpy as np

img = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
blur = cv2.GaussianBlur(gray, (31, 31), 0)
diff = gray - blur

old = [
    ([171, 1379], [483, 1233]),
    ([681, 1149], [856, 1079]),
    ([909, 1064], [1149, 965]),
    ([1193, 947], [1357, 898]),
]

for i, (n, f) in enumerate(old):
    n, f = np.array(n, float), np.array(f, float)
    print(f"=== L{i+1} ===")
    for t in (0.2, 0.5, 0.8):
        p = n + (f - n) * t
        x0, y0 = int(p[0]), int(p[1])
        xs = list(range(x0 - 60, x0 + 61))
        bri = [float(gray[y0, x]) if 0 <= x < 2560 else 0 for x in xs]
        con = [float(diff[y0, x]) if 0 <= x < 2560 else -999 for x in xs]
        peak_b = xs[int(np.argmax(bri))]
        peak_c = xs[int(np.argmax(con))]
        print(
            f"  t={t:.1f} y={y0} x0={x0} "
            f"bri_peak={peak_b}(dx={peak_b-x0}) "
            f"con_peak={peak_c}(dx={peak_c-x0}) "
            f"con={con[peak_c-x0+60]:.1f}"
        )
