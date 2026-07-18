"""Overlay current calib on live frame; measure paint offset."""
import json

import cv2
import numpy as np

live = cv2.imread("road_live_now.jpg")
med = cv2.imread("road_median_now.jpg")
gray = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY).astype(np.float32)
blur = cv2.GaussianBlur(gray, (21, 21), 0)
diff = gray - blur
c = json.load(open("calibration.json"))

vis = live.copy()
print("live vs median mean abs diff", np.mean(np.abs(live.astype(float) - med.astype(float))))

for s in c["stripes"]:
    n, f = s["near"], s["far"]
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{s['line']}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    na, fa = np.array(n, float), np.array(f, float)
    print(f"=== L{s['line']} on LIVE ===")
    for t in (0.25, 0.5, 0.75):
        p = na + (fa - na) * t
        x0, y0 = int(p[0]), int(p[1])
        xs = list(range(x0 - 50, x0 + 51))
        cons = [float(diff[y0, x]) if 0 <= x < 2560 else -999 for x in xs]
        bris = [float(gray[y0, x]) if 0 <= x < 2560 else 0 for x in xs]
        # best paint: high bri and con
        best = max(
            range(len(xs)),
            key=lambda i: (cons[i] if bris[i] > 170 else -999) + 0.02 * bris[i],
        )
        # also leftmost strong peak
        peaks = []
        sm = np.convolve(cons, np.ones(5) / 5, mode="same")
        for i in range(2, len(sm) - 2):
            if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 25 and bris[i] > 180:
                peaks.append((xs[i], sm[i]))
        left_peak = min(peaks, key=lambda p: p[0])[0] if peaks else xs[best]
        print(
            f"  t={t:.2f} line_x={x0} bri_peak={xs[best]}(dx={xs[best]-x0}) "
            f"left_peak={left_peak}(dx={left_peak-x0}) line_bri={gray[y0,x0]:.0f}"
        )

cv2.imwrite("stripe_live_overlay.jpg", vis)
cv2.imwrite("stripe_live_zoom.jpg", vis[820:1500, 40:1400])
print("wrote stripe_live_zoom.jpg")
