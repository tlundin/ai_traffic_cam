"""Extend L1/L2 toward camera (near); keep L3/L4 from consecutive-dash fit."""
import json
import shutil

import cv2
import numpy as np

img = cv2.imread("road_live_now.jpg")
c = json.load(open("calibration.json"))


def unit(a, b):
    d = np.array(b, float) - np.array(a, float)
    return d / max(np.linalg.norm(d), 1.0)


# Current consecutive-dash fit
n1, f1 = c["stripes"][0]["near"], c["stripes"][0]["far"]
n2, f2 = c["stripes"][1]["near"], c["stripes"][1]["far"]
n3, f3 = c["stripes"][2]["near"], c["stripes"][2]["far"]
n4, f4 = c["stripes"][3]["near"], c["stripes"][3]["far"]

# L1: extend NEAR toward camera (~paint continues to y~1450)
u1 = unit(n1, f1)
n1 = [int(round(n1[0] - u1[0] * 95)), int(round(n1[1] - u1[1] * 95))]
# also a bit of far if still short
f1 = [int(round(f1[0] + u1[0] * 25)), int(round(f1[1] + u1[1] * 25))]

# L2: modest near extension
u2 = unit(n2, f2)
n2 = [int(round(n2[0] - u2[0] * 35)), int(round(n2[1] - u2[1] * 35))]

# L4: modest grow both ways along its short dash
u4 = unit(n4, f4)
n4 = [int(round(n4[0] - u4[0] * 20)), int(round(n4[1] - u4[1] * 20))]
f4 = [int(round(f4[0] + u4[0] * 25)), int(round(f4[1] + u4[1] * 25))]

segs = [(n1, f1), (n2, f2), (n3, f3), (n4, f4)]
for i, (n, f) in enumerate(segs, 1):
    print(f"L{i}: {n} -> {f} ({np.hypot(f[0]-n[0], f[1]-n[1]):.0f}px)")

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (n, f) in enumerate(segs):
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[800:1500, 40:1400])
for i, (n, f) in enumerate(segs, 1):
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 80
    crop = vis[max(0, ys[0] - pad) : ys[1] + pad, max(0, xs[0] - pad) : xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{i}.jpg", crop)

c["stripes"] = calib
c["guide_lines"] = guides
c["note"] = "L1/L2 extended toward camera; L3 kept; L4 on 4th consecutive dash"
open("calibration.json", "w").write(json.dumps(c, indent=2))
shutil.copy("calibration.json", "stripe_proposed.json")
print("updated")
