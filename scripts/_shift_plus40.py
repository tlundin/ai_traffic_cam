"""Shift guides right onto measured paint peaks from stream comparison."""
import json
import shutil

import cv2
import numpy as np

# Stream showed paint ~+20px from red at 1280 → +40 at full res
SHIFT = 40

c = json.load(open("calibration.json"))
img = cv2.imread("road_live_now.jpg")
vis = img.copy()
guides, stripes = [], []
for s in c["stripes"]:
    n = [s["near"][0] + SHIFT, s["near"][1]]
    f = [s["far"][0] + SHIFT, s["far"][1]]
    print(f"L{s['line']}: {n} -> {f}")
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{s['line']}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{s['line']}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    stripes.append({"line": s["line"], "y_m": s["y_m"], "near": n, "far": f})

c["stripes"] = stripes
c["guide_lines"] = guides
c["note"] = "Shifted +40px full-res to match live stream paint peaks; 4m/2m"
open("calibration.json", "w").write(json.dumps(c, indent=2))
shutil.copy("calibration.json", "stripe_proposed.json")
cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[820:1500, 40:1400])
print("updated")
