import json
import shutil

import cv2

img = cv2.imread("road_median_now.jpg")
c = json.load(open("calibration.json"))
SHIFT = -6
vis = img.copy()
guides, stripes = [], []
for s in c["stripes"]:
    n = [s["near"][0] + SHIFT, s["near"][1]]
    f = [s["far"][0] + SHIFT, s["far"][1]]
    print(f"L{s['line']}: {n}->{f}")
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{s['line']}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{s['line']}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    stripes.append({"line": s["line"], "y_m": s["y_m"], "near": n, "far": f})
    xs, ys = sorted([n[0], f[0]]), sorted([n[1], f[1]])
    pad = 70
    crop = vis[max(0, ys[0] - pad) : ys[1] + pad, max(0, xs[0] - pad) : xs[1] + pad]
    cv2.imwrite(f"stripe_close_L{s['line']}.jpg", crop)
cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[820:1500, 40:1400])
c["stripes"] = stripes
c["guide_lines"] = guides
c["note"] = "Paint-centered guides (iterative left correction); 4m paint / 2m gap"
open("stripe_proposed.json", "w").write(json.dumps(c, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("done")
