import json
import shutil

import cv2

img = cv2.imread("road_live_now.jpg")
c = json.load(open("calibration.json"))

# L1-L3: 5 stream-px left ≈ 10 full-res
fixes = {
    1: 10,
    2: 10,
    3: 8,
    4: 0,
}
# L4 from live-frame paint ridge (y≈930 x≈1183, y≈905 x≈1260)
l4 = ([1175, 935], [1255, 905])

vis = img.copy()
guides, stripes = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for s in c["stripes"]:
    li = s["line"]
    if li == 4:
        n, f = list(l4[0]), list(l4[1])
    else:
        d = fixes[li]
        n = [s["near"][0] - d, s["near"][1]]
        f = [s["far"][0] - d, s["far"][1]]
    print(f"L{li}: {n} -> {f}")
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 4)
    cv2.putText(
        vis, f"L{li}", (n[0] - 10, n[1] + 50),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
    )
    guides.append(
        {"label": f"L{li}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    stripes.append({"line": li, "y_m": ym[li - 1], "near": n, "far": f})

c["stripes"] = stripes
c["guide_lines"] = guides
c["note"] = "Stream-verified paint centering; L4 refit; 4m paint / 2m gap"
open("calibration.json", "w").write(json.dumps(c, indent=2))
shutil.copy("calibration.json", "stripe_proposed.json")
cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[820:1500, 40:1400])
print("done")
