"""Write conservative centre-dash calibration (no over-extension)."""
import json
import shutil

import cv2

img = cv2.imread("road_median_now.jpg")

# Verified on-centre dashes from band-follow (before aggressive extend)
stripes = [
    ([157, 1379], [341, 1300]),  # L1
    ([418, 1265], [493, 1236]),  # L2
    ([688, 1147], [760, 1118]),  # L3
    ([973, 1025], [1037, 995]),  # L4
]

vis = img.copy()
guides, calib = [], []
ym = [[0.0, 4.0], [6.0, 10.0], [12.0, 16.0], [18.0, 22.0]]
for i, (n, f) in enumerate(stripes):
    cv2.line(vis, tuple(n), tuple(f), (0, 0, 255), 5)
    cv2.putText(
        vis, f"L{i+1}", (n[0] - 10, n[1] + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )
    guides.append(
        {"label": f"L{i+1}", "p1": n, "p2": f, "color": [0, 0, 255], "thickness": 4}
    )
    calib.append({"line": i + 1, "y_m": ym[i], "near": n, "far": f})
    print(f"L{i+1}: {n} -> {f}")

cv2.imwrite("stripe_proposed.jpg", vis)
cv2.imwrite("stripe_proposed_zoom.jpg", vis[880:1480, 100:1200])

payload = {
    "frame_size": [2560, 1920],
    "module_m": {"paint_m": 4.0, "gap_m": 2.0},
    "stripes": calib,
    "zone_y_m": [0.0, 24.0],
    "max_lateral_px": 140,
    "approaching_scale": 0.82,
    "speed_y_band": [8.0, 20.0],
    "guide_lines": guides,
    "note": "Centre-line L1-L4 evening refit 2026-07-17 — awaiting accept",
}
open("stripe_proposed.json", "w").write(json.dumps(payload, indent=2))
shutil.copy("stripe_proposed.json", "calibration.json")
print("calibration.json updated")
