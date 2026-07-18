"""Fit the pixel->road-plane homography from centre-line stripes + kerb line.

World frame: origin at the near end of the nearest stripe, Y in metres along
the road (away from camera), X across the road (positive toward the kerb /
camera side). Centre-line stripes: 4 m mark, 2 m gap (measured, UK warning
line) -> module 6 m. Kerb (road edge) at X = +2.6 m (measured half-width).

Outputs calibration.json with H mapping FULL-RES (2560x1920) pixels to world
metres, plus H_sub for 640x480 sub-stream frames. Also writes a verification
image with a reprojected world grid.
"""

import json

import cv2
import numpy as np
from scipy.optimize import least_squares

# --- measurements (camera nudged 2026-07-15; mirror out of frame) -----------
# (u, v) full-res pixel, Y metres along centre line (X = 0).
# 4 m marks / 2 m gaps -> 6 m module. Endpoints from road.jpg grid crops.
CENTRE_PTS = [
    (812, 1152, 10.0),   # stripe 2 near end
    (788, 1145, 6.0),    # stripe 2 far end
    (912, 1210, 16.0),   # stripe 3 near end
    (888, 1202, 12.0),   # stripe 3 far end
    (1022, 1276, 22.0),  # stripe 4 near end (now visible - no mirror)
    (1055, 1262, 18.0),  # stripe 4 far end
]
DIAG_PTS = [
    ("stripe1 near end", 728, 1112),
    ("stripe1 far end", 705, 1105),
]
KERB_Y_PIN = (1285, 1500, 1.0)
KERB_PTS = [
    (1310, 1450),
    (1338, 1400),
    (1362, 1350),
]
LEFT_PTS = [
    (320, 1240),
    (450, 1205),
    (600, 1170),
]
HALF_WIDTH = 2.6
ZONE_Y = [0.0, 22.0]

# --- fit ---------------------------------------------------------------------


def project(h, uv):
    H = np.append(h, 1.0).reshape(3, 3)
    p = H @ np.array([uv[0], uv[1], 1.0])
    return p[0] / p[2], p[1] / p[2]


def residuals(h):
    r = []
    for u, v, y in CENTRE_PTS:
        X, Y = project(h, (u, v))
        r.append(X - 0.0)
        r.append(Y - y)
    for _, u, v in DIAG_PTS:
        X, Y = project(h, (u, v))
        r.append(X - 0.0)
    u, v, ypin = KERB_Y_PIN
    X, Y = project(h, (u, v))
    r.append(0.3 * (X - HALF_WIDTH))
    r.append(0.15 * (Y - ypin))
    return np.array(r)


# Init: rough manual guess via 4-point DLT using assumed kerb Y values
src = np.float32([[1022, 1276], [788, 1145], [1285, 1500], [1362, 1350]])
dst = np.float32([[0, 22], [0, 6], [2.6, 1.0], [2.6, 12]])
H0 = cv2.getPerspectiveTransform(src, dst)
h0 = (H0 / H0[2, 2]).flatten()[:8]

sol = least_squares(residuals, h0, method="lm", max_nfev=20000)
H = np.append(sol.x, 1.0).reshape(3, 3)

print("centre-line points:")
for u, v, y in CENTRE_PTS:
    X, Y = project(sol.x, (u, v))
    print(f"  ({u},{v}) -> X={X:+.3f} Y={Y:.3f}  (expect 0,{y})")
print("kerb points (expect X=+2.6):")
for u, v in [KERB_Y_PIN[:2]] + KERB_PTS:
    X, Y = project(sol.x, (u, v))
    print(f"  ({u},{v}) -> X={X:+.3f} Y={Y:.3f}")
print("left-edge points (expect X=-2.6):")
for u, v in LEFT_PTS:
    X, Y = project(sol.x, (u, v))
    print(f"  ({u},{v}) -> X={X:+.3f} Y={Y:.3f}")
print("diagnostic points:")
for name, u, v in DIAG_PTS:
    X, Y = project(sol.x, (u, v))
    print(f"  {name}: ({u},{v}) -> X={X:+.3f} Y={Y:.3f}")

# Sanity: metres-per-pixel along road at each stripe point
for u, v, y in CENTRE_PTS:
    _, y1 = project(sol.x, (u, v - 2))
    _, y2 = project(sol.x, (u, v + 2))
    print(f"  at Y={y:>4}: {abs(y1 - y2) / 4:.3f} m/px vertical")

# --- save --------------------------------------------------------------------
SUB_SCALE = 2560 / 640  # sub-stream pixels -> full-res pixels
S = np.diag([SUB_SCALE, SUB_SCALE, 1.0])
H_sub = H @ S

out = {
    "H_full": H.tolist(),
    "H_sub": H_sub.tolist(),
    "sub_size": [640, 480],
    "zone_y": ZONE_Y,
    "note": "world: X across road (kerb=+2.6m), Y along road in metres",
}
with open("/tmp/calibration.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nsaved /tmp/calibration.json")

# --- verification image ------------------------------------------------------
img = cv2.imread("/tmp/snap.jpg")
Hinv = np.linalg.inv(H)


def world_to_px(X, Y):
    p = Hinv @ np.array([X, Y, 1.0])
    return int(p[0] / p[2]), int(p[1] / p[2])


for Y in np.arange(0, ZONE_Y[1] + 0.1, 2.0):
    a = world_to_px(-2.6, Y)
    b = world_to_px(2.6, Y)
    cv2.line(img, a, b, (0, 220, 255), 2)
    cv2.putText(img, f"{Y:.0f}m", (b[0] + 8, b[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
for X in (-2.6, 0.0, 2.6):
    a = world_to_px(X, 0)
    b = world_to_px(X, ZONE_Y[1])
    cv2.line(img, a, b, (255, 120, 0), 2)
cv2.imwrite("/tmp/calib_verify.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved /tmp/calib_verify.jpg")
