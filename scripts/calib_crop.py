"""Crop a region of the calibration still and overlay a labeled pixel grid.

Usage: calib_crop.py <image> <x0> <y0> <x1> <y1> <scale> <out.jpg>
Grid lines every 50 px (in original image coordinates), labeled.
"""

import sys

import cv2

img_path, x0, y0, x1, y1, scale, out = sys.argv[1:8]
x0, y0, x1, y1, scale = int(x0), int(y0), int(x1), int(y1), float(scale)

img = cv2.imread(img_path)
crop = img[y0:y1, x0:x1]
crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

step = 50
for gx in range(x0 - x0 % step + step, x1, step):
    px = int((gx - x0) * scale)
    cv2.line(crop, (px, 0), (px, crop.shape[0]), (0, 200, 255), 1)
    cv2.putText(crop, str(gx), (px + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
for gy in range(y0 - y0 % step + step, y1, step):
    py = int((gy - y0) * scale)
    cv2.line(crop, (0, py), (crop.shape[1], py), (0, 200, 255), 1)
    cv2.putText(crop, str(gy), (2, py + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)

cv2.imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("wrote", out, "crop size", crop.shape[1], "x", crop.shape[0])
