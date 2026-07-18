"""Median-stack captured frames to get a car-free background road image."""

import glob
import sys

import cv2
import numpy as np

pattern = sys.argv[1] if len(sys.argv) > 1 else "/tmp/med/f_*.jpg"
out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/road_median.jpg"

files = sorted(glob.glob(pattern))
assert files, pattern
imgs = [cv2.imread(f) for f in files]
stack = np.stack(imgs)
med = np.median(stack, axis=0).astype(np.uint8)
cv2.imwrite(out, med, [cv2.IMWRITE_JPEG_QUALITY, 95])
print("median of", len(files), "frames ->", out)
