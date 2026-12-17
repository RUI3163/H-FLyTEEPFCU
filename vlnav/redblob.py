"""Red-blob finder (HSV threshold + connected components). Normalised centre cx, cy in [0,1]."""
from __future__ import annotations

import cv2
import numpy as np


def red_blobs(bgr, min_area=12):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h <= 8) | (h >= 172)) & (s >= 120) & (v >= 70)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    H, W = m.shape
    out = [dict(area=int(st[i, 4]), cx=float(cen[i, 0] / W), cy=float(cen[i, 1] / H), x=int(st[i, 0]), y=int(st[i, 1]),
                w=int(st[i, 2]), h=int(st[i, 3])) for i in range(1, n) if st[i, 4] >= min_area]
    return sorted(out, key=lambda b: -b["area"])
