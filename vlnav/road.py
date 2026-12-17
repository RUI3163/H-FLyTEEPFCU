"""Road-centre cue from one forward camera frame (colour + geometry, no model): where is the road ahead, left or right of centre?

Asphalt is grey (low saturation, mid brightness). Mask the lower part of the image, keep the grey region connected to the point
straight below the UAV, and read its horizontal centre at a near and a far image row. offset = road centre minus image centre as a
fraction of the image width (+ = the road lies to the right). Returns None when no road region is found below the UAV, so the
caller keeps its heading instead of steering on nothing."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

SEED = (0.40, 0.60, 0.88, 0.98)          # x0, x1, y0, y1 of the seed box, as fractions of the image
BANDS = (0.62, 0.78, 0.92)               # far, mid, near rows (fraction of image height)


def road_mask(bgr: np.ndarray, top: float = 0.45, s_max: int = 70, v_lo: int = 60, v_hi: int = 215) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_lo) & (hsv[..., 2] <= v_hi)).astype(np.uint8) * 255
    m[: int(top * m.shape[0])] = 0                                  # sky, trees, rooftops are never road
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def patch_road_mask(grid: np.ndarray, size: Tuple[int, int] = (640, 480), seed=(0.375, 0.625, 0.72, 1.0),
                    k_std: float = 2.0, floor: float = 0.30) -> np.ndarray:
    """DINOv2 route to the same mask: the road is whatever looks like the patches right below the UAV.
    grid (gh, gw, d) L2-normalised patch tokens. The prototype is the mean token of the seed patches (bottom centre); a patch
    is road when its cosine to it is above (seed mean - k_std * seed std), but never below `floor`. Adapts to sunlit or
    shadowed asphalt, which a fixed grey threshold cannot."""
    gh, gw, _ = grid.shape
    r0, r1, c0, c1 = int(seed[2] * gh), gh, int(seed[0] * gw), max(int(seed[1] * gw), int(seed[0] * gw) + 1)
    S = grid[r0:r1, c0:c1].reshape(-1, grid.shape[-1])
    proto = S.mean(0); proto /= max(float(np.linalg.norm(proto)), 1e-12)
    sim = grid @ proto
    ss = S @ proto
    thr = max(floor, float(ss.mean() - k_std * ss.std()))
    m = (sim >= thr).astype(np.uint8) * 255
    m[: int(0.30 * gh)] = 0                                                       # the top third is never road
    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def region_from_mask(m: np.ndarray) -> Optional[np.ndarray]:
    h, w = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    x0, x1, y0, y1 = SEED
    box = lab[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    ids, cnt = np.unique(box[box > 0], return_counts=True)
    if len(ids) == 0 or cnt.max() < 0.25 * box.size:
        return None
    return lab == ids[cnt.argmax()]


def road_region(bgr: np.ndarray) -> Optional[np.ndarray]:
    return region_from_mask(road_mask(bgr))


def road_center(bgr: np.ndarray, min_width_frac: float = 0.06, mask: Optional[np.ndarray] = None) -> Optional[Dict]:
    """Road centre from the colour mask, or from any mask you pass (for example patch_road_mask)."""
    reg = region_from_mask(mask) if mask is not None else road_region(bgr)
    if reg is None:
        return None
    h, w = reg.shape
    centers: Dict[str, Tuple[float, float]] = {}
    for name, fy in zip(("far", "mid", "near"), BANDS):
        rows = reg[int(fy * h) - 2:int(fy * h) + 3]
        xs = np.flatnonzero(rows.any(axis=0))
        if len(xs) == 0:
            continue
        centers[name] = ((xs.min() + xs.max()) / 2.0 / w - 0.5, (xs.max() - xs.min()) / w)
    if "near" not in centers or centers["near"][1] < min_width_frac:
        return None
    far = centers.get("far", centers["near"])
    return {"offset_near": round(centers["near"][0], 3), "offset_far": round(far[0], 3), "width_near": round(centers["near"][1], 3),
            "area_frac": round(float(reg.mean()), 3), "bands": {k: (round(v[0], 3), round(v[1], 3)) for k, v in centers.items()}}


# ---- gate: does the ground below the UAV look like road at all? (the self-seeded mask cannot tell on its own) ----------------
def seed_token(grid: np.ndarray, seed=(0.375, 0.625, 0.72, 1.0)) -> np.ndarray:
    gh, gw, d = grid.shape
    c0 = int(seed[0] * gw)
    S = grid[int(seed[2] * gh):gh, c0:max(int(seed[1] * gw), c0 + 1)].reshape(-1, d).mean(0)
    return S / max(float(np.linalg.norm(S)), 1e-12)


class RoadGate:
    """Prototype of 'road below me' = mean of the seed tokens of frames known to be over the road. A frame passes when its seed token
    is closer than thr to it; thr defaults to (mean - 3 std) of the training cosines, never below `floor`."""

    def __init__(self, proto: np.ndarray, thr: float):
        self.proto, self.thr = proto, float(thr)

    @classmethod
    def build(cls, seeds: np.ndarray, floor: float = 0.5, k_std: float = 3.0) -> "RoadGate":
        if len(seeds) < 3:
            raise ValueError("need >= 3 road frames")
        p = seeds.mean(0); p /= max(float(np.linalg.norm(p)), 1e-12)
        c = seeds @ p
        return cls(p, max(floor, float(c.mean() - k_std * c.std())))

    def cos(self, grid: np.ndarray) -> float:
        return float(seed_token(grid) @ self.proto)

    def passes(self, grid: np.ndarray) -> bool:
        return self.cos(grid) >= self.thr

    def save(self, path: str) -> None:
        np.savez(path, proto=self.proto, thr=self.thr)

    @classmethod
    def load(cls, path: str) -> "RoadGate":
        z = np.load(path)
        return cls(z["proto"], float(z["thr"]))


def patch_road_center(grid: np.ndarray, gate: Optional[RoadGate] = None, size: Tuple[int, int] = (640, 480),
                      max_area: float = 0.65) -> Optional[Dict]:
    """Road centre from DINOv2 patches. None when the gate says the ground below is not road, when the region covers more than
    max_area of the image (a lawn or yard, not a road), or when no road region is found."""
    if gate is not None and not gate.passes(grid):
        return None
    r = road_center(np.zeros((size[1], size[0], 3), np.uint8), mask=patch_road_mask(grid, size))
    if r is None or r["area_frac"] > max_area:
        return None
    return r
