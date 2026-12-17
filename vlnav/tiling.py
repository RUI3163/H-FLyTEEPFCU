"""Image tiling for the VLM (paper section 5.8: full image plus fixed overlapping regions).

A distant junction or object is a small part of a 448 px frame; cropping gives the model more pixels on it.
Pure numpy, no ground truth.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np


def make_tiles(img: np.ndarray, grid: int = 2, frac: float = 0.6, road_band: bool = True) -> List[Tuple[str, np.ndarray]]:
    """Full frame + grid x grid overlapping tiles (each frac of the frame size) + optional central 'road band'."""
    if img is None or img.ndim < 2:
        raise ValueError("image required")
    if not (0.2 <= frac <= 1.0) or grid < 1:
        raise ValueError("bad tiling parameters")
    h, w = img.shape[:2]
    th, tw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    ys = np.linspace(0, h - th, grid).round().astype(int) if grid > 1 else np.array([(h - th) // 2])
    xs = np.linspace(0, w - tw, grid).round().astype(int) if grid > 1 else np.array([(w - tw) // 2])
    tiles: List[Tuple[str, np.ndarray]] = [("full", img)]
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            tiles.append((f"t{r}{c}", img[y:y + th, x:x + tw]))
    if road_band:                                   # centre columns, upper-middle rows: where a far road crossing appears
        y0, y1, x0, x1 = int(h * 0.25), int(h * 0.75), int(w * 0.2), int(w * 0.8)
        tiles.append(("band", img[y0:y1, x0:x1]))
    return tiles


def region_crop(img: np.ndarray, region: str = "full") -> np.ndarray:
    """Fixed image regions used to turn 'on the right side' into geometry instead of asking the VLM to judge left/right."""
    h, w = img.shape[:2]
    if region == "full":
        return img
    if region == "right_half":
        return img[:, w // 2:]
    if region == "left_half":
        return img[:, : w // 2]
    if region == "center":
        return img[:, w // 4: 3 * w // 4]
    raise ValueError(f"unknown region {region!r}")
