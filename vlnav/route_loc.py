"""Camera-based localisation along the fixed route (DINOv2 CLS embeddings + the existing Localizer; no ground truth at flight time).

Route map = embeddings of recorded frames with known positions, restricted to frames flown along the road (heading within tol of the
route heading, above min_alt). At flight time each frame is matched to the map, gated by odometry uncertainty and confirmed by a
sequence vote (vlnav.localization.Localizer). The known START position comes from the scenario (P0), NOT from live ground truth;
odometry is relative to it. along_route() turns a position into the distance flown along the road."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import LocCfg
from .localization import Localizer

WEST = (0.0, -1.0)                      # route direction in (north, east): the road runs west after the left turn


def select_reference(metas: Sequence[Dict], heading_deg: float = 270.0, tol_deg: float = 35.0, min_alt: float = 5.0) -> List[int]:
    """Indices of recorded frames flown along the route: has a frame file, high enough, heading within tol of the route heading."""
    out = []
    for i, m in enumerate(metas):
        if not m.get("stem") or m.get("alt", 99.0) < min_alt:
            continue
        d = abs((m["yaw_deg"] - heading_deg + 180.0) % 360.0 - 180.0)
        if d <= tol_deg:
            out.append(i)
    return out


def along_route(xy: Sequence[float], start_xy: Sequence[float], direction: Tuple[float, float] = WEST) -> float:
    d = np.asarray(direction, float); d = d / np.linalg.norm(d)
    return float((np.asarray(xy, float) - np.asarray(start_xy, float)) @ d)


@dataclass
class RouteMap:
    emb: np.ndarray                     # (N, 384) L2-normalised CLS embeddings
    xy: np.ndarray                      # (N, 2) world (north, east) of each reference frame
    spacing: float                      # median distance between consecutive reference frames (m)

    @classmethod
    def build(cls, emb: np.ndarray, xy: np.ndarray) -> "RouteMap":
        xy = np.asarray(xy, float)
        order = np.lexsort((xy[:, 0], -xy[:, 1]))                     # along the route (westward = decreasing east)
        emb, xy = np.asarray(emb, np.float32)[order], xy[order]
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        step = step[step > 0.5]
        return cls(emb, xy, float(np.median(step)) if len(step) else 3.0)

    def save(self, path: str) -> None:
        np.savez(path, emb=self.emb, xy=self.xy, spacing=self.spacing)

    @classmethod
    def load(cls, path: str) -> "RouteMap":
        z = np.load(path)
        return cls(z["emb"], z["xy"], float(z["spacing"]))

    def localizer(self, cfg: Optional[LocCfg] = None) -> Localizer:
        n = len(self.emb)
        return Localizer(self.emb, self.xy, np.zeros(n, int), np.arange(n), np.arange(n), cfg or LocCfg(), self.spacing)


class RouteLocalizer:
    """One object per flight: step(embedding, odometry_xy_relative_to_start) -> dict for the log."""

    def __init__(self, rmap: RouteMap, start_xy: Sequence[float], cfg: Optional[LocCfg] = None):
        self.loc, self.start = rmap.localizer(cfg), np.asarray(start_xy, float)

    def step(self, emb: np.ndarray, odo_rel_xy: Sequence[float]) -> Dict:
        world = self.start + np.asarray(odo_rel_xy, float)
        r = self.loc.step(emb, world)
        out = {"fix": r.fix is not None, "reason": r.reason, "sigma_m": round(r.sigma_m, 1), "lost": bool(r.lost),
               "s_odo": round(along_route(world, self.start), 1)}
        if r.fix is not None:
            out.update(s_fix=round(along_route(r.fix.xy, self.start), 1), spread_m=round(r.fix.spread_m, 1), sim=round(r.fix.sim, 3))
        out["s_est"] = round(along_route(world + self.loc.offset, self.start), 1)        # odometry corrected by the last fix
        return out
