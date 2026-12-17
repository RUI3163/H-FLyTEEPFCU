"""Bridge M3 Localizer (embedding + gated kNN + sequence vote) to the frame-based Localizer protocol."""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from .features import Embedder
from .localization import Localizer as M3Localizer
from .types import LocFix

_STATUS = {"warmup": "searching", "gate_empty": "searching",
           "vote_spread": "searching", "fix": "fix"}


class M3LocalizerAdapter:
    def __init__(self, embedder: Embedder, loc: M3Localizer) -> None:
        self.embedder, self.loc = embedder, loc

    def localize(self, frame_id: int, rgb: np.ndarray, odom_xy_yaw: tuple[float, float, float]) -> LocFix:
        emb = self.embedder.embed([rgb])[0]                     # (384,)
        res = self.loc.step(emb, (odom_xy_yaw[0], odom_xy_yaw[1]))
        status = "fix" if res.fix is not None else ("lost" if res.lost else "searching")
        node = res.fix.node_id if res.fix is not None else None
        xy = res.fix.xy if res.fix is not None else (float(odom_xy_yaw[0]), float(odom_xy_yaw[1]))
        return LocFix(frame_id, node, status, xy, float(res.sigma_m), time.monotonic())