"""Shared types. No imports from other vlnav modules (keeps the import graph acyclic)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Frame:
    frame_id: int
    t: float
    rgb: np.ndarray          # BGR uint8 HxWx3
    depth: np.ndarray        # float32 HxW, NaN = no hit


@dataclass(frozen=True)
class LocFix:
    frame_id: int
    node: Optional[int]      # None when status != "fix"
    status: str              # "fix" | "searching" | "lost"
    xy: Tuple[float, float]  # localiser-corrected position (map frame, north/east)
    sigma_m: float
    t: float