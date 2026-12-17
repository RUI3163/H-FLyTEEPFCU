"""Scenario-specific recogniser for 'a red car parked beside the road' on the left or right.
Input per frame: red blobs (area px, cx, cy normalised) from vlnav.redblob.red_blobs. Output: a state
searching -> seen -> approaching -> stop (+ 'passed' when an approached car leaves the view).

Side is decided by GEOMETRY, robust to where the drone flies on the road (found on the first live flight: a 5 m lateral
offset made the left car sit at the image centre and pushed the right car to the edge):
  * with two or more red blobs the LEFTMOST is the left car and the RIGHTMOST the right car (cars on opposite kerbs);
  * with a single blob the image centre decides (left: cx < 0.46, right: cx >= 0.46);
  * blobs that continue an already confirmed landmark are excluded (`exclude`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

LEVELS = {"searching": 0, "seen": 1, "approaching": 2, "stop": 3}


@dataclass
class RedCarCfg:
    side: str = "right"
    centre_cx: float = 0.46
    pair_dx: float = 0.10     # two blobs at least this far apart in cx are on opposite sides
    seen_area: int = 10
    approach_area: int = 150
    stop_area: int = 600
    stop_cy: float = 0.85
    persist: int = 2          # consecutive frames needed to enter a level
    lost_frames: int = 3      # frames without the blob after 'approaching' -> passed
    lost_m: float = 0.0       # ... AND at least this many metres flown since the blob was last seen (0 = frames only, the old rule).
                              #     A frame count is a different distance at different frame rates; a detector that drops the car for
                              #     3 fast frames must not be read as 'the car has gone past'.

    @classmethod
    def for_side(cls, side: str, **kw) -> "RedCarCfg":
        return cls(side=side, **kw)


def near(a: Dict, b: Dict, gate: float = 0.15) -> bool:
    return abs(a["cx"] - b["cx"]) < gate and abs(a["cy"] - b["cy"]) < gate


def clusters(blobs: Sequence[Dict], cfg: RedCarCfg, exclude: Sequence[Dict] = ()) -> List[Dict]:
    """One representative (the largest blob) per car: fragments of the same car lie within ~0.07 in cx (a car seen side-on is wide)."""
    cand = sorted((b for b in blobs if b["area"] >= cfg.seen_area and not any(near(b, e) for e in exclude)),
                  key=lambda b: -b["area"])
    reps: List[Dict] = []
    for b in cand:
        if not any(abs(b["cx"] - r["cx"]) < 0.07 and abs(b["cy"] - r["cy"]) < 0.25 for r in reps):
            reps.append(b)
    return reps


def pick(blobs: Sequence[Dict], cfg: RedCarCfg, exclude: Sequence[Dict] = ()) -> Optional[Dict]:
    reps = clusters(blobs, cfg, exclude)
    if not reps:
        return None
    if cfg.side == "left":
        b = min(reps, key=lambda x: x["cx"])
        paired = any(o is not b and o["cx"] - b["cx"] >= cfg.pair_dx for o in reps)
        return b if (b["cx"] < cfg.centre_cx or paired) else None
    b = max(reps, key=lambda x: x["cx"])
    paired = any(o is not b and b["cx"] - o["cx"] >= cfg.pair_dx for o in reps)
    return b if (b["cx"] >= cfg.centre_cx or paired) else None


class RedCarTracker:
    def __init__(self, cfg: RedCarCfg = RedCarCfg()):
        self.cfg = cfg; self.hist: List[int] = []; self.state = "searching"; self.passed = False; self._miss = 0; self._seen_at = None
        self.last_blob: Optional[Dict] = None

    def _level(self, blobs: Sequence[Dict], exclude: Sequence[Dict]) -> int:
        c = self.cfg
        b = pick(blobs, c, exclude)
        self.last_blob = b
        if b is None:
            return 0
        if b["area"] >= c.stop_area and b["cy"] >= c.stop_cy:
            return 3
        return 2 if b["area"] >= c.approach_area else 1

    def update(self, blobs: Sequence[Dict], in_window: bool = True, exclude: Sequence[Dict] = (), dist_m: Optional[float] = None) -> str:
        lvl = self._level(blobs, exclude) if in_window else 0
        self.hist.append(lvl)
        k = self.cfg.persist
        if len(self.hist) >= k:
            reached = min(self.hist[-k:])
            if reached > LEVELS[self.state]:
                self.state = [n for n, v in LEVELS.items() if v == reached][0]
        self._miss = self._miss + 1 if lvl == 0 else 0
        if lvl > 0 and dist_m is not None:
            self._seen_at = dist_m
        flown = 0.0 if (dist_m is None or self._seen_at is None) else dist_m - self._seen_at
        if LEVELS[self.state] >= 2 and self._miss >= self.cfg.lost_frames and (self.cfg.lost_m <= 0 or dist_m is None or flown >= self.cfg.lost_m):
            self.passed = True
        return self.state
