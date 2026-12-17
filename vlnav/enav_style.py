"""E-Nav-STYLE baseline (our re-implementation of the core ideas of UAV E-Nav, Jia et al., IEEE JSTARS 2026, vol. 19, p. 4119).
NOT the published system: it is labelled "E-Nav-style" everywhere. What it keeps from that paper's recipe, and what it does not:

  kept      zero-shot landmark matching with CLIP over several image scales, the left and right image halves scored separately;
            a step-and-look control cycle (a 3 m forward step, hover, observe, decide: the paper's discrete action set uses
            forward 3/6/9 m, turn 30 deg, up/down 3 m, stop); pilot rules instead of a learned policy (hold the road heading,
            steer toward the best-matching tile of the target, side gating, stop rule); an altitude-climb
            search when nothing resembling the target has been seen for a while; "not found" when the search budget runs out
  control   the instruction parser (the same sub-goal plan as our method) and the controller for turns and known-distance legs
            are SHARED with our hierarchical system, so the comparison isolates perception and decision: CLIP matching with pilot
            rules versus YOLO + colour + tracker + ground-side VLM verification
  not kept  the paper's own LLM planner, its trained components and its exact thresholds (not published in a form we can run).
            NO MAP of any kind (week 12 decision: the drone has no map information, so the paper's Mental Map is deliberately left out
            for both methods; it was only logged here, never used to decide, and the log is removed)
            The thresholds below are uncalibrated defaults; every look is logged (events.jsonl: clip_look) so they can be tuned offline

Pure logic: the CLIP model is injected (ClipMatcher on the laptop, a fake in the tests); no simulator, no ground truth."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .instruction import Plan
from .mission_exec import Action, ExecCfg, MissionExecutor, wrap

NEG_PROMPTS = ("a photo of a road", "a photo of a house", "a photo of trees", "a photo of a lawn", "a photo of a fence",
               "a photo of the red roof of a house", "a photo of a white car", "a photo of a black car", "a photo of a silver car",
               "a photo of a blue car", "a photo of a green car", "a photo of a truck")


@dataclass
class EnavCfg:
    step_m: float = 3.0              # one forward step between two looks (the paper's smallest forward action)
    settle_s: float = 0.6            # hover this long before a look so the frame is sharp
    look_timeout_s: float = 8.0      # a look that never answers counts as "nothing seen"
    thr: float = 0.50                # P(target prompt | prompt set) a look must reach (uncalibrated default)
    hits_needed: int = 2             # consecutive looks above thr before the landmark / target counts as found
    keep_thr: float = 0.25           # while approaching the target: below this the target counts as out of view
    lost_looks: int = 2              # consecutive looks below keep_thr before the target counts as passed
    max_track_m: float = 30.0        # approach at most this far after the first confirmation
    climb_after_m: float = 15.0      # searched this far without any look above weak_thr: climb
    weak_thr: float = 0.15
    climb_m: float = 3.0             # the paper's up/down action
    max_climbs: int = 2
    steer_gain: float = 0.5          # pilot rule: once the target is CONFIRMED and while it stays matched, steer toward the centre of its best-matching image tile; half the bearing, so the car is not pushed across the image centre into the other half
    steer_max_deg: float = 15.0
    grids: Sequence[int] = (1, 2, 3)  # image scales per half: the whole half, 2x2 tiles, 3x3 tiles
    temperature: float = 100.0       # CLIP logit scale
    neg_prompts: Sequence[str] = NEG_PROMPTS


# ---------------------------------------------------------------------------------------------- the CLIP matcher
def tiles(w: int, h: int, grids: Sequence[int]) -> List[Dict]:
    """Crops of BOTH image halves at several scales: [{half, grid, x0, y0, x1, y1}]. Pure geometry (tested)."""
    out = []
    for half, (xa, xb) in (("left", (0, w // 2)), ("right", (w // 2, w))):
        for g in grids:
            tw, th = (xb - xa) / g, h / g
            for r in range(g):
                for c in range(g):
                    out.append({"half": half, "grid": g, "x0": int(xa + c * tw), "y0": int(r * th), "x1": int(xa + (c + 1) * tw), "y1": int((r + 1) * th),
                                "cx": round((xa + (c + 0.5) * tw) / w, 4)})
    return out


def softmax_pos(sims: np.ndarray, temperature: float) -> np.ndarray:
    """sims (N, 1+Q): cosine similarity to [target prompt, negatives] -> (N,) probability of the target prompt."""
    z = temperature * sims
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 0] / e.sum(axis=1)


def half_scores(p: np.ndarray, spec: Sequence[Dict]) -> Dict:
    """Best crop of each half: {'left': p, 'right': p, 'best': {'left': grid, ...}, 'best_cx': {'left': x centre of that tile in 0..1, ...}}."""
    out, best, cx = {"left": 0.0, "right": 0.0}, {}, {}
    for i, s in enumerate(spec):
        if p[i] > out[s["half"]]:
            out[s["half"]] = float(p[i]); best[s["half"]] = s["grid"]; cx[s["half"]] = s.get("cx")
    return {**out, "best": best, "best_cx": cx}


class ClipMatcher:
    """Zero-shot multi-scale CLIP matcher (OpenCLIP ViT-B/32 through vlnav.grounding.ClipScorer). Runs on the laptop only."""

    def __init__(self, cfg: EnavCfg, device: str = "cpu"):
        from .grounding import ClipScorer, GroundingCfg
        self.cfg, self.scorer = cfg, ClipScorer(GroundingCfg(device=device))
        self.neg = self.scorer.encode_text(list(cfg.neg_prompts))
        self._pos: Dict[str, np.ndarray] = {}
        self.latency_ms: List[float] = []
        self.backend = f"openclip {self.scorer.cfg.clip_model}/{self.scorer.cfg.clip_pretrained} on {self.scorer.device}"

    def _positive(self, g: Dict) -> np.ndarray:
        key = f"{g.get('phrase')}|{g.get('color')}|{g.get('object')}"
        if key not in self._pos:
            texts = [f"a photo of {g.get('phrase') or 'a ' + g['color'] + ' ' + g['object']}", f"a photo of a {g['color']} {g['object']} parked on the street"]
            e = self.scorer.encode_text(texts).mean(axis=0, keepdims=True)
            self._pos[key] = e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
        return self._pos[key]

    def score(self, bgr: np.ndarray, goal: Dict) -> Dict:
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        spec = tiles(w, h, self.cfg.grids)
        img = self.scorer.encode_images([bgr[s["y0"]:s["y1"], s["x0"]:s["x1"]] for s in spec])
        sims = img @ np.concatenate([self._positive(goal), self.neg]).T
        res = half_scores(softmax_pos(sims, self.cfg.temperature), spec)
        res["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        self.latency_ms.append(res["ms"])
        return res

    def free(self) -> None:
        self.scorer.free()


# ---------------------------------------------------------------------------------------------- the executor
class EnavExecutor(MissionExecutor):
    """Same sub-goal plan, turn / follow / final-approach controller as MissionExecutor; the FIND phases are replaced by the
    step-and-look cycle with CLIP scores and pilot rules. The flight loop drives it with want_look() / on_scores()."""

    def __init__(self, plan: Plan, cfg: ExecCfg = ExecCfg(), ncfg: EnavCfg = EnavCfg()):
        super().__init__(plan, cfg, vlm_real=False)             # no ground-side VLM: the visual evidence is CLIP's
        self.ncfg = ncfg
        self.alt_delta = 0.0                                    # metres climbed by the altitude search (the flight loop adds it to the height hold)
        self.look_text = "-"
        self.hud_text = "E-Nav-style: CLIP zero-shot matcher + pilot rules"
        self.looks: List[Dict] = []
        self.n_climbs = 0
        self.steer_deg = 0.0
        self._fs = "idle"                                       # step | look
        self._step_ref = self._look_t = 0.0
        self._look_sent = False
        self._hits = self._lost = 0
        self._tracking = False
        self._track_ref = 0.0
        self._ref_route = self._ref_max = 0.0
        self._peak = 0.0
        self._dist_now = 0.0

    # ------------------------------------------------------------------ lifecycle
    def _next(self, t: float, yaw: float, dist_m: float) -> None:
        super()._next(t, yaw, dist_m)
        if not self.finished and self.goals[self.i]["action"] == "find":
            self._enter_find(t, dist_m)

    def _enter_find(self, t: float, dist_m: float) -> None:
        self._fs, self._look_t, self._look_sent = "look", t - self.ncfg.settle_s, False      # look at once: nothing to settle after a hover
        self._step_ref = dist_m
        self._hits = self._lost = 0
        self._tracking = False
        self.steer, self.steer_deg = 0.0, 0.0
        self._ref_route, self._ref_max, self._peak = self.route_dist, 0.0, 0.0
        self.look_text = "no look yet"

    # ------------------------------------------------------------------ inputs
    def on_frame(self, blobs: Sequence[Dict], dist_m: float, t: float, yaw: float) -> None:
        self.route_dist = dist_m - self.base_dist
        self._dist_now = dist_m
        if self.finished or self._phase != "find":
            return
        if self.route_dist > self.hi:                                   # the search budget is spent: "not found"
            self.evidence["route_m"] = round(self.route_dist, 1)
            self.evidence["clip_peak"] = round(self._peak, 3)
            self._finish(t, False, "search_exhausted")

    def want_vlm(self, t: float) -> Optional[Dict]:
        return None

    def want_look(self, t: float) -> Optional[Dict]:
        """The goal to score on the current frame, once per look, after the settle time."""
        if self.finished or self._phase != "find" or self._fs != "look" or self._look_sent or t - self._look_t < self.ncfg.settle_s:
            return None
        self._look_sent = True
        g = self.goals[self.i]
        return {"phrase": g.get("phrase"), "color": g["color"], "object": g["object"], "side": g.get("side"), "role": g["role"], "subgoal": self.i}

    def on_scores(self, res: Optional[Dict], t: float, yaw: float = 0.0) -> None:
        """One CLIP look finished. res = {'left': p, 'right': p, 'ms': ..} (None = the matcher failed: counted as nothing seen)."""
        if self.finished or self._phase != "find" or self._fs != "look":
            return
        g = self.goals[self.i]
        side = g.get("side")
        res = res or {"left": 0.0, "right": 0.0}
        s = max(res["left"], res["right"]) if side not in ("left", "right") else res[side]
        other = res["right" if side == "left" else "left"] if side in ("left", "right") else 0.0
        self._peak = max(self._peak, s)
        self.looks.append({"t": round(t, 2), "route_m": round(self.route_dist, 1), "role": g["role"], "score": round(s, 3), "ms": res.get("ms")})
        self.log(t, "clip_look", role=g["role"], side=side, score=round(s, 3), other_side=round(other, 3), ms=res.get("ms"),
                 scale=(res.get("best") or {}).get(side), hits=self._hits, tracking=self._tracking)
        self.look_text = f"CLIP {g['role']}/{side}: {s:.2f} (need {self.ncfg.thr:.2f}) hits {self._hits}"
        n = self.ncfg
        cx = (res.get("best_cx") or {}).get(side)
        if self._tracking:                                              # approaching the target until it leaves the view
            self._lost = self._lost + 1 if s < n.keep_thr else 0
            if self._lost >= n.lost_looks or self._dist_now - self._track_ref >= n.max_track_m:
                self.evidence.update(verified_by="clip", clip_peak=round(self._peak, 3), clip_looks=len(self.looks))
                self._condition_met(g, "passed", t, yaw, self._dist_now)
                return
        else:
            self._hits = self._hits + 1 if s >= n.thr else 0
            if self._hits >= n.hits_needed:
                if g["role"] == "landmark":
                    self.evidence.update(clip_peak=round(self._peak, 3))
                    self._condition_met(g, "clip", t, yaw, self._dist_now)
                    return
                self._tracking, self._track_ref, self._lost = True, self._dist_now, 0
                self.log(t, "target_seen", score=round(s, 3))
                self.status_text = "target matched: approaching until it leaves the view"
            else:                                                       # altitude-climb search when nothing like the target has been seen for a while
                self._ref_max = max(self._ref_max, s)
                if self.route_dist - self._ref_route >= n.climb_after_m:
                    if self._ref_max < n.weak_thr and self.n_climbs < n.max_climbs:
                        self.alt_delta += n.climb_m; self.n_climbs += 1
                        self.log(t, "climb", metres=n.climb_m, total_m=self.alt_delta, best_score=round(self._ref_max, 3))
                    self._ref_route, self._ref_max = self.route_dist, 0.0
        if g["role"] == "target":                                       # pilot rule 2: steer toward where the target matched, but only once it is confirmed
            if self._tracking:
                if cx is not None and s >= n.keep_thr:                  # out of view: keep the last steering for the final approach
                    lim = math.radians(n.steer_max_deg)
                    self.steer = max(-lim, min(lim, n.steer_gain * math.atan(2.0 * (cx - 0.5))))
                    self.steer_deg = round(math.degrees(self.steer), 1)
            else:                                                       # not (or no longer) confirmed: never leave a heading bias behind
                self.steer, self.steer_deg = 0.0, 0.0
        self._fs, self._step_ref = "step", self._dist_now

    # ------------------------------------------------------------------ outputs
    def command(self, yaw: float, dist_m: float, t: float) -> Action:
        self._dist_now = dist_m
        if self.finished or self._phase != "find":
            return super().command(yaw, dist_m, t)
        c = self.cfg
        self.route_dist = dist_m - self.base_dist
        h_cmd = self.heading + self.steer                               # pilot rule 1: hold the road heading (plus the target steering of rule 2)
        hold = max(-c.max_yaw_rate, min(c.max_yaw_rate, c.heading_gain * wrap(h_cmd - yaw)))
        if self._fs == "step":
            if dist_m - self._step_ref < self.ncfg.step_m:
                return Action("forward", c.search_mps, h_cmd, hold, self.status_text)
            self._fs, self._look_t, self._look_sent = "look", t, False
        if t - self._look_t > self.ncfg.look_timeout_s:                 # the matcher never answered: nothing seen
            self.log(t, "look_timeout")
            self.on_scores(None, t, yaw)
            if self.finished or self._phase != "find":
                return super().command(yaw, dist_m, t)
        return Action("hover", heading=h_cmd, yaw_rate=hold, note="looking: CLIP scores the left and right halves")

    # ------------------------------------------------------------------ for the HUD / report
    def status(self) -> Dict:
        s = super().status()
        s["tracker"] = self.look_text
        return s

    def summary(self) -> Dict:
        return {"looks": len(self.looks), "climbs": self.n_climbs, "climbed_m": self.alt_delta, "peak_score": round(self._peak, 3),
                "steer_deg": self.steer_deg, "uses_map": False, "thr": self.ncfg.thr, "keep_thr": self.ncfg.keep_thr, "step_m": self.ncfg.step_m,
                "note": "E-Nav-style baseline: CLIP zero-shot matching + pilot rules; parser and turn/leg controller shared with the hierarchical system; thresholds uncalibrated"}
