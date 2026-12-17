"""Sequential sub-goal executor (pure logic: no simulator, no ground truth; unit-tested by replaying recorded frames).

The executor receives, per camera frame, the red blobs found in the image and the odometry distance; per control tick the
odometry yaw. It switches to the next sub-goal ONLY when the visual evidence for the current one is confirmed:

  turn         odometry yaw reaches the commanded heading
  follow_road  keep heading; the stated distance only opens a SEARCH WINDOW [lo*D, hi*D] (prior, never a trigger)
               (a leg that is followed by a turn is the exception: it is driven for exactly its distance)
  find         colour-blob tracker in the image zone of the stated side reaches its level (landmark: approaching;
               target: stop) AND the VLM said YES on the same image region (>= min_yes YES, latest YES)
  stop         fly final_approach_m by odometry, hover, then check the evidence list (final verification)

Fail-safes: leaving the window without the condition -> RECOVERY (below), then hover + "search_exhausted"; target cue without
VLM confirmation for vlm_confirm_timeout_s -> RECOVERY, then hover + "verification_failed". With the rule VLM backend (no real
visual check) the confirmation is bypassed and the report says so.

RECOVERY (week 12; only two actions, and a sub-goal is NEVER advanced on an unconfirmed landmark or target):
  trigger    (a) the search window is exhausted without the condition, (b) the landmark left the view without >= min_yes YES,
             (c) the target cue was seen but not confirmed within vlm_confirm_timeout_s
  actions    CREEP: fly recovery_creep_m forward at search speed, observing (frames and ground queries continue);
             SCAN : hover and yaw to +recovery_scan_deg, -recovery_scan_deg, back to 0, dwelling recovery_scan_dwell_s at each
  selection  (a),(b): creep first (the object may be just ahead), then scan; (c): scan first (a candidate is already visible and
             needs new viewpoints), then creep; the two alternate
  retry      at most recovery_max_actions actions per sub-goal; every confirmation ends recovery and the executor goes on
  terminate  all actions used without confirmation -> hover and fail with the original reason; counters in rec_stats"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .instruction import Plan
from .redcar import LEVELS, RedCarCfg, RedCarTracker, near


class UnsupportedCondition(ValueError):
    pass


@dataclass
class ExecCfg:
    cruise_mps: float = 3.0
    search_mps: float = 2.0
    approach_mps: float = 1.2
    final_mps: float = 1.5
    turn_rate_rps: float = math.radians(30.0)
    turn_tol_deg: float = 4.0
    window_lo: float = 0.6               # search window = [lo, hi] x stated distance
    window_hi: float = 1.3
    no_distance_hi_m: float = 400.0
    final_approach_m: float = 12.0       # flown after the stop cue: at the cue the car is ~14-17 m ahead and below the frame
    lost_m: float = 0.0                  # metres flown without the target before 'passed' (0 = 3 frames only); the YOLO flights use 2.5
    vlm_min_yes: int = 2
    vlm_period_s: float = 1.2
    vlm_inflight_timeout_s: float = 15.0
    vlm_confirm_timeout_s: float = 10.0
    open_last_leg: bool = True           # week 12: the last leg's distance is only a prior: after the final turn follow the road until the landmark is seen
    open_leg_fast_m: float = 50.0        # ... cruising at full speed for this many metres of it (min(this, 0.6 x stated distance)), then searching slowly
    search_climb_m: float = 0.0          # extra climb on the open last leg; 0 = none: the altitude change belongs in the INSTRUCTION ("Climb 5 metres.")
    hover_for_vlm: bool = True           # week 12: hover while a ground-side VLM verdict is pending (or the 2nd YES is still missing) near a candidate
    hover_for_vlm_max_s: float = 12.0    # ... but never longer than this per sub-goal, so a dead link cannot freeze the flight
    cand_min_conf: float = 0.30          # onboard-AI candidates (blobs carrying conf/age/track_id): weakest accepted at the 'seen' level
    cand_min_age: int = 2                #   ... and the number of frames a track must have been matched before it is sent to the ground
    max_queries_per_track: int = 6       # one track is never sent to the ground more often than this
    heading_gain: float = 1.0
    steer_gain: float = 0.8              # visual steering toward the target car: bearing = atan(2*(cx-0.5)) for a 90 deg camera
    steer_max_deg: float = 15.0
    steer_smooth: float = 0.3
    max_yaw_rate: float = 0.35
    recovery: bool = True                # week 12: two simple recovery actions (creep forward / hover and scan) instead of giving up
    recovery_creep_m: float = 5.0
    recovery_scan_deg: float = 35.0
    recovery_scan_dwell_s: float = 2.0   # >= two camera frames and one ground-query period at each scan angle
    recovery_max_actions: int = 4        # actions per sub-goal, alternating creep and scan
    recovery_turn_tol_deg: float = 5.0


@dataclass
class Action:
    kind: str                            # "hover" | "turn" | "forward" | "done"
    speed: float = 0.0
    heading: float = 0.0                 # rad, odometry frame (NED yaw)
    yaw_rate: float = 0.0                # rad/s, positive = clockwise (yaw increasing)
    note: str = ""


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class MissionExecutor:

    def __init__(self, plan: Plan, cfg: ExecCfg = ExecCfg(), vlm_real: bool = True):
        self.plan, self.cfg, self.vlm_real = plan, cfg, vlm_real
        self.goals = [g for g in plan.subgoals if g["action"] != "takeoff"]
        for g in self.goals:
            if g["action"] == "find" and (g["color"], g["object"]) != ("red", "car"):
                raise UnsupportedCondition(
                    f"the recogniser exists only for the fixed scenario's landmark (a red car), not '{g['color']} {g['object']}'")
        self.i = -1
        self.events: List[Dict] = []
        self.status_text = "idle"
        self.finished = False
        self.success: Optional[bool] = None
        self.failure: Optional[str] = None
        self.heading = 0.0
        self.base_dist = 0.0
        self.route_dist = 0.0
        self.lo, self.hi = 0.0, cfg.no_distance_hi_m
        self.alt_delta = 0.0                       # metres above the cruise altitude (the flight loop adds it to the height hold)
        self.tracker: Optional[RedCarTracker] = None
        self.answers: List[bool] = []
        self.all_answers: List[Dict] = []          # every VLM answer of the mission, with the sub-goal it belonged to
        self._query_out_t: Optional[float] = None
        self._last_query_t = -1e9
        self._cue_t: Optional[float] = None
        self._dist_at_stop = 0.0
        self.landmarks_done: List[int] = []
        self.evidence: Dict = {}
        self._phase = "idle"             # turn | follow | find | final | hover_wait | done
        self._turn_target = 0.0
        self.last_blobs: Sequence[Dict] = ()
        self.vlm_backend: Optional[str] = None
        self._lm_blob: Optional[Dict] = None        # last image position of the confirmed landmark car
        self._lm_gone = 0
        self.steer = 0.0                             # heading offset (rad) toward the target car, from where it sits in the image
        self._onboard = False                        # blobs come from the onboard AI (they carry conf / age / track_id)
        self._asked: Dict = {}                       # (sub-goal, track id) -> number of ground queries
        self.n_gated = 0                             # ground queries withheld because the candidate was not meaningful yet
        self._rec: Optional[Dict] = None             # the active recovery: {"reason", "seq", "k", "stage", ...}
        self._rec_used = False                       # the current sub-goal has already used its recovery budget
        self.rec_stats: Dict = {"enabled": bool(cfg.recovery), "triggers": 0, "creeps": 0, "scans": 0, "creep_m": 0.0, "reasons": [],
                                "recovered": 0, "failed": 0}

    # ------------------------------------------------------------------ events
    def log(self, t: float, kind: str, **kw) -> None:
        self.events.append({"t": round(t, 2), "kind": kind, "subgoal": self.i, "route_m": round(self.route_dist, 1), **kw})

    def goal_labels(self) -> List[str]:
        return [x for x in (Plan("", [{"action": "takeoff"}] + self.goals, "").describe())][1:]

    # ------------------------------------------------------------------ lifecycle
    def start(self, yaw: float, dist_m: float, t: float) -> None:
        self.heading, self.base_dist = yaw, dist_m
        self.log(t, "mission_start", plan_source=self.plan.source, plan=self.plan.describe())
        self._next(t, yaw, dist_m)

    def _next(self, t: float, yaw: float, dist_m: float) -> None:
        if self._rec is not None:                                     # a confirmation ended the recovery of the previous sub-goal
            self.rec_stats["recovered"] += 1
            self.log(t, "recovery_end", outcome="confirmed", actions=self._rec["k"] + 1)
        self._rec, self._rec_used = None, False
        self.i += 1
        if self.i >= len(self.goals):
            self._finish(t, True, None); return
        g = self.goals[self.i]
        a = g["action"]
        self.answers, self._query_out_t, self._cue_t = [], None, None
        if a == "turn":
            sgn = -1.0 if g["direction"] == "left" else 1.0
            self._turn_target = wrap(self.heading + sgn * math.radians(g.get("degrees", 90)))      # from the commanded heading, so turn errors do not add up over a long route
            self._phase = "turn"; self.status_text = f"turning {g['direction']}"
        elif a == "follow_road":
            self.base_dist = dist_m
            d = g.get("distance_m")
            if g.get("exact") and d:                                  # an intermediate leg: drive exactly this far, then the next turn
                self.lo, self.hi = float(d), float(d) * self.cfg.window_hi
            elif self.cfg.open_last_leg and any(x.get("exact") for x in self.goals):      # only after an exact leg + turn (multi-leg routes); a single-leg route keeps its closed window (clean 'not found' on N1)
                fast = min(self.cfg.open_leg_fast_m, 0.6 * d) if d else self.cfg.open_leg_fast_m
                self.lo, self.hi = fast, self.cfg.no_distance_hi_m           # the stated distance is a prior, not a limit: cruise `fast` m, then look slowly until it is seen
                if self.cfg.search_climb_m > 0:
                    self.alt_delta = float(self.cfg.search_climb_m)
                    self.log(t, "search_climb", metres=self.alt_delta, stated=d)
            else:
                self.lo, self.hi = (self.cfg.window_lo * d, self.cfg.window_hi * d) if d else (0.0, self.cfg.no_distance_hi_m)
            self._phase = "follow"; self.status_text = "following the road"
            self.log(t, "window", lo=round(self.lo, 1), hi=round(self.hi, 1), stated=d)
        elif a == "find":
            self.tracker = RedCarTracker(RedCarCfg.for_side(g.get("side") or "right", lost_m=self.cfg.lost_m))
            self._phase = "find"; self.status_text = f"looking for the {g['role']}: {g['color']} {g['object']} ({g.get('side') or 'any side'})"
        elif a == "climb":                                            # altitude change from the instruction: the flight loop adds alt_delta to the height hold
            self.alt_delta += float(g["metres"])
            self.log(t, "climb", metres=float(g["metres"]), total_m=self.alt_delta)
            self._next(t, yaw, dist_m); return
        elif a == "stop":
            self._dist_at_stop = dist_m
            self._phase = "final"; self.status_text = "final approach"
        self.log(t, "subgoal_start", action=a, detail={k: v for k, v in g.items() if k != "action"})

    def _finish(self, t: float, ok: bool, why: Optional[str]) -> None:
        self.finished, self._phase = True, "done"
        self.success, self.failure = ok, why
        self.status_text = "mission complete" if ok else f"stopped: {why}"
        self.log(t, "mission_end", ok=ok, why=why, evidence=self.evidence)

    # ------------------------------------------------------------------ inputs
    def on_frame(self, blobs: Sequence[Dict], dist_m: float, t: float, yaw: float) -> None:
        self.last_blobs = blobs
        self.route_dist = dist_m - self.base_dist
        if blobs and "conf" in blobs[0]:
            self._onboard = True
        if self.finished or self._phase != "find":
            return
        g = self.goals[self.i]
        if self.route_dist > self.hi and self._rec is None:
            if not self._start_recovery(t, "window_exhausted", dist_m, "search_exhausted"):
                self.evidence["route_m"] = round(self.route_dist, 1)
                self._finish(t, False, "search_exhausted"); return
        before = self.tracker.state
        exclude = []
        if g["role"] == "target" and self._lm_blob is not None:          # never mistake the landmark car for the target
            m = [b for b in blobs if near(b, self._lm_blob, 0.2)]
            if m:
                self._lm_blob = min(m, key=lambda b: abs(b["cx"] - self._lm_blob["cx"]) + abs(b["cy"] - self._lm_blob["cy"]))
                exclude, self._lm_gone = [self._lm_blob], 0
            else:
                self._lm_gone += 1
                if self._lm_gone > 5:
                    self._lm_blob = None
        st = self.tracker.update(blobs, in_window=True, exclude=exclude, dist_m=self.route_dist)
        if g["role"] == "landmark" and self.tracker.last_blob is not None:
            self._lm_blob = self.tracker.last_blob
        if g["role"] == "target" and self.tracker.last_blob is not None and LEVELS[self.tracker.state] >= LEVELS["seen"]:
            raw = self.cfg.steer_gain * math.atan(2.0 * (self.tracker.last_blob["cx"] - 0.5))
            lim = math.radians(self.cfg.steer_max_deg)
            raw = max(-lim, min(lim, raw))
            self.steer = (1 - self.cfg.steer_smooth) * self.steer + self.cfg.steer_smooth * raw
        if st != before:
            cb = self.tracker.last_blob or {}
            self.log(t, "recogniser_state", state=st, area=max((b["area"] for b in blobs), default=0),
                     **{k: (round(cb[k], 2) if isinstance(cb[k], float) else cb[k]) for k in ("label", "conf", "track_id", "side") if k in cb})
        need = "approaching" if g["role"] == "landmark" else "stop"
        if LEVELS[st] >= LEVELS[need]:
            if self._cue_t is None:
                self._cue_t = t; self.log(t, "visual_cue", level=st)
            if self._confirmed(g["role"]):
                self._condition_met(g, st, t, yaw, dist_m)
            elif t - self._cue_t > self.cfg.vlm_confirm_timeout_s and g["role"] == "target" and self._rec is None:
                if not self._start_recovery(t, "verification_timeout", dist_m, "verification_failed"):
                    self._finish(t, False, "verification_failed")
        if self.tracker.passed and not self.finished and self._phase == "find" and self.goals[self.i] is g:
            if self._confirmed(g["role"], passed=True):
                self._condition_met(g, "passed", t, yaw, dist_m)
            elif g["role"] == "landmark" and self._rec is None:
                # the landmark left the view before the VLM confirmed it: NEVER advance on it (week 12); recover instead
                self.log(t, "landmark_unconfirmed", note="left the view with fewer than min_yes YES; not advancing")
                if not self._start_recovery(t, "landmark_unconfirmed", dist_m, "search_exhausted"):
                    self.evidence["route_m"] = round(self.route_dist, 1)
                    self._finish(t, False, "search_exhausted")

    # ------------------------------------------------------------------ recovery
    def _start_recovery(self, t: float, reason: str, dist_m: float, fail_as: str) -> bool:
        """True = recovery started; False = disabled or this sub-goal already used its budget (the caller then fails with `fail_as`)."""
        c = self.cfg
        if not c.recovery or self._rec_used or c.recovery_max_actions <= 0:
            return False
        first = "scan" if reason == "verification_timeout" else "creep"
        other = "creep" if first == "scan" else "scan"
        seq = [first if k % 2 == 0 else other for k in range(c.recovery_max_actions)]
        self._rec_used = True
        self._rec = {"reason": reason, "fail_as": fail_as, "seq": seq, "k": 0, "stage": 0, "dwell_t": None, "dist0": dist_m, "started": False}
        self.rec_stats["triggers"] += 1
        self.rec_stats["reasons"].append(reason)
        self.log(t, "recovery_start", reason=reason, plan=seq)
        return True

    def _recovery_command(self, yaw: float, dist_m: float, t: float) -> Action:
        c, r = self.cfg, self._rec
        kind = r["seq"][r["k"]]
        if not r["started"]:
            r.update(started=True, stage=0, dwell_t=None, dist0=dist_m)
            self.log(t, "recovery_action", action=kind, index=r["k"])
            self.rec_stats["creeps" if kind == "creep" else "scans"] += 1
        self.status_text = f"recovery {r['k'] + 1}/{len(r['seq'])}: {'creep forward' if kind == 'creep' else 'hover and scan'} ({r['reason']})"
        done = False
        if kind == "creep":
            flown = dist_m - r["dist0"]
            if flown >= c.recovery_creep_m:
                self.rec_stats["creep_m"] = round(self.rec_stats["creep_m"] + flown, 1)
                done = True
            else:
                hold = max(-c.max_yaw_rate, min(c.max_yaw_rate, c.heading_gain * wrap(self.heading - yaw)))
                return Action("forward", c.search_mps, self.heading, hold, self.status_text)
        else:
            offs = (math.radians(c.recovery_scan_deg), -math.radians(c.recovery_scan_deg), 0.0)
            tgt = wrap(self.heading + offs[r["stage"]])
            err = wrap(tgt - yaw)
            hold = max(-c.max_yaw_rate, min(c.max_yaw_rate, c.heading_gain * err))
            if abs(err) < math.radians(c.recovery_turn_tol_deg):
                if r["dwell_t"] is None:
                    r["dwell_t"] = t
                elif t - r["dwell_t"] >= c.recovery_scan_dwell_s:
                    r["stage"] += 1; r["dwell_t"] = None
                    if r["stage"] >= len(offs):
                        done = True
            if not done:
                return Action("hover", heading=tgt, yaw_rate=hold, note=self.status_text)
        if done:
            r["k"] += 1; r["started"] = False
            if r["k"] >= len(r["seq"]):
                self.rec_stats["failed"] += 1
                self.log(t, "recovery_end", outcome="exhausted", actions=len(r["seq"]))
                self.evidence["route_m"] = round(self.route_dist, 1)
                self.evidence["recovery"] = dict(self.rec_stats)
                fail = r["fail_as"]
                self._rec = None
                self._finish(t, False, fail)
                return Action("done", note=self.status_text)
            return self._recovery_command(yaw, dist_m, t)
        return Action("hover", note=self.status_text)

    def _confirmed(self, role: str = "target", passed: bool = False) -> bool:
        """Landmark: >= min_yes YES answers. Target: the same AND the latest answer is YES (the car must still look right now)."""
        if not self.vlm_real:
            return True
        if sum(self.answers) < self.cfg.vlm_min_yes:
            return False
        return role == "landmark" or passed or self.answers[-1]

    def _condition_met(self, g: Dict, level: str, t: float, yaw: float, dist_m: float) -> None:
        self.log(t, "condition_confirmed", role=g["role"], level=level, vlm_yes=sum(self.answers), vlm_asked=len(self.answers),
                 vlm_real=self.vlm_real)
        if g["role"] == "landmark":
            self.landmarks_done.append(self.i)
        else:
            self.evidence.update(target_level=level, vlm_confirmed=self._confirmed("target", level == "passed"), vlm_real=self.vlm_real,
                                 vlm_backend=self.vlm_backend, route_m=round(self.route_dist, 1),
                                 within_window=self.lo <= self.route_dist <= self.hi, landmarks_confirmed=len(self.landmarks_done))
        self._next(t, yaw, dist_m)

    def want_vlm(self, t: float) -> Optional[Dict]:
        """A candidate observation worth sending to the ground-side VLM, when the current condition is visually plausible
        (never while one is in flight). With the onboard AI a candidate must also be meaningful: detector confidence and
        track age at the 'seen' level, and a per-track budget. The query carries the sub-goal wording for the semantic check."""
        if self.finished or self._phase != "find" or self.tracker is None or self.tracker.state == "searching":
            return None
        if self._query_out_t is not None and t - self._query_out_t < self.cfg.vlm_inflight_timeout_s:
            return None
        if t - self._last_query_t < self.cfg.vlm_period_s:
            return None
        c = self.cfg
        g = self.goals[self.i]
        cand = self.tracker.last_blob
        if self._onboard:
            if self.tracker.state == "seen" and (cand is None or cand.get("conf", 0.0) < c.cand_min_conf or cand.get("age", 0) < c.cand_min_age):
                self.n_gated += 1
                return None
            if cand is not None and self._asked.get((self.i, cand.get("track_id")), 0) >= c.max_queries_per_track:
                self.n_gated += 1
                return None
            if cand is not None:
                k = (self.i, cand.get("track_id"))
                self._asked[k] = self._asked.get(k, 0) + 1
        self._query_out_t = self._last_query_t = t
        side = g.get("side")
        return {"region": f"{side}_half" if side else "full", "key": f"cond{self.i}",
                "prompt": f"Is there a {g['color']} {g['object']} parked beside the road? Answer YES or NO.",
                "candidate": cand, "phrase": g.get("phrase"), "role": g["role"], "side": side, "colour": g["color"],
                "object": g["object"], "subgoal": self.i}

    def on_vlm(self, yes: bool, backend: str, t: float) -> None:
        self._query_out_t = None
        self.vlm_backend = backend
        self.answers.append(bool(yes))
        self.all_answers.append({"subgoal": self.i, "yes": bool(yes), "t": round(t, 2), "backend": backend})
        self.log(t, "vlm_answer", yes=bool(yes), backend=backend)

    # ------------------------------------------------------------------ outputs
    def command(self, yaw: float, dist_m: float, t: float) -> Action:
        c = self.cfg
        self.route_dist = dist_m - self.base_dist
        if self.finished:
            return Action("done", note=self.status_text)
        if self._phase == "turn":
            err = wrap(self._turn_target - yaw)
            if abs(err) < math.radians(c.turn_tol_deg):
                self.heading = self._turn_target
                self.log(t, "turn_done", yaw_deg=round(math.degrees(yaw) % 360, 1))
                self._next(t, yaw, dist_m)
                return self.command(yaw, dist_m, t)
            return Action("turn", yaw_rate=math.copysign(c.turn_rate_rps, err), note=self.status_text)
        if self._rec is not None and self._phase == "find":
            return self._recovery_command(yaw, dist_m, t)
        h_cmd = self.heading + (self.steer if self._phase in ("find", "final") else 0.0)
        hold = max(-c.max_yaw_rate, min(c.max_yaw_rate, c.heading_gain * wrap(h_cmd - yaw)))
        if self._phase == "follow":
            if self.route_dist >= self.lo:
                self.log(t, "follow_done", reason="leg distance reached" if self.goals[self.i].get("exact") else "search window reached")
                self._next(t, yaw, dist_m)
                return self.command(yaw, dist_m, t)
            return Action("forward", c.cruise_mps, self.heading, hold, self.status_text)
        if self._phase == "find":
            g = self.goals[self.i]
            st = self.tracker.state if self.tracker else "searching"
            slow = g["role"] == "target" and LEVELS[st] >= LEVELS["approaching"]
            if g["role"] == "target" and self._cue_t is not None and st == "stop":
                return Action("hover", heading=h_cmd, yaw_rate=hold, note="target cue: waiting for the visual confirmation")
            if self._should_hover_for_vlm(g, st, t):
                return Action("hover", heading=h_cmd, yaw_rate=hold, note="hovering: waiting for the ground-side VLM verdict")
            return Action("forward", c.approach_mps if slow else c.search_mps, h_cmd, hold, self.status_text)
        if self._phase == "final":
            flown = dist_m - self._dist_at_stop
            if flown >= c.final_approach_m:
                self.evidence["final_flown_m"] = round(flown, 1)
                ok = bool(self.evidence.get("vlm_confirmed")) and bool(self.evidence.get("within_window")) \
                    and self.evidence.get("target_level") in ("stop", "passed")
                self._finish(t, ok, None if ok else "final_evidence_incomplete")
                return Action("done", note=self.status_text)
            return Action("forward", c.final_mps, h_cmd, hold, self.status_text)
        return Action("hover", note=self.status_text)

    def _should_hover_for_vlm(self, g: Dict, st: str, t: float) -> bool:
        """Hold position while the ground-side VLM is answering about a candidate that is close ('approaching' or nearer), and until the
        confirmations needed (min_yes) are in. A verdict that takes 5-8 s at 3 m/s otherwise arrives after the car is behind the drone."""
        c = self.cfg
        if not c.hover_for_vlm or not self.vlm_real or LEVELS[st] < LEVELS["approaching"]:
            self._hover_t0 = None
            return False
        if sum(self.answers) >= c.vlm_min_yes:                       # enough YES already: keep moving, the later answers only refresh the evidence
            return False
        waiting = self._query_out_t is not None or (0 < sum(self.answers) < c.vlm_min_yes and bool(self.answers) and self.answers[-1])
        if not waiting:
            return False
        if getattr(self, "_hover_t0", None) is None or getattr(self, "_hover_i", -1) != self.i:
            self._hover_t0, self._hover_i = t, self.i
            self.log(t, "hover_for_vlm", role=g["role"], state=st)
        if t - self._hover_t0 > c.hover_for_vlm_max_s:
            return False
        return True

    # ------------------------------------------------------------------ for the HUD
    def status(self) -> Dict:
        states = []
        for k, lab in enumerate(self.goal_labels()):
            states.append((lab, "done" if k < self.i or (self.finished and self.success) else "active" if k == self.i else "pending"))
        return {"goals": states, "text": self.status_text, "route_m": round(self.route_dist, 1), "lo": round(self.lo, 1),
                "hi": round(self.hi, 1), "tracker": self.tracker.state if self.tracker else "-", "vlm": [a["yes"] for a in self.all_answers],
                "finished": self.finished, "success": self.success, "failure": self.failure}
