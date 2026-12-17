"""Mission FSM. Sole writer of PlanBuffer.

Phases:
  APPROACH (if cfg.mission.approach_left_m > 0): strafe to (0, -approach_left_m) in world frame,
      yaw held. Original scenario-1 "hover left first, then follow north" prior.
      No reanchor during APPROACH — the strafe is open-loop dead reckoning.
  NAVIGATE: graph route via A*, pure pursuit, arrival + VLM verify, LOST_SWEEP on sustained no-fix.
  VERIFY:   hover, ask VLM (or RuleVLM), YES->ARRIVED, NO->NAVIGATE.
  LOST_SWEEP: bounded 360 scans, then abort.

Routing robustness: localiser fixes can land on a different pass than the goal
(M2 shortcut scope is "same_root", so cross-pass routes don't exist). When
`_route(src, goal)` returns None, `_publish_route` falls back to `start_node`,
then to the nearest reachable node. `cur_node` is updated to whichever src
actually succeeded, so `_dist_goal` stays meaningful.

initial_search_grace_s suppresses LOST_SWEEP during the P0->road transit."""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Protocol

import networkx as nx
import numpy as np

from .arrival import ArrivalChecker, accept_set
from .config import Config
from .odometry import DeadReckoner
from .plan_buffer import Heartbeat, LatestSlot, Mode, PlanBuffer
from .planner import plan_path
from .types import Frame, LocFix
from .watchdog import LostRecovery

log = logging.getLogger("vlnav.mission_fsm")


class State(str, Enum):
    APPROACH = "approach"
    NAVIGATE = "navigate"
    VERIFY = "verify"
    LOST_SWEEP = "lost_sweep"
    ARRIVED = "arrived"
    FAILED = "failed"


@dataclass(frozen=True)
class VLMResult:
    req_id: int
    answer: Any
    latency_s: float
    backend: str


class VLMClient(Protocol):
    def submit(self, kind: str, payload: dict, key: Optional[str] = None) -> int: ...
    def poll(self) -> list[VLMResult]: ...
    def fallback_verify(self, depth: np.ndarray) -> str: ...


class RuleVLM:
    """Deterministic fallback. Open-both-sides depth heuristic for arrival; YES otherwise."""
    def __init__(self, side_frac: float = 0.15, open_m: float = 50.0) -> None:
        self.side_frac, self.open_m = side_frac, open_m
        self._results: list[VLMResult] = []
        self._next = 0

    def submit(self, kind: str, payload: dict, key: Optional[str] = None) -> int:
        self._next += 1
        ans = self._answer(kind, payload)
        self._results.append(VLMResult(self._next, ans, 0.0, "rule"))
        return self._next

    def poll(self) -> list[VLMResult]:
        r, self._results = self._results, []
        return r

    def fallback_verify(self, depth: np.ndarray) -> str:
        return self._answer("arrival", {"depth": depth})

    def _answer(self, kind: str, payload: dict) -> str:
        if kind == "arrival":
            d = payload.get("depth")
            if d is None:
                return "YES"
            d = np.asarray(d, dtype=np.float32)
            d = np.where(np.isfinite(d) & (d > 0), d, 1000.0)
            h, w = d.shape
            k = max(1, int(w * self.side_frac))
            return "YES" if (float(np.median(d[:, :k])) > self.open_m
                             and float(np.median(d[:, -k:])) > self.open_m) else "NO"
        return "YES"


def _node_xy(g: nx.Graph, n: Any) -> tuple[float, float]:
    o = g.nodes[n]["odo"]
    return float(o[0]), float(o[1])


def _route(g: nx.Graph, start: Any, goal: Any) -> Optional[list[Any]]:
    p = plan_path(g, start, [goal])
    return p[0] if p is not None else None


class MissionFSM:
    def __init__(self, g: nx.Graph, start_node: Any, goal_node: Any,
                 plans: PlanBuffer, hb: Heartbeat, fixes: LatestSlot, frames: LatestSlot,
                 odom: DeadReckoner, vlm: VLMClient, cfg: Config,
                 clock=time.monotonic) -> None:
        self.g, self.start_node, self.goal = g, start_node, goal_node
        self.plans, self.hb, self.fixes, self.frames = plans, hb, fixes, frames
        self.odom, self.vlm, self.cfg, self.clock = odom, vlm, cfg, clock
        self.state = State.NAVIGATE
        self.reason = ""
        self.t0: Optional[float] = None
        self.last_fix_id = -1
        self.cur_node = start_node
        self.route: list[Any] = []
        self.first_fix_t: Optional[float] = None

        acc = accept_set(g, [goal_node])
        self.arrival = ArrivalChecker(acc, _node_xy(g, goal_node), cfg.arrival)
        self.recovery = LostRecovery(cfg.recovery)
        self.no_fix = 0

        self._verify_t = 0.0
        self._pending_vlm: Optional[int] = None
        self._pending_depth: Optional[np.ndarray] = None

        self._last_status_log: Optional[float] = None
        self._fix_count = 0

        self.events: list[tuple[float, str]] = []
        self.verify_log: list[dict] = []

    def _ev(self, now: float, msg: str) -> None:
        self.events.append((now, msg))
        log.info("[%.2f] %s", now, msg)

    @property
    def done(self) -> bool:
        return self.state in (State.ARRIVED, State.FAILED)

    @property
    def success(self) -> bool:
        return self.state is State.ARRIVED

    def _in_grace(self, now: float) -> bool:
        if self.first_fix_t is not None:
            return False
        if self.t0 is None:
            return True
        return (now - self.t0) < self.cfg.mission.initial_search_grace_s

    def _publish_route(self, src: Any, reason: str, now: float) -> bool:
        """Publish a route from `src` to goal. Falls back to start_node, then nearest reachable node.
        On success, cur_node := the node actually used as route origin."""
        r = _route(self.g, src, self.goal)
        chosen = src
        if r is None and src != self.start_node:
            self._ev(now, f"route from {src} failed; trying start_node={self.start_node}")
            r = _route(self.g, self.start_node, self.goal)
            chosen = self.start_node
        if r is None:
            o = self.odom.state()
            nodes = sorted(self.g.nodes,
                           key=lambda n: ((_node_xy(self.g, n)[0] - o.x) ** 2
                                          + (_node_xy(self.g, n)[1] - o.y) ** 2))
            for cand in nodes[:30]:
                if cand == src:
                    continue
                r = _route(self.g, cand, self.goal)
                if r is not None:
                    chosen = cand
                    self._ev(now, f"route fallback: nearest reachable node {cand}")
                    break
        if r is None:
            self._fail(now, "no_route_from_any")
            return False
        self.route = r
        self.cur_node = chosen
        from .waypoints import path_to_waypoints
        wps = path_to_waypoints(self.g, r, self.cfg.mission.waypoint_tol_m)
        self.plans.publish(wps, Mode.FOLLOW, reason)
        self._ev(now, f"route from {chosen} ({len(wps)} waypoints): {reason}")
        return True

    def start(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        self.t0 = now
        self.hb.beat(now)
        if self.cfg.mission.approach_left_m > 0:
            target = (0.0, -float(self.cfg.mission.approach_left_m))
            self.plans.publish([], Mode.APPROACH, "approach", goal_xy=target)
            self.state = State.APPROACH
            self._ev(now, f"approach: strafe to {target} @ {self.cfg.mission.approach_speed_mps} m/s, yaw held")
        else:
            self.state = State.NAVIGATE
            self._publish_route(self.start_node, "initial", now)

    def _fail(self, now: float, why: str) -> None:
        self.state, self.reason = State.FAILED, why
        self.plans.publish([], Mode.HOVER, f"failed:{why}")
        self._ev(now, f"FAILED {why}")

    def tick(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        self.hb.beat(now)
        if self.t0 is None:
            self.t0 = now
        if self.done:
            return
        if now - self.t0 > self.cfg.mission.mission_timeout_s:
            self._fail(now, "timeout"); return

        if self._last_status_log is None or (now - self._last_status_log) > 5.0:
            self._last_status_log = now
            o = self.odom.state()
            self._ev(now, f"status state={self.state.value} pos=({o.x:.1f},{o.y:.1f}) "
                          f"yaw={math.degrees(o.yaw):.0f}° no_fix={self.no_fix} cur_node={self.cur_node}")

        self._apply_vlm(now)

        fix, _ = self.fixes.take_if_newer(self.last_fix_id)
        if fix is not None:
            self.last_fix_id = fix.frame_id
            self._on_fix(fix, now)

        if self.state is State.APPROACH:
            o = self.odom.state()
            if abs(o.y) >= (self.cfg.mission.approach_left_m - 1.0):
                self._ev(now, f"approach complete: odom.east={o.y:.2f} "
                              f"(target <= -{self.cfg.mission.approach_left_m - 1.0:.1f})")
                self.state = State.NAVIGATE
                self._publish_route(self.start_node, "approach_done", now)
        elif self.state is State.NAVIGATE:
            cur, _ = self.fixes.get()
            node = cur.node if (cur is not None and cur.status == "fix") else None
            xy = cur.xy if cur is not None else (self.odom.state().x, self.odom.state().y)
            verdict = self.arrival.update(node, xy)
            if verdict == "ask_vlm":
                self._begin_verify(now)
        elif self.state is State.VERIFY:
            if now - self._verify_t > self.cfg.control.hb_timeout_s * 6.0:
                ans = self.vlm.fallback_verify(self._pending_depth) if self._pending_depth is not None else "YES"
                self._finish_verify(now, str(ans).upper().startswith("YES"), "timeout-rule")
        elif self.state is State.LOST_SWEEP:
            cur, _ = self.fixes.get()
            lost = cur is None or cur.status == "lost" or self.no_fix >= self.cfg.loc.lost_after_frames
            action = self.recovery.update(now, lost, self.odom.state().yaw)
            if action.kind == "abort":
                self._fail(now, "lost_recovery_abort")
            elif action.kind == "hover":
                self.plans.publish([], Mode.HOVER, "lost_reacquire")
            elif action.kind == "scan":
                self.plans.publish([], Mode.SWEEP, "lost")

    def _on_fix(self, fix: LocFix, now: float) -> None:
        if fix.status == "fix" and fix.node is not None:
            self.no_fix = 0
            self.cur_node = fix.node
            self._fix_count += 1
            if self.first_fix_t is None:
                self.first_fix_t = now
                self._ev(now, f"first fix @ node {fix.node} after {now - (self.t0 or now):.1f}s")
            if self._fix_count <= 5 or (self._fix_count % 10 == 0):
                self._ev(now, f"fix#{self._fix_count} node={fix.node} "
                              f"@({fix.xy[0]:.1f},{fix.xy[1]:.1f}) sigma={fix.sigma_m:.1f}")
            if self.state is not State.APPROACH:
                gx, gy = _node_xy(self.g, fix.node)
                self.odom.reanchor(gx, gy, gain=0.3)
            if self.state is State.LOST_SWEEP:
                self.state = State.NAVIGATE
                self._publish_route(fix.node, "reacquired", now)
        else:
            self.no_fix += 1
            if self.state is State.APPROACH:
                return
            if self._in_grace(now):
                return
            if self.state is State.NAVIGATE and (fix.status == "lost" or self.no_fix >= self.cfg.loc.lost_after_frames):
                self.state = State.LOST_SWEEP
                self.plans.publish([], Mode.SWEEP, "lost")
                self._ev(now, f"LOST -> sweep (no_fix={self.no_fix})")

    def _begin_verify(self, now: float) -> None:
        frame, _ = self.frames.get()
        if frame is None:
            return
        self.plans.publish([], Mode.HOVER, "verifying")
        self.state = State.VERIFY
        self._verify_t = now
        self._pending_depth = frame.depth
        self._pending_vlm = self.vlm.submit("arrival", {"rgb": frame.rgb, "depth": frame.depth}, key="arrival")
        self._ev(now, f"verify requested (d={self._dist_goal():.1f} m)")

    def _dist_goal(self) -> float:
        try:
            return float(nx.shortest_path_length(self.g, self.cur_node, self.goal, weight="weight"))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return float("inf")

    def _apply_vlm(self, now: float) -> None:
        for r in self.vlm.poll():
            if self.state is State.VERIFY and self._pending_vlm is not None and r.req_id == self._pending_vlm:
                self._finish_verify(now, str(r.answer).upper().startswith("YES"), f"{r.backend} {r.latency_s:.2f}s")

    def _finish_verify(self, now: float, yes: bool, how: str) -> None:
        self.verify_log.append({"t": now, "answer": "YES" if yes else "NO", "how": how})
        verdict = self.arrival.vlm_answer(yes)
        self._pending_vlm = None
        self._pending_depth = None
        if verdict == "arrived":
            self.state, self.reason = State.ARRIVED, "arrived"
            self.plans.publish([], Mode.HOVER, "arrived")
            self._ev(now, f"ARRIVED ({how})")
        else:
            self.state = State.NAVIGATE
            self._ev(now, f"verify NO ({how}); resume")

    async def run(self, stop: asyncio.Event) -> None:
        period = 1.0 / self.cfg.mission.fsm_hz
        while not stop.is_set() and not self.done:
            try:
                self.tick()
            except Exception:
                log.exception("FSM tick failed")
                raise
            await asyncio.sleep(period)