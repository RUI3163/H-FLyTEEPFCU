"""Asynchronous M4 runtime. Three cooperating asyncio tasks, none of which awaits another's work:

  ControlLoop       ~20 Hz. Reads ONLY snapshots (PlanBuffer.latest(), Shared, Heartbeat). Sends fire-and-forget
                    velocity commands (sim.velocity_nowait). Never awaits the VLM, the localiser or a sim future.
  PerceptionWorker  ~4 Hz. Fetches the latest frame (stale frames are never queued), computes the forward clearance,
                    embeds and localises. Blocking calls run in worker threads.
  MissionManager    Single writer of plans. Owns the graph. Replans, runs the arrival check, asks the verifier (VLM)
                    while beating the heartbeat, and ends the mission.

GPS-denied: nothing here imports groundtruth. Positions are odometry + the localiser's fix offset, in the MAP frame."""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import networkx as nx
import numpy as np

from .arrival import ArrivalChecker, accept_set
from .config import Config
from .controller_logic import _project, apply_clearance, forward_clearance, pure_pursuit
from .localization import LocResult, Localizer
from .odometry import DeadReckoner
from .plan_buffer import PlanBuffer
from .planner import plan_path
from .waypoints import path_to_waypoints
from .watchdog import Heartbeat, LostRecovery

XY = Tuple[float, float]


class Clock:
    """Wall clock with an optional speed-up (tests with a fake simulator only; a real run uses scale 1)."""
    def __init__(self, scale: float = 1.0):
        self.scale, self._t0 = scale, time.monotonic()

    def now(self) -> float:
        return (time.monotonic() - self._t0) * self.scale

    async def sleep(self, dt: float) -> None:
        await asyncio.sleep(max(0.0, dt) / self.scale)

    def real(self, dt: float) -> float:
        return dt / self.scale


class EventLog:
    """Structured JSONL log (one object per line)."""
    def __init__(self, path: Optional[str], clock: Clock):
        self._f = open(path, "w") if path else None
        self._clock = clock

    def write(self, kind: str, **kw: Any) -> None:
        if self._f:
            self._f.write(json.dumps({"t": round(self._clock.now(), 3), "kind": kind, **kw}, default=float) + "\n")
            self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()


class Verifier(Protocol):
    async def verify(self, rgb: np.ndarray, node_id: int, plan_id: int) -> bool: ...


class DeadReckonedAltitude:
    """Open-loop vertical hold from its OWN commanded v_down (no ground truth, no barometer). `est0_m` is the altitude
    believed at the start; with est0 == target the command is 0 (the sim's velocity controller holds height)."""
    def __init__(self, est0_m: float, target_m: float, gain: float = 0.7, max_vz: float = 2.0):
        self.est, self.target, self.gain, self.max_vz = est0_m, target_m, gain, max_vz

    def command(self, dt: float) -> float:
        vd = max(-self.max_vz, min(self.max_vz, -self.gain * (self.target - self.est)))
        self.est += -vd * dt
        return vd


@dataclass
class Shared:
    odo: DeadReckoner
    offset: XY = (0.0, 0.0)
    lost: bool = False
    clearance_m: float = float("inf")
    clearance_t: float = -1e9
    perception_enabled: bool = False
    waiting_vlm: bool = False
    stopping: bool = False
    last_frame: Optional[Tuple[float, np.ndarray]] = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    result: Dict[str, Any] = field(default_factory=dict)

    def position(self) -> XY:
        n, e, _ = self.odo.pose()
        return (n + self.offset[0], e + self.offset[1])


def _put_latest(q: "asyncio.Queue", item: Any) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)


# --------------------------------------------------------------------------------------------- control loop
class ControlLoop:
    def __init__(self, sim, cfg: Config, plan_buf: PlanBuffer, shared: Shared, hb: Heartbeat,
                 recovery: LostRecovery, alt: DeadReckonedAltitude, clock: Clock, log: EventLog):
        self.sim, self.cfg, self.plan_buf, self.sh, self.hb = sim, cfg, plan_buf, shared, hb
        self.recovery, self.alt, self.clock, self.log = recovery, alt, clock, log
        self.ticks = self.hover_vlm = self.hover_other = 0
        self.gaps: List[float] = []
        self.hover_reasons: Dict[str, int] = {}

    async def run(self) -> None:
        c, rc = self.cfg.control, self.cfg.runtime
        period = 1.0 / c.hz
        seg, last_plan, t_last = 0, -1, self.clock.now()
        next_t, t_log = t_last, t_last
        while not self.sh.done.is_set():
            t = self.clock.now()
            dt = max(t - t_last, 1e-3)
            if self.ticks:
                self.gaps.append(t - t_last)
            t_last = t
            plan = self.plan_buf.latest()                           # immutable snapshot: never blocks
            if plan.plan_id != last_plan:
                seg, last_plan = 0, plan.plan_id
            pos = self.sh.position()
            yaw = self.sh.odo.pose()[2]
            action = self.recovery.update(t, self.sh.lost, yaw)
            vn = ve = yaw_rate = 0.0
            reason = ""
            if self.sh.stopping:
                reason = "stopping"
            elif not self.hb.alive(t):
                reason = "heartbeat"
            elif self.sh.waiting_vlm:
                reason = "vlm_wait"
            elif action.kind == "abort":
                reason = "abort"
            elif action.kind == "hover":
                reason = "reacquire"
            elif action.kind == "scan":
                reason, yaw_rate = "scan", action.yaw_rate
            elif not plan.waypoints:
                reason = "no_plan"
            elif t - self.sh.clearance_t > rc.clearance_stale_s:
                reason = "clearance_stale"
            else:
                pp = pure_pursuit(pos, plan.waypoints, c, seg)
                seg = pp.seg
                vn, ve = pp.vn, pp.ve
                if pp.done:
                    reason = "path_end"
                else:
                    vn, ve, s = apply_clearance(vn, ve, yaw, self.sh.clearance_m, c)
                    if s < 1.0 and math.hypot(vn, ve) < 0.05:
                        reason = "clearance"
            self.ticks += 1
            if reason:
                self.hover_reasons[reason] = self.hover_reasons.get(reason, 0) + 1
                if reason == "vlm_wait":
                    self.hover_vlm += 1
                else:
                    self.hover_other += 1
            vd = self.alt.command(dt)
            await self.sim.velocity_nowait(vn, ve, vd, c.cmd_duration_s, yaw_rate)     # fire-and-forget
            self.sh.odo.update(vn, ve, dt)                           # dead reckoning from the commanded velocity
            if t - t_log >= 1.0:
                t_log = t
                self.log.write("control", pos=pos, plan_id=plan.plan_id, vn=vn, ve=ve, hover=reason,
                               offset=self.sh.offset, lost=self.sh.lost, clearance=self.sh.clearance_m)
            next_t += period
            if next_t < self.clock.now() - period:                  # fell behind: resync instead of bursting
                next_t = self.clock.now()
            await self.clock.sleep(next_t - self.clock.now())

    def stats(self) -> Dict[str, Any]:
        mean = float(np.mean(self.gaps)) if self.gaps else 0.0
        return {"ticks": self.ticks, "loop_hz": round(1.0 / mean, 2) if mean > 0 else 0.0,
                "max_command_gap_s": round(float(max(self.gaps)), 4) if self.gaps else 0.0,
                "hover_share_vlm_wait": self.hover_vlm / max(self.ticks, 1),
                "hover_share_other": self.hover_other / max(self.ticks, 1), "hover_reasons": dict(self.hover_reasons)}


# ----------------------------------------------------------------------------------------- perception worker
class PerceptionWorker:
    def __init__(self, sim, cfg: Config, loc: Localizer, embed_fn: Callable[[np.ndarray], np.ndarray],
                 shared: Shared, events: "asyncio.Queue", clock: Clock, log: EventLog):
        self.sim, self.cfg, self.loc, self.embed_fn = sim, cfg, loc, embed_fn
        self.sh, self.events, self.clock, self.log = shared, events, clock, log
        self.frames = 0
        self.lat_ms: List[float] = []

    async def run(self) -> None:
        period = 1.0 / self.cfg.runtime.perception_hz
        while not self.sh.done.is_set():
            t0 = self.clock.now()
            if not self.sh.perception_enabled:
                self.loc.advance(self.sh.odo.pose()[:2])             # keep distance bookkeeping, drop votes
                await self.clock.sleep(0.05)
                continue
            o0 = self.sh.odo.pose()
            rgb, depth = await asyncio.to_thread(self.sim.get_frame, True)       # blocking call -> worker thread
            o1 = self.sh.odo.pose()
            odo_xy = ((o0[0] + o1[0]) / 2.0, (o0[1] + o1[1]) / 2.0)             # frame time ~ middle of the request
            now = self.clock.now()
            self.sh.clearance_m, self.sh.clearance_t = forward_clearance(depth, self.cfg.control), now
            self.sh.last_frame = (now, rgb)
            emb = await asyncio.to_thread(self.embed_fn, rgb)
            res: LocResult = self.loc.step(emb, odo_xy)
            self.sh.lost = res.lost
            if res.fix is not None:
                self.sh.offset = (float(self.loc.offset[0]), float(self.loc.offset[1]))
            self.frames += 1
            self.lat_ms.append((self.clock.now() - t0) * 1000.0 / self.clock.scale)
            self.log.write("perception", frame=self.frames, reason=res.reason,
                           fix=None if res.fix is None else res.fix.node_id, n_gated=res.n_gated,
                           spread=res.spread_m, lost=res.lost, clearance=self.sh.clearance_m)
            _put_latest(self.events, res)                            # latest only: the manager never sees stale frames
            await self.clock.sleep(period - (self.clock.now() - t0))


# ------------------------------------------------------------------------------------------ mission manager
class MissionManager:
    def __init__(self, g: nx.Graph, cfg: Config, plan_buf: PlanBuffer, shared: Shared, events: "asyncio.Queue",
                 goal_nodes: Sequence[int], verifier: Verifier, hb: Heartbeat, recovery: LostRecovery, clock: Clock,
                 spacing_m: float, log: EventLog):
        self.g, self.cfg, self.plan_buf, self.sh, self.events = g, cfg, plan_buf, shared, events
        self.goals, self.verifier, self.hb, self.clock, self.log = list(goal_nodes), verifier, hb, clock, log
        self.recovery, self.spacing = recovery, spacing_m
        self.arrival = ArrivalChecker(accept_set(g, self.goals), (0.0, 0.0), cfg.arrival)
        self.n_plans = self.n_fixes = self.n_vlm = 0
        self.vlm_latencies: List[float] = []
        self._xy = np.array([[float(g.nodes[n]["odo"][0]), float(g.nodes[n]["odo"][1])] for n in g.nodes])
        self._ids = list(g.nodes)

    def nearest_node(self, pos: XY) -> int:
        return self._ids[int(np.argmin(np.linalg.norm(self._xy - np.array(pos), axis=1)))]

    def _off_plan(self, pos: XY) -> bool:
        w = self.plan_buf.latest().waypoints
        if len(w) < 2:
            return True
        d = min(_project(pos, w[i], w[i + 1])[1] for i in range(len(w) - 1))
        return d > self.cfg.runtime.replan_dist_factor * self.spacing

    def plan_from(self, start: int) -> bool:
        r = plan_path(self.g, start, self.goals)
        if r is None:
            self.log.write("plan_failed", start=start)
            return False
        path, cost = r
        wps = path_to_waypoints(self.g, path, self.cfg.mission.waypoint_tol_m)
        pid = self.plan_buf.publish(wps, goal_xy=wps[-1])
        self.arrival.goal_xy = wps[-1]
        self.n_plans += 1
        self.log.write("plan", plan_id=pid, start=start, goal=path[-1], cost_m=round(cost, 1), n_waypoints=len(wps))
        return True

    async def _verify_with_beats(self, rgb, node_id: int, plan_id: int) -> bool:
        """Await the verifier while keeping the heartbeat alive; a timeout counts as NO."""
        task = asyncio.ensure_future(self.verifier.verify(rgb, node_id, plan_id))
        t0 = self.clock.now()
        try:
            while not task.done():
                self.hb.beat(self.clock.now())
                if self.clock.now() - t0 > self.cfg.runtime.vlm_timeout_s:
                    self.log.write("vlm_timeout")
                    return False
                await asyncio.wait({task}, timeout=self.clock.real(0.1))
            return bool(task.result())
        finally:
            if not task.done():
                task.cancel()

    async def run(self) -> None:
        t_start = self.clock.now()
        while not self.sh.done.is_set():
            self.hb.beat(self.clock.now())
            if self.clock.now() - t_start > self.cfg.runtime.mission_timeout_s:
                self._finish("timeout")
                return
            if self.recovery.mode == "abort":
                self._finish("aborted")
                return
            try:
                res: LocResult = await asyncio.wait_for(self.events.get(), timeout=self.clock.real(0.1))
            except asyncio.TimeoutError:
                continue
            pos = self.sh.position()
            if res.fix is not None:
                self.n_fixes += 1
                if self._off_plan(pos):
                    self.plan_from(res.fix.node_id)
            status = self.arrival.update(None if res.fix is None else res.fix.node_id, pos)
            if status == "ask_vlm" and res.fix is not None and self.sh.last_frame is not None:
                self.sh.waiting_vlm = True
                self.n_vlm += 1
                t0 = self.clock.now()
                yes = await self._verify_with_beats(self.sh.last_frame[1], res.fix.node_id,
                                                    self.plan_buf.latest().plan_id)
                self.sh.waiting_vlm = False
                lat = self.clock.now() - t0
                self.vlm_latencies.append(lat)
                self.log.write("vlm", answer=yes, latency_s=round(lat, 3), node=res.fix.node_id)
                if self.arrival.vlm_answer(yes) == "arrived":
                    self._finish("arrived")
                    return

    def _finish(self, outcome: str) -> None:
        self.sh.stopping = True
        self.sh.result.update({"outcome": outcome, "t_end": self.clock.now(), "pos_est": self.sh.position(),
                               "n_plans": self.n_plans, "n_fixes": self.n_fixes, "n_vlm_calls": self.n_vlm,
                               "vlm_vetoes": self.arrival.vetoes, "vlm_latencies_s": list(self.vlm_latencies)})
        self.log.write("mission_end", **self.sh.result)
        self.sh.done.set()


# -------------------------------------------------------------------------------------------- helpers/runner
async def open_loop_move(sim, odo: DeadReckoner, alt: DeadReckonedAltitude, clock: Clock, cfg: Config,
                         vn: float, ve: float, distance_m: float) -> None:
    """Scenario-prior move (e.g. the sidestep onto the road): COMMANDED velocity for distance/speed seconds, odometry
    integrates the command. No ground truth, no perception."""
    c = cfg.control
    secs = distance_m / max(math.hypot(vn, ve), 1e-6)
    period, t_last = 1.0 / c.hz, clock.now()
    t_end, next_t = t_last + secs, t_last
    while clock.now() < t_end:
        t = clock.now(); dt = max(t - t_last, 1e-3); t_last = t
        await sim.velocity_nowait(vn, ve, alt.command(dt), c.cmd_duration_s, 0.0)
        odo.update(vn, ve, dt)
        next_t += period
        await clock.sleep(next_t - clock.now())


async def run_flight(sim, cfg: Config, g: nx.Graph, loc: Localizer, embed_fn, goals: Sequence[int],
                     verifier: Verifier, odo: DeadReckoner, alt: DeadReckonedAltitude, spacing_m: float,
                     clock: Optional[Clock] = None, log_path: Optional[str] = None,
                     recovery: Optional[LostRecovery] = None) -> Dict[str, Any]:
    """Run perception + manager + control until arrival / timeout / abort. Assumes the drone is airborne, over the road,
    with `odo` already holding the approach displacement."""
    clock = clock or Clock(cfg.runtime.time_scale)
    log = EventLog(log_path, clock)
    sh = Shared(odo)
    plan_buf, events = PlanBuffer(), asyncio.Queue(maxsize=1)
    hb = Heartbeat(cfg.control.hb_timeout_s, clock.now())
    recovery = recovery or LostRecovery(cfg.recovery)
    mgr = MissionManager(g, cfg, plan_buf, sh, events, goals, verifier, hb, recovery, clock, spacing_m, log)
    ctl = ControlLoop(sim, cfg, plan_buf, sh, hb, recovery, alt, clock, log)
    per = PerceptionWorker(sim, cfg, loc, embed_fn, sh, events, clock, log)
    mgr.plan_from(mgr.nearest_node(sh.position()))                  # initial plan from the odometry-predicted position
    sh.perception_enabled = True
    tasks = [asyncio.create_task(x.run()) for x in (ctl, per, mgr)]
    try:
        await sh.done.wait()
    finally:
        sh.done.set()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for _ in range(3):                                          # zero command so the drone settles
            await sim.velocity_nowait(0.0, 0.0, 0.0, 0.5, 0.0)
            await clock.sleep(0.05)
        log.close()
    out = dict(sh.result)
    out.update(ctl.stats())
    out["perception_frames"] = per.frames
    out["perception_latency_ms_p50"] = float(np.percentile(per.lat_ms, 50)) if per.lat_ms else None
    return out
