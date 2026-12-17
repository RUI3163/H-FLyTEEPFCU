"""20 Hz control loop. Pure, synchronous, never awaits. Reads PlanBuffer snapshot + odometry + latest depth;
writes a world-NED VelocityCmd into a LatestSlot. A separate SimIO task talks to the simulator."""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import Config
from .controller_logic import PPResult, apply_clearance, forward_clearance, pure_pursuit
from .odometry import DeadReckoner
from .plan_buffer import Heartbeat, LatestSlot, Mode, PlanBuffer
from .types import Frame


@dataclass(frozen=True)
class VelocityCmd:
    vn: float = 0.0
    ve: float = 0.0
    vd: float = 0.0        # IGNORED by ProjectAirSimAdapter (altitude held via velocity_z)
    yaw_rate: float = 0.0


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class ControlLoop:
    def __init__(self, cfg: Config, plans: PlanBuffer, odom: DeadReckoner,
                 frame_slot: LatestSlot, cmd_slot: LatestSlot, hb: Heartbeat,
                 clock=time.monotonic) -> None:
        self.cfg, self.plans, self.odom = cfg, plans, odom
        self.frames, self.cmds, self.hb, self.clock = frame_slot, cmd_slot, hb, clock
        self.ctrl = cfg.control
        self._seg_hint = 0
        self._plan_id = -1
        self.tick_dts: list[float] = []
        self.hover_ticks = 0
        self.ticks = 0
        self.last_reason = "init"

    def step(self, now: Optional[float] = None) -> tuple[VelocityCmd, str]:
        now = self.clock() if now is None else now
        o = self.odom.state()

        if self.hb.age(now) > self.ctrl.hb_timeout_s:
            return VelocityCmd(0.0, 0.0, 0.0, 0.0), "watchdog:mission_heartbeat"

        plan = self.plans.snapshot()
        if plan.plan_id != self._plan_id:
            self._plan_id = plan.plan_id
            self._seg_hint = 0

        # ---- APPROACH mode: strafe to goal_xy, keep yaw (yaw_rate=0). Handles pure-west strafe naturally.
        if plan.mode is Mode.APPROACH:
            if plan.goal_xy is None:
                return VelocityCmd(0.0, 0.0, 0.0, 0.0), "approach:no_target"
            dx = plan.goal_xy[0] - o.x
            dy = plan.goal_xy[1] - o.y
            dist = math.hypot(dx, dy)
            if dist < self.ctrl.arrive_tol_m:
                return VelocityCmd(0.0, 0.0, 0.0, 0.0), "approach:arrived"
            speed = min(self.cfg.mission.approach_speed_mps,
                        max(self.ctrl.min_speed_mps, 0.6 * dist))
            return VelocityCmd((dx / dist) * speed, (dy / dist) * speed, 0.0, 0.0), "approach"

        if plan.mode is Mode.HOVER or not plan.waypoints:
            return VelocityCmd(0.0, 0.0, 0.0, 0.0), f"hover:{plan.reason or plan.mode.value}"

        if plan.mode is Mode.SWEEP:
            return VelocityCmd(0.0, 0.0, 0.0, self.cfg.recovery.scan_rate_rad_s), "sweep"

        # ---- FOLLOW mode: pure pursuit + clearance.
        k_yaw = getattr(self.ctrl, "k_yaw", 1.5)
        yaw_rate_max = getattr(self.ctrl, "yaw_rate_max", math.radians(45))
        turn_in_place_rad = getattr(self.ctrl, "turn_in_place_rad", math.radians(60))
        depth_stale_s = getattr(self.ctrl, "depth_stale_s", 0.5)

        pp: PPResult = pure_pursuit((o.x, o.y), plan.waypoints, self.ctrl, self._seg_hint)
        self._seg_hint = pp.seg
        if pp.done:
            return VelocityCmd(0.0, 0.0, 0.0, 0.0), "end_of_path"

        yaw_ref = math.atan2(pp.ve, pp.vn)
        yaw_err = _wrap(yaw_ref - o.yaw)
        yaw_rate = float(np.clip(k_yaw * yaw_err, -yaw_rate_max, yaw_rate_max))

        if abs(yaw_err) > turn_in_place_rad:
            vn, ve, reason = 0.0, 0.0, "turn_in_place"
        else:
            s = math.cos(yaw_err)
            vn, ve, reason = pp.vn * s, pp.ve * s, "follow"
            frame, _ = self.frames.get()
            if frame is None or (now - frame.t) > depth_stale_s:
                vn, ve, reason = vn * 0.5, ve * 0.5, "follow:depth_stale"
            else:
                clr = forward_clearance(frame.depth, self.ctrl)
                vn, ve, scale = apply_clearance(vn, ve, o.yaw, clr, self.ctrl)
                if scale == 0.0:
                    reason = "blocked:clearance"
                elif scale < 1.0:
                    reason = "follow:clearance"

        return VelocityCmd(vn, ve, 0.0, yaw_rate), reason

    async def run(self, stop: asyncio.Event) -> None:
        period = 1.0 / self.ctrl.hz
        next_t = self.clock()
        last_t = next_t
        while not stop.is_set():
            now = self.clock()
            try:
                cmd, self.last_reason = self.step(now)
                self.cmds.put(cmd)
            except Exception:
                import logging
                logging.getLogger(__name__).exception("control loop step failed")
                raise
            self.ticks += 1
            self.hover_ticks += int(cmd.vn == 0 and cmd.ve == 0 and cmd.yaw_rate == 0)
            self.tick_dts.append(now - last_t)
            last_t = now
            next_t += period
            await asyncio.sleep(max(0.0, next_t - self.clock()))
            if self.clock() - next_t > 5 * period:
                next_t = self.clock()