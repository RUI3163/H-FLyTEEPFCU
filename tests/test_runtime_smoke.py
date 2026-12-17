import asyncio
import math
import time

import networkx as nx
import numpy as np
import pytest

from vlnav.config import Config
from vlnav.mission_fsm import MissionFSM, RuleVLM, State
from vlnav.plan_buffer import Heartbeat, LatestSlot, Mode, PlanBuffer
from vlnav.odometry import DeadReckoning, OdomNoise
from vlnav.runtime import RuntimeConfig, run_mission
from vlnav.types import Frame, LocFix


def _road_graph(n=22, spacing=5.5, goal=20):
    g = nx.Graph()
    for i in range(n):
        g.add_node(i, odo=[i * spacing, 0.0, 0.0], label="road")
    for i in range(n - 1):
        g.add_edge(i, i + 1, length=spacing, kind="seq", weight=spacing)
    g.nodes[goal]["label"] = "road intersection"
    return g


class MockSimAdapter:
    """Kinematic unicycle on a straight road. Implements the full SimAdapter protocol."""
    def __init__(self, x0=0.0, y0=0.0, yaw0=0.0, alt0=0.0):
        self.x, self.y, self.alt, self.yaw = x0, y0, alt0, yaw0
        self._last_t = time.monotonic()
        self._fid = 0
        self._last_cmd = (0.0, 0.0, 0.0, 0.0)
        self._gyro_z = 0.0

    def _adv(self):
        now = time.monotonic()
        dt = max(0.0, min(now - self._last_t, 0.1))
        self._last_t = now
        vn, ve, vd, yr = self._last_cmd
        self.x += vn * dt
        self.y += ve * dt
        self.alt = max(0.0, self.alt - vd * dt)     # vd positive = down
        self.yaw = (self.yaw + yr * dt + math.pi) % (2 * math.pi) - math.pi
        self._gyro_z = yr

    async def send_velocity(self, vn, ve, vd, yaw_rate):
        self._adv()
        self._last_cmd = (vn, ve, vd, yaw_rate)

    async def send_velocity_blocking(self, vn, ve, vd, yaw_rate):
        # The mock has no socket; blocking and non-blocking are the same operation.
        await self.send_velocity(vn, ve, vd, yaw_rate)

    async def poll_sensors(self):
        return None

    async def frame(self):
        self._adv()
        self._fid += 1
        depth = np.full((48, 64), 200.0, np.float32)
        return Frame(self._fid, time.monotonic(), np.zeros((48, 64, 3), np.uint8), depth)

    def last_alt(self):
        return self.alt

    def last_gyro_z(self):
        return self._gyro_z

    @property
    def true_xy(self):
        return self.x, self.y


class PerfectLocalizer:
    """Uses the mock's TRUE pose — isolates FSM + control from localisation quality."""
    def __init__(self, sim: MockSimAdapter, g: nx.Graph):
        self.sim, self.g = sim, g
        self.xy = {n: (float(g.nodes[n]["odo"][0]), float(g.nodes[n]["odo"][1])) for n in g.nodes}

    def localize(self, frame_id, rgb, odom_xy_yaw):
        x, y = self.sim.true_xy
        node = min(self.xy, key=lambda k: (self.xy[k][0] - x) ** 2 + (self.xy[k][1] - y) ** 2)
        return LocFix(frame_id, node, "fix", (x, y), 3.0, time.monotonic())


def test_fsm_reaches_arrived_on_consecutive_goal_fixes():
    g = _road_graph()
    odom = DeadReckoning(OdomNoise(seed=0), float(g.nodes[0]["odo"][0]), float(g.nodes[0]["odo"][1]), 0.0)
    plans, hb, fixes, frames = PlanBuffer(), Heartbeat(timeout_s=2.0), LatestSlot(), LatestSlot()
    frames.put(Frame(1, time.monotonic(), np.zeros((4, 4, 3), np.uint8), np.full((48, 64), 200.0, np.float32)))
    fsm = MissionFSM(g, 0, 20, plans, hb, fixes, frames, odom, RuleVLM(), Config())
    fsm.start(0.0)
    for i, node in enumerate([20, 20, 20], start=1):
        xy = (float(g.nodes[20]["odo"][0]), float(g.nodes[20]["odo"][1]))
        fixes.put(LocFix(i, node, "fix", xy, 3.0, 0.0))
        fsm.tick(0.1 * i)
    assert fsm.state is State.VERIFY or fsm.state is State.ARRIVED
    fsm.tick(0.5)
    assert fsm.state is State.ARRIVED and plans.snapshot().mode is Mode.HOVER


def test_fsm_lost_triggers_sweep_and_reacquires():
    g = _road_graph()
    odom = DeadReckoning(OdomNoise(seed=0), 0.0, 0.0, 0.0)
    plans, hb, fixes, frames = PlanBuffer(), Heartbeat(timeout_s=2.0), LatestSlot(), LatestSlot()
    frames.put(Frame(1, time.monotonic(), np.zeros((4, 4, 3), np.uint8), np.full((48, 64), 200.0, np.float32)))
    fsm = MissionFSM(g, 0, 20, plans, hb, fixes, frames, odom, RuleVLM(), Config())
    fsm.start(0.0)
    for i in range(1, 10):
        fixes.put(LocFix(i, None, "lost", (0.0, 0.0), 3.0, 0.0))
        fsm.tick(0.1 * i)
    assert fsm.state is State.LOST_SWEEP and plans.snapshot().mode is Mode.SWEEP
    fixes.put(LocFix(20, 5, "fix", (27.5, 0.0), 3.0, 0.0))
    fsm.tick(2.0)
    assert fsm.state is State.NAVIGATE


def test_runtime_mock_e2e_success():
    g = _road_graph()
    sim = MockSimAdapter(0.0, 0.0, 0.0, 0.0)
    localizer = PerfectLocalizer(sim, g)
    cfg = Config()
    cfg.control.cruise_mps = 20.0
    cfg.control.lookahead_m = 8.0
    cfg.control.turn_in_place_rad = math.radians(90)
    result = asyncio.run(run_mission(sim, g, 0, 20, localizer, cfg, timeout_s=40.0,
                                     rt=RuntimeConfig(frame_hz=10.0, imu_hz=50.0, fsm_hz=10.0)))
    assert result.success, (result.state, result.reason, result.events[-10:])
    assert result.control_hz > 15