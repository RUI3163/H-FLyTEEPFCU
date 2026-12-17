import asyncio
import math

import networkx as nx
import numpy as np

from tests.fakes import FakeSim
from vlnav.config import Config, OdomCfg
from vlnav.features import l2_normalize
from vlnav.localization import Localizer
from vlnav.odometry import DeadReckoner
from vlnav.plan_buffer import PlanBuffer
from vlnav.runtime import Clock, ControlLoop, DeadReckonedAltitude, EventLog, Shared, open_loop_move, run_flight
from vlnav.watchdog import Heartbeat, LostRecovery

SCALE, SP = 10.0, 5.0
XS = np.arange(0, 101, SP)


def _cfg(**rt):
    c = Config()
    c.runtime.time_scale = SCALE
    for k, v in rt.items():
        setattr(c.runtime, k, v)
    return c


def _setup(cfg, obstacle_n=None):
    rng = np.random.default_rng(0)
    E = l2_normalize(rng.normal(size=(len(XS), 384)).astype(np.float32))
    g = nx.Graph()
    for i, x in enumerate(XS):
        g.add_node(i, odo=[float(x), 0.0, 0.0], root=0, idx=i)
    for i in range(len(XS) - 1):
        g.add_edge(i, i + 1, kind="seq", weight=SP)
    xy = np.array([[x, 0.0] for x in XS])
    clock = Clock(SCALE)
    odo = DeadReckoner(OdomCfg(scale_sigma=0.0, heading_bias_sigma_deg=0.0), seed=0)
    sim = FakeSim(clock, odo, obstacle_n=obstacle_n)
    loc = Localizer(E, xy, np.zeros(len(XS), int), np.arange(len(XS)), list(range(len(XS))), cfg.loc, SP)
    noise = np.random.default_rng(1)

    def embed(_rgb):        # the "image" is the node nearest the TRUE position (test-only peek) + noise
        k = int(np.argmin(np.abs(XS - sim.n)))
        return l2_normalize(E[k] + 0.1 * noise.normal(size=384).astype(np.float32))

    return g, clock, odo, sim, loc, embed, DeadReckonedAltitude(10.0, 10.0)


class Verifier:
    def __init__(self, answers, latency_s, clock):
        self.answers, self.latency, self.clock, self.calls = list(answers), latency_s, clock, 0

    async def verify(self, rgb, node_id, plan_id):
        self.calls += 1
        await self.clock.sleep(self.latency)
        return self.answers.pop(0) if self.answers else True


def _fly(cfg, ver_args, obstacle_n=None, goal=18, sabotage=None):
    g, clock, odo, sim, loc, embed, alt = _setup(cfg, obstacle_n)

    async def go():
        sim.start()
        ver = Verifier(*ver_args, clock)
        sab = asyncio.create_task(sabotage(clock, loc)) if sabotage else None
        out = await run_flight(sim, cfg, g, loc, embed, [goal], ver, odo, alt, SP, clock)
        if sab:
            sab.cancel()
        await sim.stop()
        return out, ver

    out, ver = asyncio.run(go())
    return out, ver, sim


def test_end_to_end_arrives_within_5m_and_loop_never_blocks():
    out, ver, sim = _fly(_cfg(), ([True], 0.5))
    assert out["outcome"] == "arrived" and ver.calls == 1
    assert abs(sim.n - 90.0) <= 5.0 and abs(sim.e) < 2.0
    assert 12.0 < out["loop_hz"] < 25.0                      # a loop that awaited the 0.2 s commands would run ~5 Hz
    assert out["perception_frames"] >= 10 and out["n_fixes"] >= 3
    assert out["hover_share_vlm_wait"] > 0.0


def test_vlm_veto_then_yes():
    out, ver, sim = _fly(_cfg(), ([False, True], 1.0))
    assert out["outcome"] == "arrived" and out["vlm_vetoes"] == 1 and ver.calls == 2


def test_vlm_timeout_counts_as_no():
    out, ver, sim = _fly(_cfg(vlm_timeout_s=2.0, mission_timeout_s=60.0), ([True] * 50, 100.0))
    assert out["outcome"] == "timeout" and out["n_vlm_calls"] >= 1 and out["vlm_vetoes"] >= 1


def test_clearance_stops_before_obstacle():
    out, ver, sim = _fly(_cfg(mission_timeout_s=60.0), ([True], 0.1), obstacle_n=60.0)
    assert out["outcome"] == "timeout" and sim.n < 56.0
    assert out["hover_reasons"].get("clearance", 0) > 0


def test_heartbeat_watchdog_hovers():
    cfg = _cfg()
    g, clock, odo, sim, loc, embed, alt = _setup(cfg)

    async def go():
        sim.start()
        sh, pb = Shared(odo), PlanBuffer()
        pb.publish([(0.0, 0.0), (100.0, 0.0)])
        sh.clearance_t = 1e12
        hb = Heartbeat(cfg.control.hb_timeout_s, clock.now())
        ctl = ControlLoop(sim, cfg, pb, sh, hb, LostRecovery(cfg.recovery), alt, clock, EventLog(None, clock))
        task = asyncio.create_task(ctl.run())
        t0 = clock.now()
        while clock.now() - t0 < 3.0:
            hb.beat(clock.now()); await clock.sleep(0.1)
        n_alive = sim.n
        await clock.sleep(3.0)
        n_a = sim.n
        await clock.sleep(2.0)
        n_b = sim.n
        sh.done.set(); await asyncio.gather(task, return_exceptions=True); await sim.stop()
        return n_alive, n_a, n_b, ctl.stats()

    n_alive, n_a, n_b, st = asyncio.run(go())
    assert n_alive > 3.0 and abs(n_b - n_a) < 0.3
    assert st["hover_reasons"].get("heartbeat", 0) > 0


def test_lost_localisation_scans_360_then_recovers():
    async def sab(clock, loc):
        await clock.sleep(8.0)
        saved = loc.offset.copy(); loc.offset = np.array([300.0, 0.0])
        await clock.sleep(18.0)
        loc.offset = saved

    out, ver, sim = _fly(_cfg(), ([True], 0.2), sabotage=sab)
    assert out["outcome"] == "arrived" and abs(sim.n - 90.0) <= 6.0
    assert sim.yaw_travel >= 2 * math.pi - 0.6 and out["hover_reasons"].get("scan", 0) > 0


def test_open_loop_approach():
    cfg = _cfg()
    clock = Clock(SCALE)
    odo = DeadReckoner(OdomCfg(scale_sigma=0.0, heading_bias_sigma_deg=0.0), seed=0)
    sim = FakeSim(clock, odo, true_scale=1.0)

    async def go():
        sim.start()
        await open_loop_move(sim, odo, DeadReckonedAltitude(10.0, 10.0), clock, cfg, 0.0,
                             -cfg.mission.approach_speed_mps, cfg.mission.approach_left_m)
        await clock.sleep(1.5)
        await sim.stop()

    asyncio.run(go())
    assert abs(odo.pose()[1] + 23.5) < 0.6 and abs(sim.e + 23.5) < 1.5 and abs(sim.n) < 0.5
