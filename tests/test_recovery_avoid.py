"""Week 12: the two recovery actions (creep / scan), no advance on an unconfirmed landmark, the shared obstacle avoidance."""
import math

import numpy as np
import pytest
from vlnav.avoid import AvoidCfg, Avoider, clearances, scale
from vlnav.instruction import decompose_rules, parse_constraints
from vlnav.mission_exec import ExecCfg, MissionExecutor

TEXT = ("Take off and turn left onto the road. Follow it for about 40 metres. You will pass a red car in a front yard on your left. "
        "Just after it, there is a red car parked beside the road on your right. Stop next to it.")


class Stub:
    """Scripted stand-in for the colour tracker: the state is set by the test."""
    def __init__(self):
        self.state, self.passed, self.last_blob = "searching", False, None

    def update(self, blobs, in_window=True, exclude=(), dist_m=0.0):
        return self.state


def fly(ex, steps, hook=None, dt=0.1):
    """Kinematic stand-in for the flight loop: forward speed adds distance, the commanded yaw rate turns the drone."""
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    for k in range(steps):
        a = ex.command(yaw, dist, t)
        if a.kind == "forward":
            dist += a.speed * dt
        if a.kind in ("turn", "forward", "hover"):
            yaw += a.yaw_rate * dt
        t += dt
        if hook:
            hook(ex, k, t, dist, yaw)
        ex.on_frame([], dist, t, yaw)
        if ex.finished:
            break
    return dist, t


def make(**kw):
    kw.setdefault("open_last_leg", False)                   # the recovery tests exercise the closed window; the open last leg has its own tests
    ex = MissionExecutor(decompose_rules(TEXT), ExecCfg(**kw), vlm_real=True)
    return ex


def kinds(ex):
    return [e["kind"] for e in ex.events]


def test_window_exhausted_runs_creep_scan_creep_scan_then_fails_without_advancing():
    ex = make()
    fly(ex, 6000)
    assert ex.finished and not ex.success and ex.failure == "search_exhausted"
    st = ex.rec_stats
    assert st["triggers"] == 1 and st["reasons"] == ["window_exhausted"] and st["creeps"] == 2 and st["scans"] == 2
    assert 9.0 <= st["creep_m"] <= 12.0                                   # two creeps of 5 m
    assert "condition_confirmed" not in kinds(ex)                         # never advanced
    start = next(e for e in ex.events if e["kind"] == "recovery_start")
    assert start["plan"] == ["creep", "scan", "creep", "scan"]
    assert kinds(ex).count("recovery_action") == 4 and next(e for e in ex.events if e["kind"] == "recovery_end")["outcome"] == "exhausted"


def test_recovery_off_gives_up_at_the_window_like_before():
    ex = make(recovery=False)
    fly(ex, 3000)
    assert ex.failure == "search_exhausted" and "recovery_start" not in kinds(ex) and ex.rec_stats["triggers"] == 0


def test_a_landmark_found_during_the_creep_ends_recovery_and_advances_only_after_two_yes():
    ex = make()
    ex.tracker = None
    def hook(ex_, k, t, dist, yaw):
        if ex_._phase == "find" and not isinstance(ex_.tracker, Stub):
            ex_.tracker = Stub()
        if ex_._rec is not None and ex_._rec["seq"][ex_._rec["k"]] == "creep" and ex_.goals[ex_.i]["role"] == "landmark":
            ex_.tracker.state = "approaching"                              # the car comes into view while creeping
            if len(ex_.answers) < 2 and ex_._query_out_t is None and t > 0:
                ex_.on_vlm(True, "test", t)
    fly(ex, 2000, hook)
    assert ex.rec_stats["recovered"] >= 1
    ends = [e for e in ex.events if e["kind"] == "recovery_end"]
    assert ends and ends[0]["outcome"] == "confirmed"
    conf = [e for e in ex.events if e["kind"] == "condition_confirmed"]
    assert conf and conf[0]["role"] == "landmark" and conf[0]["vlm_yes"] >= 2


def test_a_landmark_that_leaves_the_view_unconfirmed_is_not_advanced_on():
    ex = make()
    def hook(ex_, k, t, dist, yaw):
        if ex_._phase == "find" and not isinstance(ex_.tracker, Stub):
            ex_.tracker = Stub()
        if isinstance(ex_.tracker, Stub) and ex_.goals[ex_.i]["role"] == "landmark" and ex_._rec is None and not ex_._rec_used:
            ex_.tracker.state, ex_.tracker.passed = "approaching", True      # seen and passed, but the VLM never answered
    fly(ex, 400, hook)
    assert "landmark_unconfirmed" in kinds(ex) and "recovery_start" in kinds(ex)
    assert ex.goals[ex.i]["role"] == "landmark" and "condition_confirmed" not in kinds(ex) and "landmark_visual_only" not in kinds(ex)
    ex2 = make(recovery=False)
    def hook2(ex_, k, t, dist, yaw):
        if ex_._phase == "find" and not isinstance(ex_.tracker, Stub):
            ex_.tracker = Stub()
        if isinstance(ex_.tracker, Stub) and ex_.goals[ex_.i]["role"] == "landmark":
            ex_.tracker.state, ex_.tracker.passed = "approaching", True
    fly(ex2, 400, hook2)
    assert ex2.finished and ex2.failure == "search_exhausted" and "condition_confirmed" not in kinds(ex2)       # without recovery it stops; it never advances


def test_a_visible_but_unconfirmed_target_starts_with_the_scan():
    ex = make()
    def hook(ex_, k, t, dist, yaw):
        if ex_._phase == "find" and not isinstance(ex_.tracker, Stub):
            ex_.tracker = Stub()
        if isinstance(ex_.tracker, Stub):
            role = ex_.goals[ex_.i]["role"]
            if role == "landmark":
                ex_.tracker.state = "approaching"
                if len(ex_.answers) < 2:
                    ex_.on_vlm(True, "test", t)
            else:
                ex_.tracker.state = "stop"                                 # target cue, VLM silent
    fly(ex, 3000, hook)
    rs = [e for e in ex.events if e["kind"] == "recovery_start"]
    assert rs and rs[0]["reason"] == "verification_timeout" and rs[0]["plan"][0] == "scan"
    assert ex.finished and ex.failure == "verification_failed" and not ex.success


# ------------------------------------------------------------------ obstacle avoidance (goal-aligned angular search)
def depth_obs(obstacles=(), h=120, w=160, far=80.0):
    """Synthetic depth image: each obstacle is (X sideways m, Z forward m, half-width m); X > 0 is to the right of the camera axis."""
    d = np.full((h, w), far, np.float32)
    tan_t = (np.arange(w) + 0.5 - w / 2) / (w / 2)
    for X, Z, hw in obstacles:
        m = (tan_t * Z >= X - hw) & (tan_t * Z <= X + hw)
        d[:, m] = np.minimum(d[:, m], Z * np.sqrt(1 + tan_t[m] ** 2))
    return d


def test_clearance_profile_and_scale():
    cfg = AvoidCfg()
    c = clearances(depth_obs([(0.0, 12.0, 0.5), (-12.0, 20.0, 1.0)]), cfg)
    assert 11.5 <= c["centre"] <= 12.5 and c["left"] < 40 and c["right"] >= 80.0
    assert scale(20, cfg) == 1.0 and scale(5, cfg) == 0.0 and 0.0 < scale(7, cfg) < 1.0
    nan = np.full((120, 160), np.nan, np.float32)
    assert clearances(nan, cfg)["centre"] == float("inf")                  # no hit = free space


def test_free_corridor_passes_unchanged_and_a_tree_beside_the_route_does_nothing():
    av = Avoider(AvoidCfg())
    for obs in ([], [(6.0, 8.0, 1.0)], [(-5.0, 6.0, 1.0)]):                # open air; trees 6 m / 5 m to the side
        c = clearances(depth_obs(obs), AvoidCfg())
        assert av.update(3.0, 0.0, 0.0, c, 0.05) == (3.0, 0.0, "")
    assert av.stats()["sidesteps"] == 0 and av.stats()["slowdowns"] == 0


def test_blocked_commanded_direction_deviates_to_the_nearest_free_heading_and_returns():
    av = Avoider(AvoidCfg())
    c = clearances(depth_obs([(0.0, 8.0, 0.6)]), AvoidCfg())               # a pole straight ahead at 8 m
    vn, ve, ev = av.update(3.0, 0.0, 0.0, c, 0.05)
    assert ev == "deviate_start" and ve != 0.0 and vn > 0.0                # still moving forward, turned aside
    bearing = math.degrees(math.atan2(ve, vn))
    assert 10 <= abs(bearing) <= 40
    vn2, ve2, ev2 = av.update(3.0, 0.0, 0.0, c, 0.05)
    assert ev2 == "" and (vn2, ve2) == pytest.approx((vn, ve))             # hysteresis: same deviation, no flip-flop
    vn3, ve3, ev3 = av.update(3.0, 0.0, 0.0, clearances(depth_obs(), AvoidCfg()), 0.05)
    assert ev3 == "deviate_end" and (vn3, ve3) == (3.0, 0.0)               # clear again: back to the commanded direction


def test_prefers_the_open_road_over_a_tight_gap_beside_the_pole():
    """A pole dead ahead, a hedge/tree wall starting 5.5 m to its right (a ~5 m gap fits the tight corridor but not the comfortable one),
    nothing on the left (the road). The nearest-angle rule slipped into the gap; the drone must go left."""
    cfg = AvoidCfg()
    obs = [(0.0, 9.0, 0.2)] + [(x, 9.0, 0.5) for x in np.arange(5.5, 12.0, 1.0)]
    c = clearances(depth_obs(obs), cfg)
    vn, ve, ev = Avoider(cfg).update(3.0, 0.0, 0.0, c, 0.05)
    assert ev == "deviate_start" and ve < 0.0 and vn > 0.0                 # heading north, left = negative east
    # mirror image: the wall on the left -> the drone goes right
    obs_m = [(0.0, 9.0, 0.2)] + [(-x, 9.0, 0.5) for x in np.arange(5.5, 12.0, 1.0)]
    vn, ve, ev = Avoider(cfg).update(3.0, 0.0, 0.0, clearances(depth_obs(obs_m), cfg), 0.05)
    assert ev == "deviate_start" and ve > 0.0


def test_a_tight_gap_is_still_used_when_there_is_nothing_better():
    cfg = AvoidCfg()
    obs = [(0.0, 9.0, 0.2)] + [(x, 9.0, 0.5) for x in np.arange(5.5, 12.0, 1.0)] + [(-x, 9.0, 0.5) for x in np.arange(3.0, 12.0, 1.0)]
    vn, ve, ev = Avoider(cfg).update(3.0, 0.0, 0.0, clearances(depth_obs(obs), cfg), 0.05)
    assert ev in ("deviate_start", "slowdown", "blocked", "steer_start")   # no crash, no pass-through into the pole
    assert not (ev == "" and ve == 0.0)


def test_deviation_clears_the_object_by_the_corridor_radius():
    cfg = AvoidCfg()
    av = Avoider(cfg)
    pole = np.array([0.0, 14.0])                                           # north of the start, pole 0.3 m wide (half-width 0.15)
    pos = np.array([0.0, 0.0]); yaw = 0.0; closest = 99.0
    for _ in range(600):
        X, Z = pole[1] - pos[1], pole[0] - pos[0]                          # pole in the drone frame (north = forward, east = right)
        obs = [(X, Z, 0.15)] if Z > 0.2 else []
        c = clearances(depth_obs(obs), cfg)
        vn, ve, _ = av.update(3.0, 0.0, yaw, c, 0.05)
        pos += np.array([vn, ve]) * 0.05
        closest = min(closest, math.hypot(*(pole - pos)))
        if pos[0] > pole[0] + 3.0:
            break
    assert pos[0] > pole[0] + 3.0 and closest >= 1.9                       # passed it with at least about the corridor radius to spare


def test_boxed_in_slows_stops_then_turns_on_the_spot_and_is_released_if_it_never_clears():
    cfg = AvoidCfg(stuck_s=0.5, blocked_hold_s=2.0, cooldown_s=1.0)
    av = Avoider(cfg)
    wall = clearances(depth_obs([(x, 4.0, 1.5) for x in range(-12, 13, 3)]), cfg)       # a wall across the whole view at 4 m
    ev = []; yawcmds = []
    for _ in range(80):
        vn, ve, e = av.update(3.0, 0.0, 0.0, wall, 0.1)
        ev.append(e); yawcmds.append(av.yaw_cmd)
    assert "steer_start" in ev and any(y is not None and y != 0 for y in yawcmds) and "released" in ev
    st = av.stats()
    assert st["blocked"] >= 1 and st["steers"] >= 1 and st["released"] >= 1


def test_steer_ends_when_a_free_corridor_appears_near_the_axis():
    cfg = AvoidCfg(stuck_s=0.2)
    av = Avoider(cfg)
    wall = clearances(depth_obs([(x, 4.0, 1.5) for x in range(-12, 13, 3)]), cfg)
    for _ in range(10):
        av.update(3.0, 0.0, 0.0, wall, 0.1)
    assert av.state == "steer" and av.yaw_cmd is not None
    vn, ve, e = av.update(3.0, 0.0, 0.0, clearances(depth_obs(), cfg), 0.1)
    assert e == "steer_end" and av.state == "free" and (vn, ve) == (3.0, 0.0)


def test_disabled_avoider_and_commands_outside_the_view_pass_unchanged():
    c_block = clearances(depth_obs([(0.0, 3.0, 2.0)]), AvoidCfg())
    assert Avoider(AvoidCfg(enabled=False)).update(3.0, 0.0, 0.0, c_block, 0.05) == (3.0, 0.0, "")
    assert Avoider(AvoidCfg()).update(0.0, 3.0, 0.0, c_block, 0.05) == (0.0, 3.0, "")      # moving east while looking north: not seen


def test_constraint_sentence_is_detected_and_does_not_change_the_plan():
    t1 = TEXT + " Keep clear of obstacles on the way."
    assert parse_constraints(t1)["avoid_obstacles"] and not parse_constraints(TEXT)["avoid_obstacles"]
    assert decompose_rules(t1).subgoals == decompose_rules(TEXT).subgoals
    assert parse_constraints("Avoid the poles and wires.")["avoid_obstacles"]


# ------------------------------------------------------------------ whole flight on the fake simulator with a depth camera
LLM_MAIN = ('{"subgoals":[{"action":"takeoff"},{"action":"turn","direction":"left"},{"action":"follow_road","distance_m":120},'
            '{"action":"find","role":"landmark","color":"red","object":"car","side":"left"},'
            '{"action":"find","role":"target","color":"red","object":"car","side":"right"},{"action":"stop"}]}')


def test_whole_flight_sidesteps_a_pole_in_the_path_with_the_shared_avoidance(tmp_path):
    import asyncio
    from tests.test_mission_flight import FakeGT, FakeSim, MAIN
    from vlnav.config import Config
    from vlnav.mission_flight import run
    from vlnav.vlm_worker import VLMClient, VLMCfg

    E_OBS, N_OBS = -50.0, 3.0

    class DepthSim(FakeSim):
        def __init__(self, gt):
            super().__init__(gt)
            self.track = []

        async def velocity_nowait(self, vn, ve, vd, duration, yaw_rate=0.0):
            await super().velocity_nowait(vn, ve, vd, duration, yaw_rate)
            self.track.append((self.gt.n, self.gt.e))

        def get_frame(self, want_depth=True):
            rgb, _ = super().get_frame(False)
            if not want_depth:
                return rgb, None
            g = self.gt
            west = abs(math.sin(g.yaw)) > 0.9 and math.sin(g.yaw) < 0            # heading west after the left turn
            Z = g.e - E_OBS                                                        # distance to the pole along the heading (west)
            obs = [(N_OBS - g.n, Z, 0.3)] if (west and Z > 0.5) else []             # facing west, the right-hand side is north
            d = depth_obs(obs)
            return rgb, d

    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = DepthSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05)
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, {"n": 3.5, "e": -127.5, "radius_m": 8.0}, ex_cfg, max_time_s=60.0,
                              sim=sim, gt=gt, vlm=vlm, avoid=AvoidCfg(), constraints={"avoid_obstacles": True},
                              parser_model="injected", parser_ask=lambda pr: LLM_MAIN))
    finally:
        vlm.stop()
    kinds_ = [e["kind"] for e in res["events"]]
    assert "avoid_deviate_start" in kinds_ and "clearance" in kinds_
    assert res["avoidance"]["enabled"] and res["avoidance"]["sidesteps"] >= 1 and res["constraints"] == {"avoid_obstacles": True}
    crossing = [p for p in sim.track if p[1] <= E_OBS]
    assert crossing, "the drone never got past the pole"
    assert abs(crossing[0][0] - N_OBS) > 1.5, crossing[0]                           # it passed beside the pole, not through it
    assert "recovery" in res and res["recovery"]["enabled"]


def test_own_propellers_are_ignored():
    """The front camera sees the drone's own blades at the image edges (about 0.5 m): they must not read as an obstacle."""
    d = np.full((240, 400), 60.0)
    d[60:180, 0:130] = 0.5            # left blade
    d[60:180, 270:400] = 0.5          # right blade
    d[40:140, 180:220] = 0.8          # hook / gear in the middle
    c = clearances(d, AvoidCfg())
    assert c["centre"] > 14.0 and c["left"] > 14.0 and c["right"] > 14.0
    assert Avoider(AvoidCfg()).update(3.0, 0.0, 0.0, c, 0.05) == (3.0, 0.0, "")


def test_non_multiple_image_width_covers_the_whole_view():
    d = np.full((120, 161), 80.0, np.float32)
    d[:, 150:] = 10.0                                   # something at the far right edge
    c = clearances(d, AvoidCfg())
    assert c["right"] < 20.0


def _frame(obs, pose):
    c = clearances(depth_obs(obs), AvoidCfg())
    c["_pose"] = pose
    return c


def test_an_object_that_left_the_view_still_blocks_a_command_towards_it():
    """The roadside trunk: seen ahead-left, then beside the drone (outside the 90 degree view) while the executor pulls back to the left.
    Without memory the avoider saw an empty image and let the drone turn into it (the week-12 crash)."""
    cfg = AvoidCfg(mem_ttl_s=8.0)
    av = Avoider(cfg)
    trunk_n, trunk_e = 6.0, -1.5                                           # north of the start, 1.5 m to the left of the path (north)
    # frame 1: at the start (n=0, e=0, yaw 0) the trunk is 6 m ahead and 1.5 m to the left
    av.update(3.0, 0.0, 0.0, _frame([(-1.5, 6.0, 0.5)], (0.0, 0.0, 0.0)), 0.05, pose=(0.0, 0.0))
    # the drone has flown 5.5 m: the trunk is now 0.5 m ahead / 1.5 m left, so it is OUTSIDE the field of view: the new frame is empty
    n_now = 5.5
    empty = _frame([], (n_now, 0.0, 0.0))
    ang = math.radians(-30.0)                                              # the executor wants to go 30 degrees to the left (towards the trunk)
    vn, ve = 3.0 * math.cos(ang), 3.0 * math.sin(ang)
    out = Avoider(cfg)
    out.update(3.0, 0.0, 0.0, _frame([(-1.5, 6.0, 0.5)], (0.0, 0.0, 0.0)), 0.05, pose=(0.0, 0.0))
    r = out.update(vn, ve, 0.0, empty, 0.05, pose=(n_now, 0.0))
    assert r != (vn, ve, ""), "the remembered trunk must block a command that turns into it"
    assert r[1] > ve                                                       # it goes less to the left than commanded
    # control: with no memory (no pose) the same empty image lets the command through unchanged
    assert Avoider(cfg).update(vn, ve, 0.0, empty, 0.05) == (vn, ve, "")


def test_memory_expires_and_is_not_triggered_by_objects_behind():
    cfg = AvoidCfg(mem_ttl_s=1.0)
    av = Avoider(cfg)
    av.update(3.0, 0.0, 0.0, _frame([(0.0, 6.0, 0.5)], (0.0, 0.0, 0.0)), 0.05, pose=(0.0, 0.0))
    for _ in range(30):                                                    # 1.5 s later the memory is gone
        r = av.update(3.0, 0.0, 0.0, _frame([], (0.0, 0.0, 0.0)), 0.05, pose=(0.0, 0.0))
    assert r[:2] == (3.0, 0.0)
    av2 = Avoider(AvoidCfg(mem_ttl_s=8.0))
    av2.update(3.0, 0.0, 0.0, _frame([(0.0, 6.0, 0.5)], (0.0, 0.0, 0.0)), 0.05, pose=(0.0, 0.0))
    r2 = av2.update(3.0, 0.0, 0.0, _frame([], (20.0, 0.0, 0.0)), 0.05, pose=(20.0, 0.0))
    assert r2[:2] == (3.0, 0.0)                                            # the pole is 14 m behind now: no effect on the command


def _ground_depth(alt, h=240, w=320, pole=None, tilt_deg=0.0):
    """Radial depth of flat ground seen by a level pinhole camera `alt` m above it (hfov 90); pole = (X, Z, half-width) optional."""
    f = w / 2.0
    ys, xs = np.mgrid[0:h, 0:w]
    Y = (ys + 0.5 - h / 2) / f
    X = (xs + 0.5 - w / 2) / f
    a = np.arctan2(Y, np.sqrt(1 + X * X)) + math.radians(tilt_deg)
    d = np.where(a > 0.001, alt / np.sin(np.maximum(a, 1e-6)), np.nan)
    d = np.where(d > 200, np.nan, d).astype(np.float32)
    if pole is not None:
        px, pz, hw = pole
        m = ((xs[0] + 0.5 - w / 2) / f) * pz
        cols = (m >= px - hw) & (m <= px + hw)
        d[:, cols] = pz * np.sqrt(1 + ((xs[0, cols] + 0.5 - w / 2) / f) ** 2)
    return d


def test_flat_ground_is_not_an_obstacle_even_when_remembered():
    """Week-12 regression: at 5 m the ground enters the bottom of the band ~22 m ahead; remembered, it became a wall and the drone crept."""
    cfg = AvoidCfg(mem_ttl_s=8.0)
    av = Avoider(cfg)
    n = 0.0
    ev = []
    speeds = []
    for k in range(20 * 30):                                               # 30 s at 3 m/s, depth frame every 0.55 s
        if k % 11 == 0:
            clr = clearances(_ground_depth(5.0, tilt_deg=3.0), cfg, 5.0)
            clr["_pose"] = (n, 0.0, 0.0)
        vn, ve, e = av.update(3.0, 0.0, 0.0, clr, 0.05, pose=(n, 0.0))
        n += vn * 0.05
        ev.append(e); speeds.append(math.hypot(vn, ve))
    assert set(ev) == {""} and min(speeds) == pytest.approx(3.0)
    assert av.stats()["sidesteps"] == 0 and av.stats()["slowdowns"] == 0 and av.stats()["blocked"] == 0


def test_ground_removal_keeps_a_real_pole_and_works_while_climbing():
    cfg = AvoidCfg()
    c = clearances(_ground_depth(5.0, pole=(0.0, 15.0, 0.3)), cfg, 5.0)
    assert 14.0 <= c["centre"] <= 16.0                                      # the pole at 15 m is still seen
    for alt in (1.0, 2.5, 5.0, 7.0, 10.0):                                  # takeoff climb: height is the real one, so no ground wall
        assert clearances(_ground_depth(alt), cfg, alt)["centre"] == float("inf")
    assert clearances(_ground_depth(5.0), cfg, None)["centre"] < 30.0       # (without the height the ground does show up: why it is needed)


def test_slowdown_is_reported_once_per_episode():
    cfg = AvoidCfg()
    av = Avoider(cfg)
    wall = clearances(depth_obs([(x, 7.0, 1.5) for x in range(-12, 13, 3)]), cfg)
    evs = [av.update(3.0, 0.0, 0.0, wall, 0.05)[2] for _ in range(10)]
    assert evs.count("slowdown") == 1


def test_memory_is_off_by_default_and_the_cone_is_45_degrees():
    cfg = AvoidCfg()
    assert cfg.mem_ttl_s == 0.0 and cfg.cone_deg == 45.0
    av = Avoider(cfg)
    av.update(3.0, 0.0, 0.0, _frame([(-1.5, 6.0, 0.5)], (0.0, 0.0, 0.0)), 0.05, pose=(0.0, 0.0))
    ang = math.radians(-30.0)
    vn, ve = 3.0 * math.cos(ang), 3.0 * math.sin(ang)
    assert av.update(vn, ve, 0.0, _frame([], (5.5, 0.0, 0.0)), 0.05, pose=(5.5, 0.0))[:2] == (vn, ve)    # no memory: only what the camera sees now


def test_connect_with_wait_retries_until_the_simulator_is_up():
    from vlnav.mission_flight import connect_with_wait

    class Sim:
        calls = 0
        def connect(self):
            Sim.calls += 1
            if Sim.calls < 3:
                raise RuntimeError("not up yet")

    clock = [0.0]
    msgs = []
    sim = connect_with_wait(Sim, 60.0, sleep=lambda s: clock.__setitem__(0, clock[0] + s), now=lambda: clock[0], say=msgs.append)
    assert Sim.calls == 3 and isinstance(sim, Sim) and msgs
    Sim.calls = -99                                                          # never comes up: gives up after the wait, raising the real error
    with pytest.raises(RuntimeError):
        connect_with_wait(Sim, 10.0, sleep=lambda s: clock.__setitem__(0, clock[0] + s), now=lambda: clock[0], say=lambda m: None)

    class Dead:
        def connect(self):
            raise RuntimeError("no sim")
    with pytest.raises(RuntimeError):                                        # wait_s = 0 (default): fails at once, as before
        connect_with_wait(Dead, 0.0, sleep=lambda s: None, now=lambda: 0.0)
