"""E-Nav-STYLE baseline: matcher geometry, executor logic (replayed with scripted CLIP scores) and a whole flight on the fake simulator."""
import asyncio
import json
import os

import numpy as np

from tests.test_mission_flight import MAIN, FakeGT, FakeSim
from vlnav.config import Config
from vlnav.enav_style import EnavCfg, EnavExecutor, half_scores, softmax_pos, tiles
from vlnav.instruction import decompose_rules
from vlnav.mission_exec import ExecCfg
from vlnav.mission_flight import run
from vlnav.vlm_worker import VLMClient, VLMCfg

FAST = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5)


# ------------------------------------------------------------------ matcher geometry (pure)
def test_tiles_cover_both_halves_at_every_scale():
    t = tiles(640, 480, (1, 2, 3))
    assert len(t) == 2 * (1 + 4 + 9)
    left, right = [s for s in t if s["half"] == "left"], [s for s in t if s["half"] == "right"]
    assert all(s["x1"] <= 320 for s in left) and all(s["x0"] >= 320 for s in right)
    whole = [s for s in t if s["grid"] == 1]
    assert {(s["half"], s["x0"], s["x1"], s["y0"], s["y1"]) for s in whole} == {("left", 0, 320, 0, 480), ("right", 320, 640, 0, 480)}


def test_softmax_probability_and_best_crop_per_half():
    sims = np.array([[0.30, 0.10, 0.10], [0.10, 0.30, 0.30], [0.25, 0.20, 0.20]])
    p = softmax_pos(sims, 100.0)
    assert p[0] > 0.99 and p[1] < 0.01 and 0.5 < p[2] < 1.0
    spec = [{"half": "left", "grid": 1}, {"half": "left", "grid": 2}, {"half": "right", "grid": 1}]
    r = half_scores(p, spec)
    assert r["left"] == p[0] and r["right"] == p[2] and r["best"] == {"left": 1, "right": 1}


# ------------------------------------------------------------------ executor logic, scripted scores
def drive(scores, plan_text=MAIN, cfg=None, ex_cfg=FAST, max_s=900.0, answer_s=0.4):
    """scores(route_m, side, role) -> probability. The drone flies by the executor's own commands (kinematic, 20 Hz)."""
    ex = EnavExecutor(decompose_rules(plan_text), ex_cfg, cfg or EnavCfg(settle_s=0.1))
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    pending = None
    while not ex.finished and t < max_s:
        t += 0.05
        a = ex.command(yaw, dist, t)
        if a.kind == "turn":
            yaw += a.yaw_rate * 0.05
        elif a.kind == "forward":
            dist += a.speed * 0.05
        if pending and t >= pending[0]:
            ex.on_scores(pending[1], t, yaw); pending = None
        ex.on_frame([], dist, t, yaw)
        q = ex.want_look(t) if pending is None else None
        if q:
            r = dist - ex.base_dist
            pending = (t + answer_s, {"left": scores(r, "left", q["role"]), "right": scores(r, "right", q["role"]), "ms": 400.0, "best": {"left": 2, "right": 2}, "best_cx": {"left": 0.25, "right": 0.78}})
    return ex


def world(landmark=(80.0, 100.0), target=(92.0, 115.0)):          # MAIN: follow leg 120 m -> the search window is [72, 156] route metres
    """Landmark visible on the left for route metres in `landmark`, the target on the right in `target` (route metres of the follow leg)."""
    def f(r, side, role):
        if side == "left" and landmark and landmark[0] <= r <= landmark[1]:
            return 0.9
        if side == "right" and target and target[0] <= r <= target[1]:
            return 0.9
        return 0.04
    return f


def kinds(ex):
    return [e["kind"] for e in ex.events]


def test_finds_the_landmark_then_the_target_approaches_until_it_leaves_the_view_and_stops():
    ex = drive(world())
    assert ex.success, (ex.failure, ex.events[-5:])
    conf = [e for e in ex.events if e["kind"] == "condition_confirmed"]
    assert [e["role"] for e in conf] == ["landmark", "target"] and conf[0]["level"] == "clip" and conf[1]["level"] == "passed"
    assert ex.evidence["verified_by"] == "clip" and ex.evidence["final_flown_m"] >= 12.0 and ex.evidence["within_window"]
    assert "target_seen" in kinds(ex) and kinds(ex).count("clip_look") >= 8
    assert not hasattr(ex, "map") and "map_node" not in kinds(ex) and ex.summary()["uses_map"] is False        # week 12: no map of any kind
    first_look = next(e for e in ex.events if e["kind"] == "clip_look")
    assert first_look["role"] == "landmark" and first_look["score"] < 0.5


def test_a_single_spike_is_not_enough_two_consecutive_looks_are_needed():
    seen = {"n": 0}

    def f(r, side, role):
        if side == "left" and role == "landmark":
            seen["n"] += 1
            return 0.9 if seen["n"] == 3 else 0.04           # one isolated look above the threshold
        return 0.04
    ex = drive(f)
    assert not ex.success and ex.failure == "search_exhausted"
    assert "condition_confirmed" not in kinds(ex)


def test_the_instructed_side_decides_a_car_on_the_wrong_side_is_not_the_target():
    ex = drive(world(landmark=(80.0, 100.0), target=None))
    assert not ex.success and ex.failure == "search_exhausted"
    assert [e["role"] for e in ex.events if e["kind"] == "condition_confirmed"] == ["landmark"]     # found, then nothing on the right: not found

    def swapped(r, side, role):                               # the "target" car appears on the LEFT only
        return 0.9 if side == "left" and 92.0 <= r <= 115.0 else 0.04
    ex2 = drive(swapped)
    assert not ex2.success and ex2.failure == "search_exhausted"
    assert [e["role"] for e in ex2.events if e["kind"] == "condition_confirmed"].count("target") == 0


def test_negative_search_ends_not_found_without_a_false_success_and_the_altitude_search_climbs():
    ex = drive(lambda r, s, role: 0.04)
    assert not ex.success and ex.failure == "search_exhausted" and "condition_confirmed" not in kinds(ex)
    assert ex.n_climbs == 2 and ex.alt_delta == 6.0 and kinds(ex).count("climb") == 2        # climbs 3 m up to twice, then keeps searching
    assert ex.evidence["route_m"] > ex.hi and ex.summary()["looks"] > 5


def test_no_climb_while_something_target_like_is_visible():
    ex = drive(lambda r, s, role: 0.2)                         # above the weak threshold everywhere, never above the match threshold
    assert ex.failure == "search_exhausted" and ex.n_climbs == 0


def test_a_look_that_never_answers_counts_as_nothing_seen_and_the_flight_goes_on():
    ex = drive(world(), answer_s=1e9, max_s=2000.0)
    assert ex.failure == "search_exhausted" and "look_timeout" in kinds(ex)


def test_the_look_hovers_the_drone_and_the_step_is_three_metres():
    ex = EnavExecutor(decompose_rules(MAIN), FAST, EnavCfg(settle_s=0.1))
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    acts, steps = set(), []
    for _ in range(4000):
        t += 0.05
        a = ex.command(yaw, dist, t)
        yaw += a.yaw_rate * 0.05 if a.kind == "turn" else 0.0
        dist += a.speed * 0.05 if a.kind == "forward" else 0.0
        if ex._phase == "find":
            acts.add(a.kind)
            q = ex.want_look(t)
            if q:
                steps.append(dist)
                ex.on_scores({"left": 0.0, "right": 0.0}, t, yaw)
            if len(steps) >= 4:
                break
        ex.on_frame([], dist, t, yaw)
    assert {"hover", "forward"} <= acts
    gaps = np.diff(steps)
    assert len(gaps) == 3 and all(2.9 <= g <= 3.9 for g in gaps), gaps


def test_multi_leg_route_is_flown_by_the_shared_controller_and_the_search_starts_after_the_last_leg():
    text = ("Take off and turn right onto the road. Follow it for about 40 metres, then turn left. Follow it for about 60 metres. "
            "You will pass a red car in a front yard on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")
    ex = drive(world(landmark=(42.0, 55.0), target=(50.0, 68.0)), plan_text=text)          # last leg 60 m -> window [36, 78]
    assert ex.success, (ex.failure, ex.events[-4:])
    assert kinds(ex).count("turn_done") == 2


# ------------------------------------------------------------------ whole flight on the fake simulator
class RedMatcher:
    """Stands in for CLIP on the fake world: the probability grows with the red pixels of each half."""
    backend = "fake-clip"

    def __init__(self):
        self.latency_ms, self.calls = [], 0

    def score(self, bgr, goal):
        self.calls += 1
        m = (bgr[..., 2] > 150) & (bgr[..., 0] < 80)
        h, w = m.shape
        out = {"left": float(min(1.0, m[:, :w // 2].sum() / 300.0)), "right": float(min(1.0, m[:, w // 2:].sum() / 300.0)), "ms": 12.0}
        self.latency_ms.append(12.0)
        return out


def fly(tmp, cars=None, max_time=90.0):
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt, cars=cars)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    m = RedMatcher()
    try:
        res = asyncio.run(run(cfg, str(tmp), MAIN, "rule", 1.0, 10.0, {"n": 3.5, "e": -127.5, "radius_m": 8.0}, FAST, max_time_s=max_time, sim=sim, gt=gt, vlm=vlm,
                              enav={"matcher": m, "cfg": EnavCfg(settle_s=0.05, look_timeout_s=3.0)}))
    finally:
        vlm.stop()
    return res, m


def test_whole_flight_with_the_enav_style_baseline(tmp_path):
    res, m = fly(tmp_path)
    assert res["mission_verified_by_evidence"], (res["failure"], res["events"][-5:])
    assert [e["role"] for e in res["events"] if e["kind"] == "condition_confirmed"] == ["landmark", "target"]
    assert res["evaluation_ground_truth"]["reached_goal"], res["evaluation_ground_truth"]
    p = res["perception"]
    assert p["mode"] == "enav-clip" and p["latency_ms"]["total"]["median"] == 12.0 and p["enav"]["looks"] >= 6 and m.calls == p["enav"]["looks"]
    assert res["vlm"]["real"] is False and res["ground_link"]["queries"] == 0          # no ground-side VLM in this baseline
    for f in ("plan.json", "events.jsonl", "mission.mp4", "mission_report.json"):
        assert os.path.getsize(os.path.join(str(tmp_path), f)) > 0
    from vlnav.perception_eval import mission_row
    row = mission_row(res)
    assert row["mode"] == "enav-clip" and row["sr"] and row["perception_ms_median"] == 12.0 and row["vlm_calls"] == 0


def test_whole_flight_negative_search_is_a_correct_rejection(tmp_path):
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt, cars=[(-3.0, 500.0)])      # the only car is far behind the drone: nothing to find
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "rule", 1.0, 10.0, None, FAST, max_time_s=90.0, sim=sim, gt=gt, vlm=vlm, target_exists=False,
                              enav={"matcher": RedMatcher(), "cfg": EnavCfg(settle_s=0.05, look_timeout_s=3.0)}))
    finally:
        vlm.stop()
    assert res["failure"] == "search_exhausted" and not res["mission_verified_by_evidence"]
    from vlnav.perception_eval import mission_row
    row = mission_row(res)
    assert row["correct_rejection"] is True and row["false_positive"] is False
    assert res["perception"]["enav"]["climbs"] >= 1


def test_a_broken_matcher_ends_the_flight_instead_of_scoring_zero_forever(tmp_path):
    class Broken(RedMatcher):
        def score(self, bgr, goal):
            raise RuntimeError("cuda out of memory")
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "rule", 1.0, 10.0, None, FAST, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                              enav={"matcher": Broken(), "cfg": EnavCfg(settle_s=0.05)}))
    finally:
        vlm.stop()
    assert res["failure"] == "clip_error" and not res["mission_verified_by_evidence"]


def test_clip_matcher_wiring_with_a_stand_in_scorer(monkeypatch):
    """ClipMatcher itself needs open_clip + weights (laptop only); here its geometry, prompt handling and output are checked with a stand-in encoder."""
    import vlnav.grounding as gr

    class FakeScorer:
        def __init__(self, cfg):
            self.cfg, self.device = cfg, "cpu"

        def encode_text(self, prompts):
            e = np.zeros((len(prompts), 4), np.float32)
            for i, p in enumerate(prompts):
                e[i, 0 if "red car" in p else 1] = 1.0           # the target prompts point along axis 0, every negative along axis 1
            return e

        def encode_images(self, crops):
            e = np.zeros((len(crops), 4), np.float32)
            for i, c in enumerate(crops):
                red = float(((c[..., 2] > 150) & (c[..., 0] < 80)).mean())
                e[i, 0 if red > 0.1 else 1] = 1.0                # a tile with a red car in it points at the target prompts
            return e

    monkeypatch.setattr(gr, "ClipScorer", FakeScorer)
    from vlnav.enav_style import ClipMatcher
    m = ClipMatcher(EnavCfg(grids=(1, 2)))
    img = np.full((480, 640, 3), 100, np.uint8)
    img[300:420, 480:600] = (30, 30, 200)                         # a red car in the right half
    g = {"phrase": "a red car parked beside the road", "color": "red", "object": "car", "role": "target", "side": "right"}
    r = m.score(img, g)
    assert r["right"] > 0.9 and r["left"] < 0.05 and r["best"]["right"] in (1, 2) and r["ms"] >= 0 and len(m.latency_ms) == 1
    assert m.score(np.full((480, 640, 3), 100, np.uint8), g)["right"] < 0.05


def test_pilot_rule_steers_toward_the_matched_target_tile_only_after_confirmation():
    ex = drive(world())
    assert ex.success and abs(ex.steer_deg - 14.6) < 0.2        # tile centre 0.78: atan(2*0.28) = 29 deg, half of it = 14.6 deg (limit 15)
    looks = [e for e in ex.events if e["kind"] == "clip_look" and e["role"] == "target"]
    first_hit = next(i for i, e in enumerate(looks) if e["score"] >= 0.5)
    seen = next(i for i, e in enumerate(ex.events) if e["kind"] == "target_seen")
    assert seen > 0 and first_hit >= 0
    # the landmark never steers, and the last steering is kept for the final approach (a score of ~0 does not update it)
    assert [e["role"] for e in ex.events if e["kind"] == "condition_confirmed"] == ["landmark", "target"]


def test_a_target_that_is_matched_once_and_then_lost_leaves_no_heading_bias():
    """The H1 flight: one look above the threshold, the target never confirmed, the search runs to the end of the window.
    A steering bias left behind (7.6 deg for 60 m) drifted the drone 9 m off the road."""
    seen = {"n": 0}

    def f(r, side, role):
        if role == "landmark":
            return 0.9 if side == "left" and 80.0 <= r <= 100.0 else 0.04
        if side == "right":
            seen["n"] += 1
            return 0.95 if seen["n"] == 2 else 0.02             # a single match, then nothing on the right
        return 0.9
    ex = drive(f)
    assert ex.failure == "search_exhausted"
    assert ex.steer == 0.0 and ex.steer_deg == 0.0 and not any(e["kind"] == "target_seen" for e in ex.events)


def test_the_commanded_heading_follows_the_steering_only_while_tracking():
    ex = EnavExecutor(decompose_rules(MAIN), FAST, EnavCfg(settle_s=0.1))
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    heads = []
    for _ in range(6000):
        t += 0.05
        a = ex.command(yaw, dist, t)
        yaw += a.yaw_rate * 0.05 if a.kind == "turn" else 0.0
        dist += a.speed * 0.05 if a.kind == "forward" else 0.0
        ex.on_frame([], dist, t, yaw)
        if ex._phase == "find" and a.kind in ("forward", "hover"):
            heads.append((ex._tracking, ex.goals[ex.i]["role"], round(a.heading - ex.heading, 3)))
        q = ex.want_look(t)
        if q:
            r = dist - ex.base_dist
            hit = (q["role"] == "landmark" and q["side"] == "left" and 80 <= r <= 100) or (q["role"] == "target" and q["side"] == "right" and 92 <= r <= 115)
            ex.on_scores({"left": 0.9 if q["role"] == "landmark" and hit else 0.04, "right": 0.9 if q["role"] == "target" and hit else 0.04, "ms": 1.0,
                          "best_cx": {"left": 0.25, "right": 0.78}}, t, yaw)
        if ex.finished:
            break
    assert ex.success
    assert all(h == 0.0 for tr, role, h in heads if not tr)              # no steering before the target is confirmed
    assert any(abs(h) > 0.2 for tr, role, h in heads if tr and role == "target")


def test_an_interrupted_flight_still_writes_its_report(tmp_path):
    """Ctrl+C on a crash used to leave no mission_report.json at all (M1 baseline); now the run ends as 'interrupted' with everything so far."""
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()

    async def go():
        task = asyncio.ensure_future(run(cfg, str(tmp_path), MAIN, "rule", 1.0, 10.0, None, FAST, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                                         enav={"matcher": RedMatcher(), "cfg": EnavCfg(settle_s=0.05)}))
        await asyncio.sleep(1.5)
        task.cancel()
        return await task
    try:
        res = asyncio.run(go())
    finally:
        vlm.stop()
    assert res["failure"] == "interrupted" and not res["mission_verified_by_evidence"]
    assert res["frames_processed"] > 0 and any(e["kind"] == "mission_start" for e in res["events"])


def test_report_carries_a_ground_truth_trace_for_crash_analysis(tmp_path):
    res, _ = fly(tmp_path)
    tr = res["evaluation_ground_truth"]["gt_trace_t_n_e_route"]
    assert len(tr) >= 5 and all(len(r) == 4 for r in tr) and tr[0][0] < tr[-1][0]


def test_a_drone_stuck_against_an_obstacle_ends_the_flight_as_a_collision(tmp_path):
    """The M1 baseline crashes: odometry kept counting while the ground truth stood still. Now the flight ends by itself."""
    class Wall(FakeSim):
        async def velocity_nowait(self, vn, ve, vd, duration, yaw_rate=0.0):
            if self.gt.e < -30.0:                                    # a pole: position no longer changes
                vn = ve = 0.0
            await super().velocity_nowait(vn, ve, vd, duration, yaw_rate)
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = Wall(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "rule", 1.0, 10.0, None, FAST, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                              enav={"matcher": RedMatcher(), "cfg": EnavCfg(settle_s=0.05)}))
    finally:
        vlm.stop()
    assert res["failure"] == "collision" and not res["mission_verified_by_evidence"]
    ev = [e for e in res["events"] if e["kind"] == "collision"]
    assert len(ev) == 1 and ev[0]["gt_m"] < 0.2 * ev[0]["odo_m"] and res["evaluation_ground_truth"]["final_gt_e"] < -30.0
