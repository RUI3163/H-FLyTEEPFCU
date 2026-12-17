"""Replay the recorded frames of the two exploration flights through the sequential executor with a fake VLM."""
import csv, json, math, os
import pytest
from vlnav.instruction import decompose_rules
from vlnav.mission_exec import ExecCfg, MissionExecutor, UnsupportedCondition

D = os.path.join(os.path.dirname(__file__), "data")
MAIN = ("Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard "
        "on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")


def load(idx_name, csv_name, path_end):
    idx = [json.loads(x) for x in open(os.path.join(D, idx_name)) if x.strip()]
    by = {}
    for r in csv.DictReader(open(os.path.join(D, csv_name))):
        by.setdefault(r["stem"], []).append({"area": int(r["area"]), "cx": float(r["cx"]), "cy": float(r["cy"])})
    fr = [(e["path_m"], by.get(e["stem"], [])) for e in idx if e.get("stem") and 5.3 <= e["path_m"] < path_end]
    last = fr[-1][0]
    return fr + [(last + 2.6 * k, []) for k in range(1, 12)]           # keep flying (no more red) so the final approach can finish


def replay(frames, answer=lambda region, path: True, vlm_real=True, vlm_latency=1.5, plan_text=MAIN, dt=0.9, cfg=None):
    ex = MissionExecutor(decompose_rules(plan_text), cfg or ExecCfg(recovery=False, open_last_leg=False), vlm_real=vlm_real)      # recorded frames cannot simulate the creep or the scan: recovery has its own tests
    yaw, t = 0.0, 0.0
    ex.start(yaw, 0.0, t)
    for _ in range(400):                                   # turn phase: integrate the commanded yaw rate
        a = ex.command(yaw, 0.0, t)
        if a.kind != "turn":
            break
        yaw += a.yaw_rate * 0.05; t += 0.05
    assert abs(math.degrees(yaw) % 360 - 270) < 5, yaw
    pending, ev = None, None
    for path, blobs in frames:
        t += dt
        dist = path - 5.3
        if pending and t >= pending[0]:
            ex.on_vlm(pending[1], "qwen-4bit", t); pending = None
        ex.on_frame(blobs, dist, t, yaw)
        q = ex.want_vlm(t)
        if q and pending is None:
            pending = (t + vlm_latency, answer(q["region"], path))
        a = ex.command(yaw, dist, t)
        if ex.finished:
            break
    return ex


def kinds(ex):
    return [e["kind"] for e in ex.events]


@pytest.mark.parametrize("idx,csvf", [("index_routeA2.jsonl", "redblob_routeA2.csv"), ("index_routeA2rev.jsonl", "redblob_routeA2rev.csv")])
def test_full_mission_on_both_runs(idx, csvf):
    ex = replay(load(idx, csvf, 144))
    assert ex.finished and ex.success, (ex.failure, ex.events[-3:])
    conf = [e for e in ex.events if e["kind"] == "condition_confirmed"]
    assert [c["role"] for c in conf] == ["landmark", "target"]
    assert 90 <= conf[0]["route_m"] + 5.3 <= 118          # landmark confirmed while the left car is in view
    assert 112 <= conf[1]["route_m"] + 5.3 <= 136         # target confirmed (stop cue + VLM latency)
    assert ex.evidence["within_window"] and ex.evidence["vlm_confirmed"]


def test_vlm_says_no_means_verification_failed():
    ex = replay(load("index_routeA2.jsonl", "redblob_routeA2.csv", 200), answer=lambda r, p: False)
    assert ex.finished and not ex.success and ex.failure in ("verification_failed", "search_exhausted")
    assert not [e for e in ex.events if e["kind"] == "condition_confirmed" and e["role"] == "target"]   # target never accepted without the VLM
    assert ex.failure in ("verification_failed", "search_exhausted")   # replay cannot hover: the data keeps moving


def test_rule_backend_bypass_is_flagged():
    ex = replay(load("index_routeA2.jsonl", "redblob_routeA2.csv", 144), vlm_real=False)
    assert ex.success and ex.evidence["vlm_real"] is False


def test_no_car_leaves_window_search_exhausted():
    frames = [(p, []) for p, _ in load("index_routeA2.jsonl", "redblob_routeA2.csv", 200)]
    ex = replay(frames)
    assert ex.finished and ex.failure == "search_exhausted"


def test_blobs_before_window_are_ignored():
    frames = [(p, [{"area": 900, "cx": 0.52, "cy": 0.95}]) for p in (10, 20, 30, 40, 50, 60)]
    ex = replay(frames)
    assert not ex.finished and "recogniser_state" not in kinds(ex)


def test_unsupported_condition_is_rejected_loudly():
    with pytest.raises(UnsupportedCondition):
        MissionExecutor(decompose_rules("Take off, turn left, follow the road for 50 m and stop next to the blue truck on the right."))


def test_multi_leg_route_turns_at_the_stated_distances_and_keeps_the_heading():
    text = ("Take off and turn right onto the road. Follow it for about 100 metres, then turn right. Follow it for about 125 metres, "
            "then turn left. Follow it for about 110 metres. " + MAIN.split("Follow it for about 120 metres. ")[1])
    ex = MissionExecutor(decompose_rules(text), ExecCfg(open_last_leg=False), vlm_real=False)
    yaw, dist, t, dt = 0.0, 0.0, 0.0, 0.05
    ex.start(yaw, dist, t)
    log = []                                                 # (event, odometry distance, yaw deg) at every leg end / turn end
    seen = 0
    for _ in range(20000):
        a = ex.command(yaw, dist, t)
        for e in ex.events[seen:]:
            if e["kind"] in ("follow_done", "turn_done"):
                log.append((e["kind"], round(dist, 1), round(math.degrees(yaw) % 360)))
        seen = len(ex.events)
        if a.kind == "turn":
            yaw += a.yaw_rate * dt
        elif a.kind == "forward":
            dist += a.speed * dt if hasattr(a, "speed") else 3.0 * dt
        if sum(1 for k, *_ in log if k == "follow_done") >= 3:
            break
        t += dt
    kinds = [k for k, *_ in log]
    assert kinds == ["turn_done", "follow_done", "turn_done", "follow_done", "turn_done", "follow_done"], log
    ends = [d for k, d, _ in log if k == "follow_done"]
    assert abs(ends[0] - 100.0) < 1.5 and abs(ends[1] - 100.0 - 125.0) < 1.5            # exact legs
    assert abs(ends[2] - 225.0 - 0.6 * 110.0) < 1.5                                      # the last leg only opens the search window
    ys = [y for k, _, y in log if k == "turn_done"]                                        # right, right, left from heading 0
    assert all(abs(y - w) <= 5 for y, w in zip(ys, [90, 180, 90])), ys
    assert abs(math.degrees(ex.heading) % 360 - 90) < 0.01                                  # the commanded heading carries no accumulated error
