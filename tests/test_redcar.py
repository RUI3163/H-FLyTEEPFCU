import csv, json, os
from vlnav.redcar import RedCarTracker

D = os.path.join(os.path.dirname(__file__), "data")


def _replay():
    idx = [json.loads(x) for x in open(os.path.join(D, "index_routeA2.jsonl")) if x.strip()]
    by = {}
    for r in csv.DictReader(open(os.path.join(D, "redblob_routeA2.csv"))):
        by.setdefault(r["stem"], []).append({"area": int(r["area"]), "cx": float(r["cx"]), "cy": float(r["cy"])})
    tr, first = RedCarTracker(), {}
    for e in idx:
        if not e.get("stem") or e["path_m"] >= 128:        # 128+ = side-street detour, not the scenario
            continue
        st = tr.update(by.get(e["stem"], []), in_window=e["path_m"] >= 84.0)
        first.setdefault(st, e["path_m"])
        if tr.passed:
            first.setdefault("passed", e["path_m"])
    return first


def test_replay_route_a2_levels_in_order():
    f = _replay()
    assert "searching" in f and 89 <= f["seen"] <= 99
    assert 105 <= f["approaching"] <= 120 and 120 <= f["stop"] <= 128
    assert f["seen"] < f["approaching"] < f["stop"]


def test_lost_rule_needs_distance_as_well_as_frames():
    from vlnav.redcar import RedCarCfg
    car = [{"area": 300, "cx": 0.8, "cy": 0.6}]
    def run(lost_m, step_m):
        tr, d = RedCarTracker(RedCarCfg(lost_m=lost_m)), 100.0
        for _ in range(4):                                   # approached: the car is seen
            tr.update(car, dist_m=d); d += step_m
        n = 0
        while not tr.passed and n < 100:                     # then the detector drops it
            tr.update([], dist_m=d); d += step_m; n += 1
        return n, round(n * step_m, 2)
    assert run(0.0, 0.1)[0] == 3                             # old rule: 3 fast frames (0.3 m) already say 'passed'
    n, m = run(2.5, 0.1)
    assert m >= 2.5 and n > 3                                # new rule: waits until 2.5 m have been flown without the car
    assert run(2.5, 1.0)[0] == 3                             # slow frames: the 3 frames already cover > 2.5 m, unchanged
