"""Week 12: every scenario file parses to the plan its route needs, through the LLM validator (the real model's answer is simulated by the
correct JSON, and by wrong ones that must be rejected), and the executor protocol is the intended one per route type."""
import json
import os

import pytest
import yaml

from vlnav.instruction import PlanError, decompose, decompose_rules
from vlnav.mission_exec import ExecCfg, MissionExecutor
from tests.conftest import _fake_llm
from tests.test_hover_vlm import Stub

ROOT = os.path.dirname(os.path.dirname(__file__))
NAMES = ["routeA", "N1", "H1", "M1"]


def _text(n):
    return yaml.safe_load(open(os.path.join(ROOT, f"scenario_{n}.yaml")))["instruction"]


@pytest.mark.parametrize("n", NAMES)
def test_scenario_parses_through_the_llm_validator(n):
    p = decompose(_text(n), lambda pr: _fake_llm(pr))
    assert p.source == "llm"
    assert p.subgoals[0]["action"] == "takeoff" and p.subgoals[-1]["action"] == "stop"
    assert sum(1 for g in p.subgoals if g["action"] == "climb") == 1


def test_h1_angles_are_kept_and_a_model_that_forgets_them_is_asked_again():
    t = _text("H1")
    p = decompose(t, lambda pr: _fake_llm(pr))
    assert sorted(g["degrees"] for g in p.subgoals if g["action"] == "turn" and g["degrees"] != 90) == [85.0, 85.0]
    good = json.loads(_fake_llm("Instruction: " + t + "\nJSON:"))
    for g in good["subgoals"]:
        g.pop("degrees", None)
    answers = [json.dumps(good), _fake_llm("Instruction: " + t + "\nJSON:")]
    seen = []
    def ask(pr):
        seen.append(pr); return answers[min(len(seen) - 1, 1)]
    p2 = decompose(t, ask)
    assert len(seen) == 2 and "degrees" in seen[1] and p2.source == "llm"
    with pytest.raises(PlanError):
        decompose(t, lambda pr: json.dumps(good))


def _to_first_find(ex):
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    for _ in range(40000):
        a = ex.command(yaw, dist, t)
        if a.kind == "forward": dist += a.speed * 0.1
        if a.kind in ("turn", "forward", "hover"): yaw += a.yaw_rate * 0.1
        t += 0.1
        ex.on_frame([], dist, t, yaw)
        if ex._phase == "find":
            return ex
    raise AssertionError("never reached find")


@pytest.mark.parametrize("n,open_leg", [("routeA", False), ("N1", False), ("H1", True), ("M1", True)])
def test_window_protocol_per_route(n, open_leg):
    ex = MissionExecutor(decompose_rules(_text(n)), ExecCfg(), vlm_real=True); ex.tracker = Stub()
    _to_first_find(ex)
    assert ex.alt_delta == 5.0
    if open_leg:
        assert ex.hi == ex.cfg.no_distance_hi_m and ex.lo == 50.0
    else:
        stated = next(g["distance_m"] for g in ex.goals if g["action"] == "follow_road")
        assert ex.hi == pytest.approx(1.3 * stated) and ex.lo == pytest.approx(0.6 * stated)      # closed window: N1's negative search ends at 91 m
