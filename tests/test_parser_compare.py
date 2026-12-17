import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_parser_compare as tp  # noqa: E402

GOOD = lambda dist: json.dumps({"subgoals": [{"action": "takeoff"}, {"action": "turn", "direction": "left"}, {"action": "follow_road", "distance_m": dist},
    {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
    {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]})


def test_expected_table_matches_the_sentences():
    assert len(tp.EXPECTED) == len(tp.TEXTS) == 10 and tp.EXPECTED[6] is None and tp.EXPECTED[7] is None


def test_good_llm_gets_all_right_and_garbage_is_rescued_by_rules_not_counted_as_llm():
    def good(prompt):
        for i, t in enumerate(tp.TEXTS):
            if t in prompt:
                e = tp.EXPECTED[i]
                if e is None:
                    return "{}"
                if "blue" in t or "turn right" in t:
                    return "not json"
                return GOOD(int(next(s for s in e if "follow" in s).split("about ")[1].split(" m")[0]))
        return "OK"
    r = tp.evaluate("fake", good)
    assert r["of"] == 10 and r["valid_plans"] == 8
    assert r["straight_from_llm"] == 6                                     # the two the model failed were rescued by the rule parser
    assert r["correct"] >= 8                                               # rejects are right; rules rescue the rest
    junk = tp.evaluate("junk", lambda p: "not json")
    assert junk["straight_from_llm"] == 0
    assert "keep the current parser" in tp.recommend([junk])
    def boom(prompt):
        if "blue" in prompt:
            raise RuntimeError("crash")
        return "OK"
    assert any(x["source"] == "ERROR" for x in tp.evaluate("boom", boom)["rows"])
    perfect = {"model": "m", "correct": 10, "of": 10, "straight_from_llm": 8, "valid_plans": 8, "p50_s": 2.0}
    assert tp.recommend([perfect, {**perfect, "model": "n", "p50_s": 1.0}]).startswith("use n")
