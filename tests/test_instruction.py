import json
import pytest
from vlnav.instruction import PlanError, decompose, decompose_rules

MAIN = ("Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard "
        "on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")
EXPECT = ["takeoff", "turn", "follow_road", "find", "find", "stop"]


def acts(p):
    return [g["action"] for g in p.subgoals]


def test_main_instruction_rules():
    p = decompose_rules(MAIN)
    assert acts(p) == EXPECT
    assert p.subgoals[1]["direction"] == "left" and p.subgoals[2]["distance_m"] == 120.0
    f = [g for g in p.subgoals if g["action"] == "find"]
    assert (f[0]["role"], f[0]["side"]) == ("landmark", "left") and (f[1]["role"], f[1]["side"]) == ("target", "right")
    assert all(x["color"] == "red" and x["object"] == "car" for x in f)


PARAPHRASES = [
    "Lift off, head left and keep going straight for roughly 120 m. A red car will be parked in a yard on the left. "
    "Then stop beside the red car on the right side of the road.",
    "Fly up, make a left turn, then follow the road about 120 meters. On your left you will see a red car, and then "
    "there is a red car on the right. Stop next to the one on the right.",
    "Take off. Turn left. Go forward 0.12 km. Pass the red car on the left, then halt at the red car parked on your right.",
]


@pytest.mark.parametrize("text", PARAPHRASES)
def test_paraphrases_same_structure(text):
    p = decompose_rules(text)
    assert acts(p)[:3] == EXPECT[:3] and acts(p)[-1] == "stop"
    assert p.subgoals[2]["distance_m"] == 120.0
    f = [g for g in p.subgoals if g["action"] == "find"]
    assert f[-1]["role"] == "target" and f[-1]["side"] == "right"


def test_long_comma_sentence_with_explicit_roles():
    p = decompose_rules("Go up, turn left at the start, fly down the road for approximately 130 metres, the red car on the left is "
                        "the landmark, the target is the red car on the right, stop beside it.")
    assert acts(p) == EXPECT and p.subgoals[2]["distance_m"] == 130.0
    f = [g for g in p.subgoals if g["action"] == "find"]
    assert (f[0]["role"], f[0]["side"], f[1]["role"], f[1]["side"]) == ("landmark", "left", "target", "right")


def test_a_distance_that_cannot_be_attached_is_refused():
    with pytest.raises(PlanError):
        decompose_rules("Take off, turn left, then the red car on the right is the destination, it is 80 metres away.")


def test_model_null_string_is_not_a_colour():
    bad = json.loads(json.dumps(GOOD)); bad["subgoals"][3]["color"] = "null"
    p = decompose(MAIN, lambda prompt: json.dumps(bad), rules_fallback=True)
    assert p.source == "rules(llm_rejected)" and acts(p) == EXPECT


def test_single_target_and_no_distance():
    p = decompose_rules("Take off, turn right, follow the road and stop next to the blue truck on the left.")
    assert acts(p) == ["takeoff", "turn", "follow_road", "find", "stop"]
    assert p.subgoals[2]["distance_m"] is None and p.subgoals[3]["role"] == "target"


def test_unusable_instruction_raises():
    with pytest.raises(PlanError):
        decompose_rules("Please fly somewhere nice and come back.")


def test_coordinates_are_not_accepted_as_a_goal():
    with pytest.raises(PlanError):
        decompose_rules("Fly to north 5.2 east -116.2 and land.")


GOOD = {"subgoals": [{"action": "takeoff"}, {"action": "turn", "direction": "left"},
                     {"action": "follow_road", "distance_m": 120},
                     {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
                     {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"},
                     {"action": "stop"}]}


def test_llm_valid_json_is_used():
    p = decompose(MAIN, lambda prompt: "Sure! " + json.dumps(GOOD))
    assert p.source == "llm" and acts(p) == EXPECT


def test_llm_garbage_falls_back():
    p = decompose(MAIN, lambda prompt: "I cannot do that", rules_fallback=True)
    assert p.source == "rules(llm_rejected)" and acts(p) == EXPECT


def test_llm_hallucinated_number_rejected():
    bad = json.loads(json.dumps(GOOD)); bad["subgoals"][2]["distance_m"] = 500
    p = decompose(MAIN, lambda prompt: json.dumps(bad), rules_fallback=True)
    assert p.source == "rules(llm_rejected)" and p.subgoals[2]["distance_m"] == 120.0


def test_llm_hallucinated_word_rejected():
    bad = json.loads(json.dumps(GOOD)); bad["subgoals"][4]["color"] = "blue"
    p = decompose(MAIN, lambda prompt: json.dumps(bad), rules_fallback=True)
    assert p.source == "rules(llm_rejected)"


def test_llm_plan_is_not_overridden_by_the_rule_parser():
    odd = {"subgoals": GOOD["subgoals"][:3] + [GOOD["subgoals"][4], GOOD["subgoals"][5]]}
    p = decompose(MAIN, lambda prompt: json.dumps(odd))                # no rule cross-check any more: an executable LLM plan stands
    assert p.source == "llm"


TAIL = ("You will pass a red car in a front yard on your left. Just after it, there is a red car parked beside the road on your right. "
        "Stop next to it.")
M1_TEXT = ("Take off and turn right onto the road. Follow it for about 100 metres, then turn right. Follow it for about 125 metres, "
           "then turn right. Follow it for about 120 metres, then turn right. Follow it for about 125 metres, then turn left. "
           "Follow it for about 100 metres. " + TAIL)


def test_multi_leg_route_keeps_its_order_and_exact_legs():
    p = decompose_rules(M1_TEXT)
    seq = [(g["action"], g.get("direction") or g.get("distance_m")) for g in p.subgoals if g["action"] in ("turn", "follow_road")]
    assert seq == [("turn", "right"), ("follow_road", 100.0), ("turn", "right"), ("follow_road", 125.0), ("turn", "right"),
                   ("follow_road", 120.0), ("turn", "right"), ("follow_road", 125.0), ("turn", "left"), ("follow_road", 100.0)]
    fr = [g for g in p.subgoals if g["action"] == "follow_road"]
    assert [bool(g.get("exact")) for g in fr] == [True, True, True, True, False]
    assert acts(p)[0] == "takeoff" and acts(p)[-3:] == ["find", "find", "stop"]


def test_single_leg_route_is_unchanged_by_the_multi_leg_rules():
    p = decompose_rules(MAIN)
    assert acts(p) == EXPECT and not any(g.get("exact") for g in p.subgoals)


def test_multi_leg_needs_a_distance_on_every_intermediate_leg():
    with pytest.raises(PlanError):
        decompose_rules("Take off, turn right, follow the road, then turn left. Follow it for about 50 metres. " + TAIL)


def test_llm_multi_leg_distances_are_checked_against_all_distances_in_the_text():
    good = {"subgoals": [{"action": "takeoff"}, {"action": "turn", "direction": "right"}, {"action": "follow_road", "distance_m": 100},
                         {"action": "turn", "direction": "left"}, {"action": "follow_road", "distance_m": 60},
                         {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
                         {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]}
    text = "Take off, turn right and follow the road for 100 metres, then turn left and follow it for 60 metres. " + TAIL
    p = decompose(text, lambda prompt: json.dumps(good))
    assert p.source == "llm" and p.subgoals[2].get("exact") is True and not p.subgoals[4].get("exact")
    bad = json.loads(json.dumps(good)); bad["subgoals"][4]["distance_m"] = 75
    assert decompose(text, lambda prompt: json.dumps(bad), rules_fallback=True).source == "rules(llm_rejected)"


def test_turn_angle_can_be_stated():
    p = decompose_rules("Take off and turn left 85 degrees onto the road. Follow it for about 50 metres, then turn right. Follow it for about 60 metres. " + TAIL)
    ang = [(g["direction"], g["degrees"]) for g in p.subgoals if g["action"] == "turn"]
    assert ang == [("left", 85.0), ("right", 90)]
    assert decompose(MAIN, lambda prompt: json.dumps(GOOD)).source == "llm"          # no stated angle: the LLM plan is still used


M1_NEW = ("Take off and turn right onto the road. Follow it for about 105 metres, then turn right. Follow it for about 130 metres, then turn right. "
          "Follow it for about 125 metres, then turn right. Follow it for about 130 metres, then turn left. Follow it for about 50 metres. " + TAIL)


def _plan(dists):
    sg = [{"action": "takeoff"}]
    turns = ["right", "right", "right", "right", "left"]
    for k, d in enumerate(dists):
        sg += [{"action": "turn", "direction": turns[k]}, {"action": "follow_road", "distance_m": d}]
    sg += [{"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
           {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]
    return {"subgoals": sg}


def test_llm_that_drops_the_last_leg_is_asked_again_not_overridden():
    answers = [json.dumps(_plan([105, 130, 125, 130, None])), json.dumps(_plan([105, 130, 125, 130, 50]))]
    prompts = []
    def ask(pr):
        prompts.append(pr); return answers[min(len(prompts) - 1, 1)]
    p = decompose(M1_NEW, ask)
    assert p.source == "llm" and len(prompts) == 2
    assert "50" in prompts[1] and "wrong" in prompts[1]                      # the validator's complaint is fed back to the model
    assert [g["distance_m"] for g in p.subgoals if g["action"] == "follow_road"] == [105, 130, 125, 130, 50]


def test_llm_that_keeps_failing_refuses_the_mission_instead_of_using_rules():
    with pytest.raises(PlanError):
        decompose(M1_NEW, lambda pr: json.dumps(_plan([105, 130, 125, 130, None])))


def test_llm_turn_angle_is_taken_from_the_model_and_checked_against_the_text():
    text = "Take off and turn left 85 degrees onto the road. Follow it for about 50 metres, then turn right. Follow it for about 60 metres. " + TAIL
    good = {"subgoals": [{"action": "takeoff"}, {"action": "turn", "direction": "left", "degrees": 85}, {"action": "follow_road", "distance_m": 50},
                         {"action": "turn", "direction": "right"}, {"action": "follow_road", "distance_m": 60},
                         {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
                         {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]}
    p = decompose(text, lambda pr: json.dumps(good))
    assert p.source == "llm" and [g["degrees"] for g in p.subgoals if g["action"] == "turn"] == [85.0, 90]


CLIMB_TEXT = ("Take off and turn right onto the road. Follow it for about 105 metres, then turn left. Follow it for about 100 metres. Climb 5 metres. " + TAIL)


def _climb_plan(with_climb=True, metres=5):
    sg = [{"action": "takeoff"}, {"action": "turn", "direction": "right"}, {"action": "follow_road", "distance_m": 105},
          {"action": "turn", "direction": "left"}]
    sg += [{"action": "follow_road", "distance_m": 100}]
    if with_climb:
        sg.append({"action": "climb", "metres": metres})
    sg += [
           {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
           {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]
    return {"subgoals": sg}


def test_climb_sentence_is_a_climb_subgoal_not_a_road_distance():
    p = decompose(CLIMB_TEXT, lambda pr: json.dumps(_climb_plan()))
    assert p.source == "llm"
    assert [(g["action"], g.get("metres") or g.get("distance_m")) for g in p.subgoals if g["action"] in ("climb", "follow_road")] == \
        [("follow_road", 105), ("follow_road", 100), ("climb", 5.0)]
    assert "climb 5 m" in p.describe()


def test_llm_that_forgets_the_climb_or_changes_it_is_asked_again():
    answers = [json.dumps(_climb_plan(False)), json.dumps(_climb_plan(True, 9)), json.dumps(_climb_plan())]
    n = []
    def ask(pr):
        n.append(pr); return answers[len(n) - 1]
    p = decompose(CLIMB_TEXT, ask)
    assert len(n) == 3 and p.source == "llm"


def test_rule_parser_reads_climb_and_descend_and_keeps_the_distances():
    p = decompose_rules(CLIMB_TEXT)
    assert [g["distance_m"] for g in p.subgoals if g["action"] == "follow_road"] == [105.0, 100.0]
    assert [g["metres"] for g in p.subgoals if g["action"] == "climb"] == [5.0]
    d = decompose_rules(CLIMB_TEXT.replace("Climb 5 metres.", "Descend 3 metres."))
    assert [g["metres"] for g in d.subgoals if g["action"] == "climb"] == [-3.0]


def test_climb_must_stay_where_the_instruction_puts_it():
    """N1-style: 'Follow it for about 70 metres. Climb 5 metres.' -> the small model tends to put the climb first (the whole leg at 10 m)."""
    text = "Take off and turn right onto the road. Follow it for about 70 metres. Climb 5 metres. A red car is parked beside the road on your left. Stop next to it."
    base = [{"action": "takeoff"}, {"action": "turn", "direction": "right"}]
    tail = [{"action": "find", "role": "target", "color": "red", "object": "car", "side": "left"}, {"action": "stop"}]
    wrong = {"subgoals": base + [{"action": "climb", "metres": 5}, {"action": "follow_road", "distance_m": 70}] + tail}
    right = {"subgoals": base + [{"action": "follow_road", "distance_m": 70}, {"action": "climb", "metres": 5}] + tail}
    seen = []
    def ask(pr):
        seen.append(pr); return json.dumps(wrong if len(seen) == 1 else right)
    p = decompose(text, ask)
    assert len(seen) == 2 and "wrong place" in seen[1]
    assert [g["action"] for g in p.subgoals if g["action"] in ("climb", "follow_road")] == ["follow_road", "climb"]
    with pytest.raises(PlanError):
        decompose(text, lambda pr: json.dumps(wrong))
