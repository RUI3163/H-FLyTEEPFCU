"""Ground link: prompts, crops, message log, verdicts, stale requests. Uses a fake VLM client (no model)."""
import json
import types

import numpy as np

from vlnav.ground_link import GroundLink, context_crop
from vlnav.instruction import attach_phrases, decompose_rules
from vlnav.vlm_worker import VLMKind

MAIN = ("Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard "
        "on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")


class FakeVLM:
    def __init__(self, answer="YES", stale=False):
        self.answer, self.stale, self.sent, self._res = answer, stale, [], {}

    def submit(self, kind, payload, key="", ttl_s=60.0):
        self.sent.append((kind, payload, key, ttl_s)); rid = len(self.sent)
        if not self.stale:
            self._res[rid] = types.SimpleNamespace(answer=self.answer, error=None, backend="fake", latency_s=0.5)
        return rid

    def result(self, rid):
        return self._res.get(rid)

    def is_stale(self, rid):
        return self.stale


CAND = {"label": "car", "conf": 0.81, "colour": "red", "side": "left", "track_id": 3, "age": 4, "cx": 0.2, "cy": 0.6,
        "x": 100, "y": 250, "w": 60, "h": 40, "area": 900}


def query(cand=CAND):
    plan = attach_phrases(decompose_rules(MAIN))
    g = plan.subgoals[3]
    return {"region": "left_half", "key": "cond3", "prompt": "Is there a red car parked beside the road? Answer YES or NO.",
            "candidate": cand, "phrase": g["phrase"], "role": g["role"], "side": g["side"], "colour": "red", "object": "car", "subgoal": 3}


def frame():
    return np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)


def test_context_crop_is_centred_clipped_and_inside_the_frame():
    img = frame()
    c = context_crop(img, (100, 250, 60, 40))
    assert c.shape[0] == c.shape[1] == 180                       # 3 x the larger side
    c = context_crop(img, (0, 0, 10, 10))                       # tiny box in the corner: min side, shifted inside
    assert c.shape[:2] == (160, 160)
    c = context_crop(img, (600, 440, 100, 100))
    assert c.shape[0] == c.shape[1] == 300 and c.shape[0] <= 480


def test_semantic_prompt_carries_the_instruction_phrase_and_the_onboard_observation():
    link = GroundLink(FakeVLM(), "semantic", "box")
    msg = link.send(query(), frame(), 1.0)
    kind, payload, key, ttl = link.vlm.sent[0]
    assert kind is VLMKind.GROUNDING and key == "cond3" and payload["rgb"].shape[:2] == (180, 180)
    p = payload["prompt"]
    assert "a red car in a front yard" in p and "red car" in p and "left side" in p and p.endswith("Answer YES or NO.")
    assert msg["crop"] == "box" and msg["observation"]["track_id"] == 3 and msg["bytes"] > 300


def test_generic_half_reproduces_the_baseline_request():
    link = GroundLink(FakeVLM(), "generic", "half")
    link.send(query(), frame(), 1.0)
    _, payload, _, _ = link.vlm.sent[0]
    assert payload["prompt"] == "Is there a red car parked beside the road? Answer YES or NO." and payload["rgb"].shape[:2] == (480, 320)


def test_box_crop_falls_back_to_the_half_image_without_a_detection():
    link = GroundLink(FakeVLM(), "semantic", "box")
    link.send(query(cand=None), frame(), 1.0)
    _, payload, _, _ = link.vlm.sent[0]
    assert payload["rgb"].shape[:2] == (480, 320) and payload["prompt"].startswith("Is there a red car")


def test_verdict_stats_and_log(tmp_path):
    log = str(tmp_path / "ground_link.jsonl")
    link = GroundLink(FakeVLM("YES"), "semantic", "box", log_path=log)
    assert link.poll(0.5) is None and not link.busy
    link.send(query(), frame(), 1.0)
    assert link.busy
    v = link.poll(1.5)
    assert v["yes"] is True and v["backend"] == "fake" and not link.busy and link.last_verdict is v
    link.vlm.answer = "NO"
    link.send(query(), frame(), 2.0); v2 = link.poll(2.5)
    assert v2["yes"] is False
    st = link.stats(60.0)
    assert st["queries"] == 2 and st["yes"] == 1 and st["no"] == 1 and st["queries_per_min"] == 2.0
    assert st["uplink_bytes"] > 0 and st["downlink_bytes"] > 0 and st["round_trip_s"]["median"] >= 0
    link.close()
    lines = [json.loads(x) for x in open(log)]
    assert [x["kind"] for x in lines] == ["candidate", "verdict", "candidate", "verdict"]


def test_stale_request_is_dropped_and_counted():
    link = GroundLink(FakeVLM(stale=True), "generic", "half")
    link.send(query(), frame(), 1.0)
    assert link.poll(2.0) is None and not link.busy and link.n_stale == 1 and link.n_yes == link.n_no == 0


def test_error_counts_as_no_like_the_baseline_loop():
    vlm = FakeVLM()
    link = GroundLink(vlm, "generic", "half")
    link.send(query(), frame(), 1.0)
    vlm._res[1] = types.SimpleNamespace(answer=None, error="boom", backend="rule", latency_s=0.0)
    assert link.poll(2.0)["yes"] is False


def test_bad_modes_are_rejected():
    import pytest
    with pytest.raises(ValueError):
        GroundLink(FakeVLM(), "fancy", "box")
