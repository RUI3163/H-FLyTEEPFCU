"""Whole mission with the onboard AI (fake detector on the fake simulator) and the ground link; baseline vs onboard on the same world."""
import asyncio
import json
import os

import cv2
import numpy as np

from tests.test_mission_flight import MAIN, FakeGT, FakeSim
from vlnav.config import Config
from vlnav.mission_exec import ExecCfg
from vlnav.mission_flight import run
from vlnav.onboard import ListBackend, OnboardPerception, RawDet
from vlnav.vlm_worker import VLMClient, VLMCfg

EX = dict(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
GOAL = {"n": 3.5, "e": -127.5, "radius_m": 8.0}


def red_box_detector(label="car", conf=0.9, min_px=30):
    """Stands in for YOLO on the fake world: every red rectangle is a vehicle detection."""
    def f(bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = (((hsv[..., 0] <= 8) | (hsv[..., 0] >= 172)) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 70)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        return [RawDet(label, conf, float(st[i, 0]), float(st[i, 1]), float(st[i, 0] + st[i, 2]), float(st[i, 1] + st[i, 3]))
                for i in range(1, n) if st[i, 4] >= min_px]
    return f


def fly(tmp, onboard=None, prompt="generic", crop="half"):
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    try:
        return asyncio.run(run(cfg, str(tmp), MAIN, "test", 1.0, 10.0, GOAL, ExecCfg(**EX), max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                               onboard=onboard, ground_prompt=prompt, ground_crop=crop))
    finally:
        vlm.stop()


def test_baseline_and_onboard_both_complete_the_mission_and_report_the_comparison_fields(tmp_path):
    base = fly(tmp_path / "base")
    ob = OnboardPerception(ListBackend(red_box_detector()))
    new = fly(tmp_path / "new", ob, "semantic", "box")
    for r in (base, new):
        assert r["mission_verified_by_evidence"], (r["failure"], r["events"][-4:])
        assert [e["role"] for e in r["events"] if e["kind"] == "condition_confirmed"] == ["landmark", "target"]
        assert r["evaluation_ground_truth"]["reached_goal"]
    assert base["perception"]["mode"] == "redblob" and new["perception"]["mode"] == "onboard-ai"
    p = new["perception"]
    assert p["frames"] > 10 and p["latency_ms"]["total"]["median"] is not None and p["tracks"] >= 2
    assert abs(sum(p["agreement_red_blob_vs_onboard"].values()) - p["frames"]) <= 1 and p["agreement_red_blob_vs_onboard"]["both"] > 0
    assert base["perception"]["red_blob_ms"]["median"] is not None
    g = new["ground_link"]
    assert g["prompt_mode"] == "semantic" and g["crop_mode"] == "box" and g["queries"] >= 4 and g["yes"] == g["queries"] - g["no"]
    assert g["uplink_bytes"] > 0 and g["queries_per_min"] > 0 and base["ground_link"]["prompt_mode"] == "generic"


def test_onboard_run_writes_the_message_log_and_events_for_the_video(tmp_path):
    new = fly(tmp_path, OnboardPerception(ListBackend(red_box_detector())), "semantic", "box")
    lines = [json.loads(x) for x in open(os.path.join(str(tmp_path), "ground_link.jsonl"))]
    cands = [x for x in lines if x["kind"] == "candidate"]
    assert cands and all(c["observation"]["label"] == "car" and c["crop"] == "box" and "front yard" in c["phrase"] or "beside the road" in c["phrase"] for c in cands)
    assert {"landmark", "target"} <= {c["role"] for c in cands} and any(x["kind"] == "verdict" for x in lines)
    kinds = [e["kind"] for e in new["events"]]
    assert "ground_query" in kinds and "ground_verdict" in kinds
    plan = json.load(open(os.path.join(str(tmp_path), "plan.json")))
    assert [g.get("phrase") for g in plan["subgoals"] if g["action"] == "find"] == ["a red car in a front yard", "a red car parked beside the road"]
    assert os.path.getsize(os.path.join(str(tmp_path), "mission.mp4")) > 0


def test_red_things_that_are_not_vehicles_are_ignored_and_nothing_is_sent_to_the_ground(tmp_path):
    ob = OnboardPerception(ListBackend(red_box_detector(label="fire hydrant")))
    r = fly(tmp_path, ob, "semantic", "box")
    assert not r["mission_verified_by_evidence"] and r["failure"] == "search_exhausted"
    assert r["ground_link"]["queries"] == 0
    assert r["perception"]["agreement_red_blob_vs_onboard"]["blob_only"] > 0          # the colour blob would have fired
    base = fly(tmp_path / "b")
    assert base["ground_link"]["queries"] > 0                                          # while the baseline asks the VLM about them


def test_a_low_confidence_detector_is_only_asked_about_once_the_car_is_approached(tmp_path):
    """conf 0.28 passes the detector floor (0.25) but not the candidate gate (0.30): at the 'seen' level nothing is sent;
    once the car is large ('approaching') the level itself is the evidence and the ground is asked."""
    ob = OnboardPerception(ListBackend(red_box_detector(conf=0.28)), min_conf=0.25)
    r = fly(tmp_path, ob, "semantic", "box")
    ev = r["events"]
    assert r["ground_link"]["withheld_by_gate"] > 0 and r["mission_verified_by_evidence"], (r["failure"], ev[-3:])
    first = next(i for i, e in enumerate(ev) if e["kind"] == "ground_query")
    assert any(e["kind"] == "recogniser_state" and e["state"] in ("approaching", "stop") and e["subgoal"] == ev[first]["subgoal"] for e in ev[:first])
    full = fly(tmp_path / "hi", OnboardPerception(ListBackend(red_box_detector(conf=0.9))), "semantic", "box")
    assert full["ground_link"]["withheld_by_gate"] <= r["ground_link"]["withheld_by_gate"]
