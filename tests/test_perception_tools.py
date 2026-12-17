"""The comparison tools on a synthetic labelled run (fake detector, fake VLM): no models, no simulator."""
import importlib.util
import json
import os

import cv2
import numpy as np

from vlnav.onboard import ListBackend, OnboardPerception, RawDet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", name + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


MAIN = ("Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard "
        "on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")
CONDS = {"red_car_right_half": {"region": "right_half", "positive": [[95, 122]], "margin_m": 8},
         "red_car_left_half": {"region": "left_half", "positive": [[105, 122]], "margin_m": 8}}


def world():
    """frames every 5 m from 50 to 130 m: left car 100-125 m, right car 90-125 m, plus a red roof (not a car) at 60-70 m."""
    metas, frames = [], []
    for p in range(50, 131, 5):
        img = np.full((480, 640, 3), (120, 125, 120), np.uint8)
        if 100 <= p <= 125:
            img[260:300, 100:170] = (30, 30, 200)
        if 90 <= p <= 125:
            img[300:350, 460:560] = (30, 30, 200)
        if 60 <= p <= 70:
            img[100:140, 450:500] = (30, 30, 200)
        metas.append({"stem": f"f{p}", "path_m": float(p)}); frames.append(img)
    return metas, frames


def detector(bgr):
    out = []
    if (bgr[280, 130] == (30, 30, 200)).all():
        out.append(RawDet("car", 0.9, 100, 260, 170, 300))
    if (bgr[320, 500] == (30, 30, 200)).all():
        out.append(RawDet("car", 0.9, 460, 300, 560, 350))
    return out                                                                     # the red roof is not a car


def test_compare_shows_fewer_false_detections_for_the_onboard_ai_and_counts_vlm_calls():
    tool = load("t_perception_compare")
    metas, frames = world()
    asked = []

    def ask(img, prompt, key):
        asked.append((img.shape[:2], prompt)); return "YES"
    rep = tool.compare(metas, frames, CONDS, OnboardPerception(ListBackend(detector)), MAIN, ask)
    right = rep["conditions"]["red_car_right_half"]["methods"]
    assert right["redblob"]["cue"]["false_detection_runs"] >= 1                  # the red roof fires the colour recogniser
    assert right["onboard"]["cue"]["false_detection_runs"] == 0 and right["onboard"]["cue"]["tpr"] == 1.0
    assert right["onboard"]["cue"]["missed"] is False and right["onboard"]["cue"]["first_persistent_cue_m"] == 95.0
    assert right["redblob"]["vlm"]["vlm_calls"] > right["onboard"]["vlm"]["vlm_calls"]      # fewer ground queries
    left = rep["conditions"]["red_car_left_half"]["methods"]["onboard"]
    assert left["cue"]["tpr"] == 1.0 and left["vlm"]["fpr"] == 0.0
    shapes = {s for s, _ in asked}
    assert (480, 320) in shapes and any(s[0] == s[1] for s in shapes)             # baseline: half image; onboard: square crop around the box
    assert any("front yard" in p for _, p in asked) and any(p.startswith("Is there a red car parked") for _, p in asked)
    assert rep["latency_ms"]["redblob"]["median"] >= 0 and rep["latency_ms"]["onboard"]["median"] >= 0
    tool.show(rep)


def test_compare_missions_groups_old_and_new_reports(tmp_path):
    tool = load("t_compare_missions")

    def rep(mode, ok, calls):
        r = {"mission_verified_by_evidence": ok, "failure": None if ok else "verification_failed", "events": [{"t": 60.0, "kind": "mission_end"}],
             "evaluation_ground_truth": {"reached_goal": ok, "distance_to_goal_m": 4.0 if ok else 13.0},
             "vlm": {"answers": [{"yes": True}] * calls}}
        if mode:
            r["perception"] = {"mode": mode, "latency_ms": {"total": {"median": 70.0, "p95": 90.0}}}
            r["ground_link"] = {"queries": calls, "queries_per_min": calls, "yes": calls, "no": 0, "withheld_by_gate": 3, "uplink_bytes": 4096, "mission_s": 60.0}
        return r
    for name, r in (("a", rep(None, True, 12)), ("b", rep(None, False, 5)), ("c", rep("onboard-ai", True, 4)), ("d", rep("onboard-ai", True, 5))):
        os.makedirs(tmp_path / name); json.dump(r, open(tmp_path / name / "mission_report.json", "w"))
    res = tool.build(tool.collect([str(tmp_path / "*")]))
    assert set(res) == {"redblob", "onboard-ai"} and res["redblob"]["summary"]["flights"] == 2 and res["onboard-ai"]["summary"]["success"] == 2
    md = tool.table(res)
    assert "Red blob + VLM" in md and "YOLO + colour + VLM" in md and "2 of 2" in md and "1 of 2" in md


def test_yolo_check_reports_detections_and_writes_a_sheet(tmp_path):
    tool = load("t_yolo_check")
    metas, frames = world()
    ob = OnboardPerception(ListBackend(detector))
    rep = tool.check(frames[:8], [f"{m['path_m']:.0f} m" for m in metas[:8]], ob, str(tmp_path / "s.png"), cols=4)
    assert rep["summary"]["frames"] == 8 and os.path.getsize(tmp_path / "s.png") > 0
