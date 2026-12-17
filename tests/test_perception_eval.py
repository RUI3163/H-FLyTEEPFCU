from vlnav.perception_eval import mission_row, runs, score_cue, side_cue, side_of_condition, summarise


def b(cx, area=300, cy=0.6):
    return {"area": area, "cx": cx, "cy": cy}


def test_side_cue_uses_the_executor_geometry():
    assert side_cue([b(0.2)], "left") and not side_cue([b(0.2)], "right")
    assert side_cue([b(0.8)], "right") and not side_cue([b(0.8)], "left")
    assert side_cue([b(0.2), b(0.8)], None) and not side_cue([], None)
    assert not side_cue([b(0.2, area=3)], "left")                                # below the 'seen' area


def test_runs_need_persistence():
    assert [list(r) for r in runs([0, 1, 0, 1, 1, 1, 0, 1])] == [[3, 4, 5]]


def test_score_cue_tpr_fpr_false_runs_first_cue_and_missed():
    path = [10, 20, 30, 40, 50, 60, 70, 80]
    labels = [-1, -1, -1, 0, 1, 1, 1, -1]
    cue = [False, True, True, False, False, True, True, True]                    # false run at 20-30, detects from 60, false at 80
    s = score_cue(path, cue, labels)
    assert s["n_pos"] == 3 and s["n_neg"] == 4 and s["tpr"] == 0.667 and s["fpr"] == 0.75
    assert s["false_detection_frames"] == 3 and s["false_detection_runs"] == 1 and s["false_at_path_m"] == [20.0, 30.0, 80.0]
    assert s["first_persistent_cue_m"] == 60.0 and s["positive_range_starts_m"] == 50.0 and s["missed"] is False
    m = score_cue(path, [False] * 8, labels)
    assert m["missed"] is True and m["tpr"] == 0.0 and m["first_persistent_cue_m"] is None
    single = score_cue(path, [False, False, False, False, True, False, True, False], labels)
    assert single["missed"] is True                                              # two isolated hits are not a persistent cue


def test_side_of_condition():
    assert side_of_condition("red_car_right_half", "right_half") == "right" and side_of_condition("x", "left_half") == "left"
    assert side_of_condition("red_car_full_frame", "full") is None


def report(ok=True, mode=None, calls=4, no=1, lat=60.0, failure=None):
    r = {"mission_verified_by_evidence": ok, "failure": failure, "events": [{"t": 60.0, "kind": "mission_end"}],
         "evaluation_ground_truth": {"reached_goal": ok, "distance_to_goal_m": 4.1 if ok else 13.0},
         "vlm": {"answers": [{"yes": True}] * (calls - no) + [{"yes": False}] * no}}
    if mode:
        r["perception"] = {"mode": mode, "latency_ms": {"total": {"median": lat, "p95": lat * 2}}, "red_blob_ms": {"median": 1.0, "p95": 2.0}}
        r["ground_link"] = {"queries": calls, "queries_per_min": calls, "yes": calls - no, "no": no, "withheld_by_gate": 7, "uplink_bytes": 20480, "mission_s": 60.0}
    return r


def test_mission_rows_work_for_old_and_new_reports_and_summarise():
    old = mission_row(report())                                                   # a report written before the onboard AI existed
    assert old["mode"] == "redblob" and old["perception_ms_median"] is None and old["vlm_calls"] == 4 and old["vlm_no"] == 1
    new = mission_row(report(mode="onboard-ai", calls=3, no=0))
    assert new["mode"] == "onboard-ai" and new["perception_ms_median"] == 60.0 and new["withheld_by_gate"] == 7 and new["uplink_kb"] == 20.0
    bad = mission_row(report(ok=False, failure="verification_failed"))
    s = summarise([old, bad])
    assert s["flights"] == 2 and s["success"] == 1 and s["verification_failed_flights"] == 1 and s["distance_mean_m_successes"] == 4.1
    assert s["vlm_calls_per_flight"] == 4.0


def test_nav_metrics_sr_osr_ne_spl():
    from vlnav.perception_eval import nav_metrics
    r = report()
    r["evaluation_ground_truth"].update(spawn_gt=[-1.0, 8.0], goal_n=6.0, goal_e=-127.5, radius_m=8.0)
    r["events"] = [{"t": 60.0, "kind": "mission_end", "route_m": 139.6}]
    m = nav_metrics(r)
    assert m["sr"] is True and m["osr"] is True and m["ne_m"] == 4.1 and m["shortest_m"] == 135.7 and m["spl"] == 0.972
    r["evaluation_ground_truth"]["path_length_m"] = 135.7
    assert nav_metrics(r)["spl"] == 1.0
    r["mission_verified_by_evidence"] = False                                     # arrived but not verified: not a success, SPL 0
    m = nav_metrics(r)
    assert m["sr"] is False and m["spl"] == 0.0 and m["osr"] is True
    r["evaluation_ground_truth"].update(distance_to_goal_m=13.0, reached_goal=False, closest_approach_m=5.0)
    assert nav_metrics(r)["osr"] is True                                          # passed within 8 m at some point
    s = summarise([mission_row(r)])
    assert s["SR"] == 0.0 and s["OSR"] == 1.0 and s["NE_m"] == 13.0


def _neg_report(failure, verified=False):
    return {"mission_verified_by_evidence": verified, "failure": failure, "perception": {"mode": "onboard-ai"},
            "evaluation_ground_truth": {"target_exists": False, "path_length_m": 91.0, "spawn_gt": [-1.0, 8.0]},
            "events": [{"kind": "mission_end", "route_m": 91.0, "t": 40.0}]}


def test_negative_search_is_scored_as_correct_rejection_not_as_success():
    from vlnav.perception_eval import mission_row, nav_metrics, summarise
    ok = nav_metrics(_neg_report("search_exhausted"))
    assert ok["correct_rejection"] is True and ok["false_positive"] is False and ok["sr"] is None and ok["spl"] is None
    assert nav_metrics(_neg_report("final_evidence_incomplete"))["correct_rejection"] is False          # stopped at something: not a clean rejection
    fp = nav_metrics(_neg_report(None, verified=True))
    assert fp["false_positive"] is True and fp["correct_rejection"] is False
    rows = [mission_row(_neg_report("search_exhausted")), mission_row(_neg_report("search_exhausted")), mission_row(_neg_report(None, True))]
    s = summarise(rows)
    assert s["negative_flights"] == 3 and s["CR"] == 0.67 and s["false_positives"] == 1 and s["SR"] is None


def test_spl_uses_the_instructed_route_length_when_the_scenario_gives_one():
    from vlnav.perception_eval import nav_metrics
    rep = {"mission_verified_by_evidence": True,
           "evaluation_ground_truth": {"reached_goal": True, "distance_to_goal_m": 3.0, "radius_m": 8.0, "goal_n": 6.0, "goal_e": -127.5,
                                       "spawn_gt": [-1.0, 8.0], "path_length_m": 640.0, "reference_path_m": 580.0}}
    m = nav_metrics(rep)
    assert m["shortest_m"] == 580.0 and m["spl"] == round(580.0 / 640.0, 3)
