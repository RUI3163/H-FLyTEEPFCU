"""Executor + onboard-AI candidates: only meaningful observations are sent to the ground, with the sub-goal wording."""
import math

from vlnav.instruction import attach_phrases, decompose_rules
from vlnav.mission_exec import ExecCfg, MissionExecutor

MAIN = ("Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard "
        "on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")


def started(cfg=None):
    ex = MissionExecutor(attach_phrases(decompose_rules(MAIN)), cfg or ExecCfg(vlm_period_s=0.0))
    ex.start(0.0, 0.0, 0.0)
    yaw = 0.0
    for _ in range(400):
        a = ex.command(yaw, 0.0, 0.0)
        if a.kind != "turn":
            break
        yaw += a.yaw_rate * 0.05
    for d in (70.0, 75.0):                                           # into the search window (72 m)
        ex.command(yaw, d, 1.0)
    assert ex._phase == "find" and ex.goals[ex.i]["role"] == "landmark", ex._phase
    return ex, yaw


def blob(area=40, cx=0.2, cy=0.55, conf=0.8, age=3, tid=1):
    return {"area": area, "cx": cx, "cy": cy, "x": 100, "y": 250, "w": 60, "h": 40, "label": "car", "conf": conf, "colour": "red",
            "side": "left", "track_id": tid, "age": age}


def feed(ex, yaw, blobs, t, dist=80.0):
    ex.on_frame(blobs, dist, t, yaw)
    return ex.want_vlm(t)


def test_low_confidence_or_young_tracks_are_not_sent_at_the_seen_level():
    ex, yaw = started()
    t = 2.0
    for conf, age in ((0.2, 5), (0.9, 1)):                          # weak detector score; track too young
        for _ in range(3):
            t += 0.3
            assert feed(ex, yaw, [blob(conf=conf, age=age)], t) is None
    assert ex.tracker.state == "seen" and ex.n_gated >= 5          # the first frame of a level only builds the 2-frame persistence


def test_a_meaningful_candidate_is_sent_with_phrase_role_and_the_onboard_observation():
    ex, yaw = started()
    q = None
    for k in range(4):
        q = feed(ex, yaw, [blob()], 2.0 + 0.3 * k) or q
    assert q is not None
    assert q["phrase"] == "a red car in a front yard" and q["role"] == "landmark" and q["side"] == "left" and q["subgoal"] == ex.i
    assert q["candidate"]["track_id"] == 1 and q["candidate"]["label"] == "car" and q["region"] == "left_half"
    assert q["prompt"].startswith("Is there a red car parked beside the road")        # the generic baseline prompt stays available


def test_one_track_is_never_sent_more_than_the_budget():
    ex, yaw = started(ExecCfg(vlm_period_s=0.0, max_queries_per_track=3))
    sent = 0
    for k in range(20):
        t = 2.0 + 0.3 * k
        ex.on_frame([blob(area=300)], 80.0, t, yaw)                  # 'approaching' level from the start (area >= 150)
        q = ex.want_vlm(t)
        if q:
            sent += 1
            ex._query_out_t = None                                   # the ground answered at once
    assert sent == 3 and ex.n_gated > 0


def test_a_new_track_of_the_same_car_gets_its_own_budget():
    ex, yaw = started(ExecCfg(vlm_period_s=0.0, max_queries_per_track=1))
    got = []
    for k, tid in enumerate((1, 1, 2, 2)):
        t = 2.0 + 0.3 * k
        ex.on_frame([blob(area=300, tid=tid)], 80.0, t, yaw)
        q = ex.want_vlm(t)
        got.append(None if q is None else q["candidate"]["track_id"])
        ex._query_out_t = None
    assert got == [None, 1, 2, None]                                  # frame 0 only builds the tracker's 2-frame persistence


def test_red_blob_baseline_blobs_are_not_gated():
    """The baseline blobs carry no conf/age/track id: behaviour is exactly the old one (ask as soon as the car is 'seen')."""
    ex, yaw = started()
    q = None
    for k in range(3):
        q = feed(ex, yaw, [{"area": 40, "cx": 0.2, "cy": 0.55}], 2.0 + 0.3 * k) or q
    assert q is not None and q["candidate"]["area"] == 40 and ex.n_gated == 0 and not ex._onboard


def test_recogniser_event_records_the_detection_that_raised_the_level():
    ex, yaw = started()
    for k in range(3):
        feed(ex, yaw, [blob()], 2.0 + 0.3 * k)
    ev = [e for e in ex.events if e["kind"] == "recogniser_state"][0]
    assert ev["state"] == "seen" and ev["label"] == "car" and ev["track_id"] == 1 and ev["conf"] == 0.8 and ev["side"] == "left"
