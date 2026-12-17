import numpy as np

from vlnav.grounding import GroundingCfg, choose_goals, clip_scores, l2n, top_candidates


def test_clip_scores_contrast_beats_plain_when_negatives_match():
    pos = l2n(np.array([[1.0, 0.0]])); neg = l2n(np.array([[0.0, 1.0]]))
    img = l2n(np.array([[1.0, 0.1], [1.0, 1.0], [0.1, 1.0]]))
    s = clip_scores(img, pos, neg)
    assert list(np.argsort(-s)) == [0, 1, 2]
    assert clip_scores(img, pos, None)[1] > clip_scores(img, pos, None)[2]
    assert s[1] < clip_scores(img, pos, None)[1]                      # negatives pull the ambiguous view down


def test_top_candidates():
    assert top_candidates(np.array([0.1, 0.9, 0.5, 0.7]), 3) == [1, 3, 2]


def _map():
    # 3 passes x 21 nodes along a 100 m road (x = 5*i), small per-pass odometry offsets
    xs = np.tile(np.arange(21) * 5.0, 3)
    xy = np.stack([xs + np.repeat([0.0, 1.0, -1.0], 21), np.zeros(63)], 1)
    root = np.repeat([0, 1, 2], 21)
    return xy, root


def test_choose_goals_one_per_pass_nearest_centroid():
    xy, root = _map()
    scores = np.zeros(63); true_rows = [14, 21 + 14, 42 + 14]        # intersection ~ x = 70 in every pass
    scores[true_rows] = [0.9, 0.8, 0.7]
    r = choose_goals(scores, xy, root, lambda row: True, top_k=3)
    assert r.verified and sorted(r.goal_rows) == sorted(true_rows) and set(r.verdicts.values()) == {"YES"}
    assert len(r.goal_rows) == 3 and [int(root[g]) for g in r.goal_rows] == [0, 1, 2]


def test_vlm_no_removes_a_wrong_candidate():
    xy, root = _map()
    scores = np.zeros(63); scores[[14, 21 + 14]] = [0.9, 0.8]; scores[5] = 0.85    # node 5 (x=25) is a CLIP false positive
    r = choose_goals(scores, xy, root, lambda row: row != 5, top_k=3)
    assert r.verdicts[5] == "NO" and r.verified
    assert all(abs(xy[g, 0] - 70.0) < 3.0 for g in r.goal_rows)


def test_all_no_falls_back_to_clip_top1_unverified():
    xy, root = _map()
    scores = np.zeros(63); scores[14] = 1.0
    r = choose_goals(scores, xy, root, lambda row: False, top_k=3)
    assert not r.verified and abs(xy[r.goal_rows[0], 0] - 70.0) < 3.0


def test_far_yes_outlier_is_ignored():
    xy, root = _map()
    scores = np.zeros(63); scores[14] = 1.0; scores[2] = 0.9               # x=10 is 60 m from x=70
    r = choose_goals(scores, xy, root, lambda row: True, top_k=2, max_spread_m=15.0)
    assert all(abs(xy[g, 0] - 70.0) < 3.0 for g in r.goal_rows)
