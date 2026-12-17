import numpy as np

from vlnav.grounding_eval import auc, prompt_set_report, yes_rates


def test_auc_perfect_chance_and_ties():
    pos = np.array([True, True, False, False])
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), pos) == 1.0
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), pos) == 0.0
    assert auc(np.ones(4), pos) == 0.5
    assert np.isnan(auc(np.ones(3), np.zeros(3, bool)))


def test_prompt_set_report():
    d = np.array([1.0, 2.0, 40.0, 50.0, 60.0]); s = np.array([0.1, 0.9, 0.8, 0.2, 0.3])
    r = prompt_set_report(s, d, near_m=5.0, top_k=2, hit_m=8.0)
    assert r["top1_gt_dist_m"] == 2.0 and r["top2_within_8m"] == 1 and r["best_rank_of_a_near_node"] == 1
    assert abs(r["base_rate_near"] - 0.4) < 1e-9 and abs(r["auc_near_vs_rest"] - 0.5) < 1e-9


def test_yes_rates():
    r = yes_rates(["YES", "NO", "NO", "YES"], [1.0, 3.0, 40.0, 50.0])
    assert r == {"yes_rate_near": 0.5, "yes_rate_far": 0.5, "n_near": 2, "n_far": 2}


def test_view_mask_excludes_return_leg_and_far_nodes():
    from vlnav.grounding_eval import view_mask
    x1 = (70.0, 0.0)
    n = np.array([60.0, 60.0, 80.0, 20.0, 69.0])             # north positions
    e = np.zeros(5)
    yaw = np.array([0.0, np.pi, 0.0, 0.0, 0.2])               # facing north, facing south (return leg), ...
    m = view_mask(n, e, yaw, x1, road_heading_deg=0.0, ahead_min=0.0, ahead_max=25.0)
    assert list(m) == [True, False, False, False, True]       # past X1 / too far / facing away are excluded


def test_parse_yes_no_tolerates_markup_and_raw_text():
    from vlnav.vlm_worker import parse_yes_no
    for t in ("**Yes**", '"Yes."', "yes, there is", "\nYES"):
        assert parse_yes_no(t) == "YES"
    for t in ("No", "Maybe yes", "", "…"):
        assert parse_yes_no(t) == "NO"


def test_yes_rates_by_group():
    from vlnav.grounding_eval import yes_rates_by_group
    r = yes_rates_by_group(["YES", "YES", "NO", "NO", "YES", "NO"], [True, True, True, False, False, False])
    assert abs(r["yes_rate_junction_ahead"] - 2 / 3) < 1e-9 and abs(r["yes_rate_no_junction"] - 1 / 3) < 1e-9
    assert abs(r["separation"] - 1 / 3) < 1e-9 and (r["n_pos"], r["n_neg"]) == (3, 3)
