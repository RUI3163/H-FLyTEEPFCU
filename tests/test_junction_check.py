import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_junction_check as jc  # noqa: E402
from vlnav.junction import JunctionPrototype


def _e(n, hot, rng):
    v = np.zeros((n, 8)); v[:, hot] = 1; v += 0.05 * rng.standard_normal((n, 8))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_evaluate_reports_misses_false_alarms_and_the_scan_stop():
    rng = np.random.default_rng(3)
    P = JunctionPrototype.build(np.concatenate([_e(5, 0, rng), _e(8, 1, rng)]), [1] * 5 + [-1] * 8)
    yaw = [10.0 * i for i in range(36)]
    inj = [i for i, y in enumerate(yaw) if 100 <= y <= 150]
    emb = _e(36, 1, rng)
    emb[inj] = _e(len(inj), 0, rng)
    emb[2] = _e(1, 0, rng)[0]                                         # one false alarm at 20 deg (an isolated look-alike)
    emb[inj[0]] = _e(1, 1, rng)[0]                                    # one missed junction frame at 100 deg
    r = jc.evaluate(P, emb, yaw, [(100.0, 150.0)], 15.0, 3)
    assert r["false_yaw"] == [20.0] and r["missed_yaw"] == [100.0] and r["tpr"] == 0.833
    assert r["scan_stops_at_yaw"] == 130.0 and r["scan_stop_in_range"]   # the isolated false alarm never reaches 3 in a row


def test_replay_counts_frames_at_one_heading_as_one_step():
    rng = np.random.default_rng(4)
    P = JunctionPrototype.build(np.concatenate([_e(5, 0, rng), _e(8, 1, rng)]), [1] * 5 + [-1] * 8)
    yaw = [100.0, 100.0, 100.0, 100.0, 120.0, 140.0]                  # four frames at the same heading, then two real steps
    emb = _e(6, 0, rng)
    assert jc.evaluate(P, emb, yaw, [(95.0, 145.0)], 15.0, 3, dedup_deg=5.0)["scan_stops_at_yaw"] == 140.0
    assert jc.evaluate(P, emb, yaw, [(95.0, 145.0)], 15.0, 3, dedup_deg=0.0)["scan_stops_at_yaw"] == 100.0


def test_knn_scorer_beats_the_mean_on_a_two_view_junction():
    from vlnav.junction import KnnJunction
    rng = np.random.default_rng(5)
    d = 12
    def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
    va, vb, vn = np.eye(d)[0], np.eye(d)[1], (np.eye(d)[0] + np.eye(d)[1])      # two junction views; a negative between them
    pos = unit(np.concatenate([va + 0.03 * rng.standard_normal((6, d)), vb + 0.03 * rng.standard_normal((6, d))]))
    neg = unit(vn + 0.03 * rng.standard_normal((10, d)) + 0.0)
    emb = np.concatenate([pos, neg]); lab = [1] * 12 + [-1] * 10
    K = KnnJunction.build(emb, lab, k=1)
    assert K.vote(unit(va + 0.03 * rng.standard_normal(d))) and K.vote(unit(vb + 0.03 * rng.standard_normal(d)))
    assert not K.vote(neg[0])
