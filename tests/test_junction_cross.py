import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_junction_cross as xc  # noqa: E402


def _scan(rng, hot_pos, hot_neg):
    yaw = [10.0 * i for i in range(36)]
    emb = np.zeros((36, 8)); lab_in = [100 <= y <= 150 for y in yaw]
    for i, f in enumerate(lab_in):
        emb[i, hot_pos if f else hot_neg] = 1
    emb += 0.05 * rng.standard_normal(emb.shape)
    return {"emb": emb / np.linalg.norm(emb, axis=1, keepdims=True), "yaw": yaw, "keep": [True] * 36, "ranges": [(100.0, 150.0)]}


def test_cross_runs_all_scorers_on_synthetic_scans():
    rng = np.random.default_rng(6)
    a, b = _scan(rng, 0, 1), _scan(rng, 0, 1)
    for kind in ("mean", "knn1", "knn3"):
        r = xc.cross(a, b, kind)
        assert r["tpr"] == 1.0 and r["fpr"] == 0.0 and r["scan_stop_in_range"], kind
