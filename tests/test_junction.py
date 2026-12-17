import os, sys
import numpy as np
import pytest
from vlnav.junction import JunctionConfirm, JunctionPrototype
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_build_junction_proto as bp  # noqa: E402


def _emb(n, hot, rng):
    v = np.zeros((n, 8)); v[:, hot] = 1; v += 0.05 * rng.standard_normal((n, 8))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_prototype_votes_and_roundtrips(tmp_path):
    rng = np.random.default_rng(1)
    emb = np.concatenate([_emb(6, 0, rng), _emb(10, 1, rng)]); lab = [1] * 6 + [-1] * 10
    p = JunctionPrototype.build(emb, lab)
    assert p.vote(_emb(1, 0, rng)[0]) and not p.vote(_emb(1, 1, rng)[0])
    p.save(str(tmp_path / "p.npz")); q = JunctionPrototype.load(str(tmp_path / "p.npz"))
    assert abs(p.score(emb[0]) - q.score(emb[0])) < 1e-9 and q.n_pos == 6 and q.n_neg == 10
    with pytest.raises(ValueError):
        JunctionPrototype.build(emb, [1] + [-1] * 15)


def test_confirm_needs_consecutive_votes_and_has_a_refractory_distance():
    c = JunctionConfirm(need=3, refractory_m=25.0)
    seq = [True, True, False, True, True, True]                       # a break resets the run
    out = [c.update(v, 0.1, 0.0) for v in seq]
    assert out == [False, False, False, False, False, True]
    assert not any(c.update(True, 0.1, d) for d in (5.0, 10.0, 20.0, 24.0))   # same junction, inside the refractory distance
    assert [c.update(True, 0.1, d) for d in (26.0, 27.0, 28.0)] == [False, False, True]   # a second junction after 25 m


def test_build_uses_the_midpoint_margin_and_skips_ground_frames():
    rng = np.random.default_rng(2)
    emb = np.concatenate([_emb(1, 3, rng), _emb(8, 0, rng), _emb(12, 1, rng)])
    yaw = [0.0] + [100.0 + 5 * i for i in range(8)] + [200.0 + 10.0 * i for i in range(12)]
    keep = [False] + [True] * 20
    p = bp.build(emb, yaw, [(100.0, 135.0)], 15.0, keep)
    assert p.n_pos == 8 and p.n_neg >= 2 and p.score(emb[1]) > p.margin > p.score(emb[-1])
