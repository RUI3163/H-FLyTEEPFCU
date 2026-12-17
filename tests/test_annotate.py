import numpy as np
import pytest
from vlnav.annotate import annotate_x1


def _nodes(offset=(2.0, -1.0), roots=(0, 1)):
    out, i = [], 0
    for r in roots:
        for k in range(30):
            gt = (k * 3.0, 0.5 * r)                        # road along north, 3 m spacing
            out.append({"id": i, "root": r, "gt": [gt[0], gt[1], 0.0], "odo": [gt[0] + offset[0], gt[1] + offset[1], 0.0]})
            i += 1
    return out


def test_x1_moves_into_odometry_frame_and_goal_per_root():
    nodes = _nodes()
    res = annotate_x1(nodes, (45.0, 0.0))
    assert np.allclose(res["centroid_map_xy"], [47.0, -1.0], atol=1e-6)               # gt + local offset
    assert np.allclose(res["local_offset_odo_minus_gt_m"], [2.0, -1.0], atol=1e-6)
    assert len(res["goal_node_ids"]) == 2                                              # one goal per pass/root
    assert all(d <= 3.0 for d in res["goal_dist_to_x1_odo_m"])


def test_map_not_covering_x1_raises():
    with pytest.raises(ValueError, match="does not cover"):
        annotate_x1(_nodes(), (500.0, 0.0))


def test_goal_radius_rejects_far_nodes():
    nodes = [n for n in _nodes() if n["gt"][0] < 20]
    with pytest.raises(ValueError):
        annotate_x1(nodes, (30.0, 0.0), offset_radius_m=25.0, goal_radius_m=3.0)
