"""Offline map annotation: pin the first intersection (X1) onto the map, in the map's odometry frame.

This is a MAP-BUILDING step (like the survey), not navigation: it uses the surveyed X1 once, offline, to say where the
landmark sits in the map. In flight the UAV never sees ground truth - it only gets the resulting odometry-frame
coordinates and goal nodes (same schema as m4_ground's grounding.json), so it must still localize visually and stop
by odometry + localizer + (optional) VLM evidence. Reports must label grounding_method = "map_annotation".
"""
from __future__ import annotations
import math
from typing import Dict, List, Sequence
import numpy as np


def _xy(nodes: Sequence[dict], key: str) -> np.ndarray:
    return np.array([n[key][:2] for n in nodes], float)


def annotate_x1(nodes: Sequence[dict], x1_gt_xy: Sequence[float], offset_radius_m: float = 25.0,
                goal_radius_m: float = 8.0) -> Dict:
    """X1 (surveyed, P0-relative GT) -> X1 in the odometry frame.

    Odometry drifts, so GT and odometry frames differ locally. The local offset (odo - gt) is the mean over map nodes
    within offset_radius_m of X1 (GT), and X1_odo = X1_gt + offset. Goal nodes = nearest node per root within
    goal_radius_m of X1_odo (passes are separate graph components, so each pass needs its own goal).
    """
    gt, odo = _xy(nodes, "gt"), _xy(nodes, "odo")
    x1 = np.asarray(x1_gt_xy, float)
    d = np.linalg.norm(gt - x1, axis=1)
    near = d <= offset_radius_m
    if not near.any():
        raise ValueError(f"no map node within {offset_radius_m} m of X1 (nearest {d.min():.1f} m): map does not cover X1")
    offset = (odo[near] - gt[near]).mean(axis=0)
    x1_odo = x1 + offset
    do = np.linalg.norm(odo - x1_odo, axis=1)
    goals: List[int] = []
    for root in sorted({n["root"] for n in nodes}):
        rows = [i for i, n in enumerate(nodes) if n["root"] == root]
        best = min(rows, key=lambda i: do[i])
        if do[best] <= goal_radius_m:
            goals.append(int(best))
    if not goals:
        raise ValueError(f"no node within {goal_radius_m} m of X1 in the odometry frame (nearest {do.min():.1f} m)")
    return {"goal_node_ids": [nodes[i]["id"] for i in goals], "goal_rows": goals,
            "centroid_map_xy": [float(x1_odo[0]), float(x1_odo[1])],
            "local_offset_odo_minus_gt_m": [float(offset[0]), float(offset[1])], "n_nodes_for_offset": int(near.sum()),
            "goal_dist_to_x1_odo_m": [round(float(do[i]), 2) for i in goals]}
