"""Evaluation helpers for grounding quality (pure numpy; ground-truth distances are passed IN by the evaluator tool)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def auc(scores: np.ndarray, is_pos: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative); ties count 1/2. 0.5 = chance."""
    s, m = np.asarray(scores, float), np.asarray(is_pos, bool)
    p, n = s[m], s[~m]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    gt = (p[:, None] > n[None, :]).mean()
    eq = (p[:, None] == n[None, :]).mean()
    return float(gt + 0.5 * eq)


def prompt_set_report(scores: np.ndarray, d_gt: np.ndarray, near_m: float = 5.0, top_k: int = 10,
                      hit_m: float = 8.0) -> Dict[str, float]:
    order = np.argsort(-scores)
    near = d_gt <= near_m
    return {"auc_near_vs_rest": auc(scores, near),
            "top1_gt_dist_m": float(d_gt[order[0]]),
            f"top{top_k}_within_{hit_m:g}m": int((d_gt[order[:top_k]] <= hit_m).sum()),
            "best_rank_of_a_near_node": int(1 + np.where(near[order])[0][0]) if near.any() else -1,
            "base_rate_near": float(near.mean())}


def yes_rates(answers: Sequence[str], d_gt: Sequence[float], near_m: float = 5.0, far_m: float = 30.0) -> Dict[str, float]:
    a, d = np.array([x == "YES" for x in answers]), np.asarray(d_gt, float)
    nr, fr = d <= near_m, d >= far_m
    return {"yes_rate_near": float(a[nr].mean()) if nr.any() else float("nan"),
            "yes_rate_far": float(a[fr].mean()) if fr.any() else float("nan"),
            "n_near": int(nr.sum()), "n_far": int(fr.sum())}


def view_mask(gt_n, gt_e, gt_yaw, x1, road_heading_deg: float = 0.0, ahead_min: float = 0.0, ahead_max: float = 25.0,
              heading_tol_deg: float = 60.0) -> np.ndarray:
    """Nodes whose camera FACES along the road toward X1 and is `ahead_min..ahead_max` m short of it (so the junction is
    in front of the camera). Return-leg nodes (facing away) are excluded. Inputs: arrays of ground-truth n, e, yaw (rad)."""
    h = np.radians(road_heading_deg)
    u = np.array([np.cos(h), np.sin(h)])
    ahead = (x1[0] - np.asarray(gt_n)) * u[0] + (x1[1] - np.asarray(gt_e)) * u[1]
    dyaw = np.abs((np.asarray(gt_yaw) - h + np.pi) % (2 * np.pi) - np.pi)
    return (dyaw <= np.radians(heading_tol_deg)) & (ahead >= ahead_min) & (ahead <= ahead_max)


def yes_rates_by_group(answers: Sequence[str], is_pos: Sequence[bool]) -> Dict[str, float]:
    """Yes-rate on the positive group (junction ahead) vs the negative group. is_pos[i] says which group answer i is in."""
    a, m = np.array([x == "YES" for x in answers]), np.asarray(is_pos, bool)
    ypos = float(a[m].mean()) if m.any() else float("nan")
    yneg = float(a[~m].mean()) if (~m).any() else float("nan")
    return {"yes_rate_junction_ahead": ypos, "yes_rate_no_junction": yneg, "n_pos": int(m.sum()), "n_neg": int((~m).sum()),
            "separation": ypos - yneg}
