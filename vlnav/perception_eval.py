"""Comparison of the two perception front-ends (red blob vs onboard AI) on labelled frames, and of whole missions.
Pure logic: no models, no simulator. The tools in tools/ feed it.

Definitions (stated in the report):
  cue            what the executor's recogniser would see on that frame for the side of a condition (same geometry rules: redcar.pick)
  false detection  a cue on a frame that is clearly outside the labelled positive range (label -1); counted per frame and as
                   *runs* (>= 2 consecutive false frames, which is what the tracker's persistence would actually act on)
  missed landmark  no persistent cue (>= 2 consecutive frames) anywhere inside the labelled positive range
  TPR / FPR      share of positive / negative frames with a cue"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .redcar import RedCarCfg, pick


def side_cue(blobs: Sequence[Dict], side: Optional[str]) -> bool:
    """True if the executor's recogniser would hold a candidate for `side` (None = either side)."""
    sides = ("left", "right") if side is None else (side,)
    return any(pick(blobs, RedCarCfg.for_side(s)) is not None for s in sides)


def runs(flags: Sequence[bool], min_len: int = 2) -> List[range]:
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                out.append(range(start, i))
            start = None
    return out


def score_cue(path_m: Sequence[float], cue: Sequence[bool], labels: Sequence[int], persist: int = 2) -> Dict:
    """labels: +1 positive, -1 negative, 0 ignored (vlnav.conditions.label_frames)."""
    pos = [c for c, l in zip(cue, labels) if l == 1]
    neg = [c for c, l in zip(cue, labels) if l == -1]
    # persistence is judged on the frames that are labelled (ignored frames break a run)
    lab_cue = [bool(c) and l != 0 for c, l in zip(cue, labels)]
    pos_runs = [r for r in runs([c and l == 1 for c, l in zip(cue, labels)], persist)]
    neg_runs = [r for r in runs([c and l == -1 for c, l in zip(cue, labels)], persist)]
    first = path_m[pos_runs[0][0]] if pos_runs else None
    p_pos = [p for p, l in zip(path_m, labels) if l == 1]
    return {"n_pos": len(pos), "n_neg": len(neg),
            "tpr": None if not pos else round(sum(pos) / len(pos), 3), "fpr": None if not neg else round(sum(neg) / len(neg), 3),
            "false_detection_frames": sum(neg), "false_detection_runs": len(neg_runs),
            "false_at_path_m": [round(path_m[i], 1) for i, (c, l) in enumerate(zip(cue, labels)) if c and l == -1],
            "missed": len(pos_runs) == 0 and len(pos) > 0,
            "first_persistent_cue_m": None if first is None else round(first, 1),
            "positive_range_starts_m": None if not p_pos else round(min(p_pos), 1),
            "cue_frames": int(sum(lab_cue))}


def side_of_condition(name: str, region: str) -> Optional[str]:
    r = (region or name).lower()
    return "left" if "left" in r else "right" if "right" in r else None


def nav_metrics(rep: Dict) -> Dict:
    """Standard VLN metrics for one flight (as in UAV E-Nav, IEEE JSTARS 2026): SR, OSR, NE, SPL.
      SR   reached the goal radius AND the mission was verified by evidence (stricter than 'physically arrived')
      OSR  the UAV came within the goal radius at any moment (oracle success)
      NE   navigation error: final distance to the goal (m)
      SPL  SR * shortest / max(flown, shortest); shortest = straight line spawn -> goal (this road is straight)
    Flown length: ground-truth path length when the report has it; otherwise the odometry route length at mission end."""
    gt = rep.get("evaluation_ground_truth") or {}
    if gt.get("target_exists") is False:
        # negative-search flight: the instructed target does not exist. The right outcome is a clean "not found"
        # (search window exhausted) without ever claiming success; a verified success here is a false positive.
        flown = gt.get("path_length_m")
        if flown is None:
            flown = next((e.get("route_m") for e in reversed(rep.get("events", [])) if e.get("kind") == "mission_end"), None)
        verified = bool(rep.get("mission_verified_by_evidence"))
        return {"sr": None, "osr": None, "ne_m": None, "spl": None, "shortest_m": None, "flown_m": flown, "target_exists": False,
                "correct_rejection": (not verified) and rep.get("failure") == "search_exhausted", "false_positive": verified}
    ne, rad = gt.get("distance_to_goal_m"), gt.get("radius_m")
    sr = bool(gt.get("reached_goal")) and bool(rep.get("mission_verified_by_evidence"))
    close = gt.get("closest_approach_m", ne)
    osr = None if close is None or rad is None else bool(close <= rad)
    sp = gt.get("spawn_gt")
    shortest = gt.get("reference_path_m")                      # the length of the instructed route (a scenario field), when it is not a straight line
    if shortest is None:
        shortest = None if not sp or "goal_n" not in gt else math.hypot(gt["goal_n"] - sp[0], gt["goal_e"] - sp[1])
    flown = gt.get("path_length_m")
    if flown is None:
        flown = next((e.get("route_m") for e in reversed(rep.get("events", [])) if e.get("kind") == "mission_end"), None)
    spl = None if shortest is None or not flown else round((shortest / max(flown, shortest)) if sr else 0.0, 3)
    return {"sr": sr, "osr": osr, "ne_m": ne, "spl": spl, "shortest_m": None if shortest is None else round(shortest, 1), "flown_m": flown,
            "target_exists": True, "correct_rejection": None, "false_positive": None}


def mission_row(rep: Dict) -> Dict:
    """One mission_report.json -> the comparison fields. Works for reports written before the onboard AI existed (no 'perception' key)."""
    ev = rep.get("events", [])
    gt = rep.get("evaluation_ground_truth", {})
    p = rep.get("perception") or {}
    g = rep.get("ground_link") or {}
    ans = (rep.get("vlm") or {}).get("answers", [])
    dur = g.get("mission_s") or max((e["t"] for e in ev), default=0.0)
    n_ans = len(ans)
    has_lat = p.get("mode") in ("onboard-ai", "enav-clip")             # both report latency_ms.total (the E-Nav-style baseline: one CLIP look)
    lat = (p.get("latency_ms") or {}).get("total", {}).get("median") if has_lat else (p.get("red_blob_ms") or {}).get("median")
    p95 = (p.get("latency_ms") or {}).get("total", {}).get("p95") if has_lat else (p.get("red_blob_ms") or {}).get("p95")
    nav = nav_metrics(rep)
    return {"mode": p.get("mode", "redblob"), "success": bool(gt.get("reached_goal")), "verified": bool(rep.get("mission_verified_by_evidence")),
            "failure": rep.get("failure"), "distance_to_goal_m": gt.get("distance_to_goal_m"), **nav,
            "perception_ms_median": lat, "perception_ms_p95": p95,
            "vlm_calls": g.get("queries", n_ans), "vlm_calls_per_min": g.get("queries_per_min", round(n_ans / max(dur, 1e-6) * 60.0, 2)),
            "vlm_yes": g.get("yes", sum(1 for a in ans if a.get("yes"))), "vlm_no": g.get("no", sum(1 for a in ans if not a.get("yes"))),
            "withheld_by_gate": g.get("withheld_by_gate"), "uplink_kb": None if "uplink_bytes" not in g else round(g["uplink_bytes"] / 1024.0, 1),
            "landmark_missed": any(e["kind"] == "landmark_visual_only" for e in ev) or rep.get("failure") == "search_exhausted",
            "duration_s": dur}


def summarise(rows: Sequence[Dict]) -> Dict:
    def mean(k):
        v = [r[k] for r in rows_all if r.get(k) is not None]          # all flights; the SR-type fields are None on negative flights
        return None if not v else round(float(np.mean(v)), 2)
    neg = [r for r in rows if r.get("target_exists") is False]
    rows_all, rows = rows, [r for r in rows if r.get("target_exists") is not False]          # SR, OSR, NE, SPL are over flights whose target exists
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    osr = [r["osr"] for r in rows if r.get("osr") is not None]
    cr = None if not neg else round(sum(1 for r in neg if r.get("correct_rejection")) / len(neg), 2)
    fp = None if not neg else sum(1 for r in neg if r.get("false_positive"))
    return {"flights": len(rows_all), "negative_flights": len(neg), "CR": cr, "false_positives": fp,
            "success": len(succ), "success_rate": None if not n else round(len(succ) / n, 2),
            "SR": None if not n else round(sum(1 for r in rows if r.get("sr")) / n, 2),
            "OSR": None if not osr else round(sum(osr) / len(osr), 2), "NE_m": mean("ne_m"), "SPL": mean("spl"),
            "flown_m": mean("flown_m"),
            "distance_mean_m_successes": None if not succ else round(float(np.mean([r["distance_to_goal_m"] for r in succ])), 2),
            "perception_ms_median": mean("perception_ms_median"), "perception_ms_p95": mean("perception_ms_p95"),
            "vlm_calls_per_flight": mean("vlm_calls"), "vlm_calls_per_min": mean("vlm_calls_per_min"),
            "vlm_no_per_flight": mean("vlm_no"), "withheld_by_gate_per_flight": mean("withheld_by_gate"),
            "landmark_missed_flights": sum(1 for r in rows_all if r["landmark_missed"]),
            "collisions": sum(1 for r in rows_all if r["failure"] == "collision"),
            "verification_failed_flights": sum(1 for r in rows_all if r["failure"] in ("verification_failed", "vlm_lost")),
            "duration_s": mean("duration_s")}
