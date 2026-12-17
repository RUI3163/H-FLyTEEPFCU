"""Full metric table from mission_report.json files (or batch_comparison_*.json). Formulas (N = flights whose target exists):
  SR_r   = (1/N) sum S_i,  S_i = 1 if final GT distance <= r AND the mission was verified by evidence (we stop ourselves)
  OSR_r  = (1/N) sum O_i,  O_i = 1 if closest GT approach <= r at any time
  NE-all = mean final distance to goal over all N;  NE-succ = mean over successes only
  SPL    = (1/N) sum S_i * l_i / max(p_i, l_i);  l_i instructed reference path, p_i flown GT path
  CR     = correct rejections / flights whose target does not exist (N1-type);  FP = verified claims on those
  Coll   = flights ending in 'collision';  Stop-error = flights that stopped (not exhausted) at > r;  Exhausted = search_exhausted
  95% Wilson interval for SR.  r = 8 m (ours) and 20 m (E-Nav paper). OWN measure: SFD* = 1 - collisions/N (labelled ours, not the paper's SFD).
Usage: python tools/full_metrics.py runs/ --by perception [--radii 8 20]   |   python tools/full_metrics.py batch_comparison_W12_H1.json
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 2), round(c + h, 2))


def flight(rep: dict) -> dict:
    gt = rep.get("evaluation_ground_truth") or {}
    ev = rep.get("events", [])
    flown = gt.get("path_length_m") or next((e.get("route_m") for e in reversed(ev) if e.get("kind") == "mission_end"), None)
    ref = gt.get("reference_path_m")
    if ref is None and gt.get("spawn_gt") and "goal_n" in gt:
        ref = math.hypot(gt["goal_n"] - gt["spawn_gt"][0], gt["goal_e"] - gt["spawn_gt"][1])
    return {"mode": (rep.get("perception") or {}).get("mode", "redblob"), "exists": gt.get("target_exists", True) is not False,
            "final": gt.get("distance_to_goal_m"), "closest": gt.get("closest_approach_m", gt.get("distance_to_goal_m")),
            "verified": bool(rep.get("mission_verified_by_evidence")), "failure": rep.get("failure"), "flown": flown, "ref": ref,
            "scenario": rep.get("scenario") or rep.get("name")}


def from_batch(j: dict) -> list[dict]:
    out = []
    for mode, d in j.items():
        for f in d.get("flights", []):
            out.append({"mode": mode, "exists": f.get("target_exists", True) is not False,
                        "final": f.get("distance_to_goal_m"), "closest": f.get("distance_to_goal_m"), "verified": bool(f.get("verified")),
                        "failure": f.get("failure"), "flown": f.get("flown_m"), "ref": f.get("shortest_m"), "scenario": None})
    return out


def table(fl: list[dict], radii=(8.0, 20.0)) -> dict:
    pos = [f for f in fl if f["exists"]]; neg = [f for f in fl if not f["exists"]]
    N = len(pos); res = {"flights": len(fl), "N_target": N}
    for r in radii:
        S = [bool(f["verified"] and f["final"] is not None and f["final"] <= r) for f in pos]
        O = [f["closest"] is not None and f["closest"] <= r for f in pos]
        res[f"SR@{int(r)}"] = f"{sum(S)}/{N}"; res[f"SR@{int(r)}_ci95"] = wilson(sum(S), N)
        res[f"OSR@{int(r)}"] = f"{sum(O)}/{N}"
        spl = [(f["ref"] / max(f["flown"], f["ref"])) if s and f["ref"] and f["flown"] else 0.0 for f, s in zip(pos, S)]
        res[f"SPL@{int(r)}"] = None if not N else round(sum(spl) / N, 3)
        ne_s = [f["final"] for f, s in zip(pos, S) if s and f["final"] is not None]
        res[f"NE_succ@{int(r)}"] = None if not ne_s else round(sum(ne_s) / len(ne_s), 2)
    ne = [f["final"] for f in pos if f["final"] is not None]
    res["NE_all"] = None if not ne else round(sum(ne) / len(ne), 2)
    res["collisions"] = sum(1 for f in fl if f["failure"] == "collision")
    res["exhausted"] = sum(1 for f in pos if f["failure"] == "search_exhausted")
    res["stopped_wrong"] = sum(1 for f in pos if f["verified"] and f["final"] is not None and f["final"] > radii[0])
    res["SFD_own"] = None if not fl else round(1 - res["collisions"] / len(fl), 3)
    if neg:
        res["CR"] = f"{sum(1 for f in neg if not f['verified'] and f['failure'] == 'search_exhausted')}/{len(neg)}"
        res["FP"] = sum(1 for f in neg if f["verified"])
    return res


def load(path: Path) -> list[dict]:
    if path.is_file():
        return from_batch(json.load(open(path, encoding="utf-8")))
    return [flight(json.load(open(p, encoding="utf-8"))) for p in sorted(path.glob("**/mission_report.json"))]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--radii", nargs="+", type=float, default=[8.0, 20.0])
    ap.add_argument("--json", action="store_true"); a = ap.parse_args(argv)
    fl = load(Path(a.path)); groups: dict = {}
    for f in fl:
        groups.setdefault(f["mode"], []).append(f)
    out = {m: table(v, a.radii) for m, v in groups.items()}
    print(json.dumps(out, indent=1) if a.json else "\n".join(f"{m}: " + ", ".join(f"{k}={v}" for k, v in t.items()) for m, t in out.items()))
    return out


if __name__ == "__main__":
    main()
