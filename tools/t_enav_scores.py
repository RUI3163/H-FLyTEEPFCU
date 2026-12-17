"""Print the CLIP looks of E-Nav-style flights, to tune the thresholds offline (no simulator, no models).
  python tools\\t_enav_scores.py runs\\mission_20261117_14*         (run folders or mission_report.json files)
Per flight: every look (route metre, role, instructed-side score, other-side score, what the baseline decided) and, over all
flights, the distribution of scores before / after the baseline's own confirmation. A threshold that separates the two groups
cleanly is a good --enav-thr (hits needed: 2 consecutive looks); a clear gap between the target scores and the scores of the
non-target scenery below it is a good --enav-keep-thr."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np


def load(paths):
    out = []
    for p in paths:
        for q in glob.glob(p):
            f = os.path.join(q, "mission_report.json") if os.path.isdir(q) else q
            if os.path.isfile(f):
                r = json.load(open(f))
                if (r.get("perception") or {}).get("mode") == "enav-clip":
                    out.append((f, r))
    return out


def main() -> int:
    reps = load(sys.argv[1:])
    if not reps:
        print("no E-Nav-style (enav-clip) mission_report.json found"); return 2
    before, after = {"landmark": [], "target": []}, {"landmark": [], "target": []}
    for f, r in reps:
        ev = r["events"]
        conf = {e["role"]: e["t"] for e in ev if e["kind"] == "condition_confirmed"}
        seen = next((e["t"] for e in ev if e["kind"] == "target_seen"), None)
        print(f"\n{f}  ->  {'SUCCESS' if r['mission_verified_by_evidence'] else r['failure']}  | thr {r['perception']['enav']['thr']}")
        print("  route_m  role      score  other  tracking  decision")
        for e in ev:
            if e["kind"] != "clip_look":
                continue
            role = e["role"]
            t_match = conf.get("landmark") if role == "landmark" else seen
            matched = t_match is not None and e["t"] >= t_match - 1e-6
            (after if matched else before)[role].append(e["score"])
            dec = "match" if matched and role == "landmark" else "" 
            print(f"  {e['route_m']:7.1f}  {role:8s} {e['score']:6.3f} {e['other_side']:6.3f}  {str(e['tracking']):8s}  {dec}")
    print("\nScores of looks BEFORE the baseline's confirmation (scenery / not yet visible) vs AT/AFTER it (the car):")
    for role in ("landmark", "target"):
        for name, v in (("before", before[role]), ("at/after", after[role])):
            if v:
                a = np.asarray(v)
                print(f"  {role:8s} {name:9s} n={len(a):3d}  min {a.min():.3f}  median {np.median(a):.3f}  p90 {np.percentile(a, 90):.3f}  max {a.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
