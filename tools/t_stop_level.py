"""Where does each flight decide to stop, and what did the camera see at that moment? No simulator, no models.
  python tools\\t_stop_level.py runs\\mission_20261112_*          (add --mode yolo | redblob to filter; default both)
For each flight: the odometry route length at the target's first sighting (seen), at 'approaching', at the 'passed'/stop decision,
the red-blob area that triggered each state, the number of VLM answers before the stop, and the final distance to the goal.
Use it to see WHY some flights stop 4-6 m earlier than others (the YOLO flights of 2026-11-12 ended 3.1-9.9 m from the goal)."""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys


def row(rep):
    ev = rep.get("events", [])
    gt = rep.get("evaluation_ground_truth", {})
    mode = (rep.get("perception") or {}).get("mode", "redblob")
    tgt = [e for e in ev if e.get("subgoal") == 3]
    out = {"mode": "yolo" if mode == "onboard-ai" else "redblob", "ne": gt.get("distance_to_goal_m"), "fps": rep.get("frame_rate_hz")}
    for st_ in ("seen", "approaching", "passed"):
        e = next((x for x in tgt if x["kind"] == "recogniser_state" and x.get("state") == st_), None)
        out[st_ + "_m"] = None if e is None else e.get("route_m")
        out[st_ + "_area"] = None if e is None else e.get("area")
    c = next((x for x in tgt if x["kind"] == "condition_confirmed"), None)
    out["confirmed_m"] = None if c is None else c.get("route_m")
    out["confirmed_level"] = None if c is None else c.get("level")
    out["vlm_yes_at_confirm"] = None if c is None else c.get("vlm_yes")
    me = next((x for x in reversed(ev) if x["kind"] == "mission_end"), {})
    out["end_m"] = me.get("route_m")
    out["stop_cue_m"] = (me.get("evidence") or {}).get("route_m")
    return out


def main() -> int:
    mode = "both"
    args = [a for a in sys.argv[1:]]
    if "--mode" in args:
        i = args.index("--mode"); mode = args[i + 1]; del args[i:i + 2]
    files = []
    for p in args:
        for q in glob.glob(p):
            files.append(os.path.join(q, "mission_report.json") if os.path.isdir(q) else q)
    rows = []
    for f in sorted(files):
        if os.path.isfile(f):
            r = row(json.load(open(f))); r["run"] = os.path.basename(os.path.dirname(f)) or os.path.basename(f)
            if mode in ("both", r["mode"]):
                rows.append(r)
    if not rows:
        print("no reports found"); return 2
    hdr = f"{'run':<24}{'mode':<8}{'seen m':>8}{'area':>6}{'appr m':>8}{'area':>6}{'conf m':>8}{'level':>12}{'stop cue m':>11}{'NE m':>7}{'fps':>6}"
    print(hdr); print("-" * len(hdr))
    f = lambda v, w: f"{'-' if v is None else v:>{w}}"            # noqa: E731
    for r in rows:
        print(f"{r['run'][:23]:<24}{r['mode']:<8}{f(r['seen_m'],8)}{f(r['seen_area'],6)}{f(r['approaching_m'],8)}{f(r['approaching_area'],6)}"
              f"{f(r['confirmed_m'],8)}{f(r['confirmed_level'],12)}{f(r['stop_cue_m'],11)}{f(r['ne'],7)}{f(r['fps'],6)}")
    for m in ("yolo", "redblob"):
        g = [r for r in rows if r["mode"] == m]
        if len(g) < 2:
            continue
        print(f"\n{m}: n={len(g)}")
        for k in ("seen_m", "approaching_m", "confirmed_m", "stop_cue_m", "ne", "fps"):
            v = [r[k] for r in g if r[k] is not None]
            if len(v) > 1:
                print(f"  {k:<14} mean {st.mean(v):7.1f}  sd {st.stdev(v):5.2f}  min {min(v):6.1f}  max {max(v):6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
