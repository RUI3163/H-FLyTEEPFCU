"""Part A check: true OSR from each flight's closest approach, and how well the scoring goal estimate and the reference
route lengths agree with what the verified flights actually did.
Usage (repo root, where the batch_comparison_W14A_*.json files are):  python tools\\check_partA.py
Reads every batch_comparison_W14A_*.json, opens each flight's mission_report.json (the path stored in the batch file) and prints
  1. per line and method: SR and OSR at 8 and 20 m (OSR uses the closest approach), mean final distance
  2. goal check: where verified successful flights ended, against the estimated goal; a mean offset that is large compared with
     the spread means the estimate is biased by that vector (north, east in metres)
  3. route check: median flown / reference length of the successful flights per line
Writes partA_check.json. Scoring only; nothing here touches the navigation."""
import glob, json, math, os, statistics as st, sys

radii = (8.0, 20.0)
lines, goal_pts, route = {}, {"onboard-ai": [], "enav-clip": []}, {}
goal = None
for bf in sorted(glob.glob("batch_comparison_W14A_*.json")):
    tag = bf.split("W14A_")[1].replace(".json", "")
    j = json.load(open(bf, encoding="utf-8"))
    for mode, blk in j.items():
        for f in blk["flights"]:
            rp = f.get("report")
            ev = None
            if rp and os.path.isfile(rp.replace("\\", os.sep)):
                ev = json.load(open(rp.replace("\\", os.sep), encoding="utf-8")).get("evaluation_ground_truth", {})
            d = f.get("distance_to_goal_m")
            close = (ev or {}).get("closest_approach_m", d)
            lines.setdefault((tag, mode), []).append({"d": d, "close": close, "ok": bool(f.get("success")), "tx": f.get("target_exists", True)})
            if ev and ev.get("goal_n") is not None:
                goal = (ev["goal_n"], ev["goal_e"])
                if f.get("success") and f.get("target_exists", True) and ev.get("final_gt_n") is not None:
                    goal_pts[mode].append((ev["final_gt_n"], ev["final_gt_e"]))
            if f.get("success") and f.get("shortest_m") and f.get("flown_m"):
                route.setdefault(tag, []).append(f["flown_m"] / f["shortest_m"])
out = {"lines": {}, "goal": {}, "route": {}}
print(f"{'line':14s} {'method':12s} {'N':>3s} {'SR@8':>6s} {'OSR@8':>6s} {'SR@20':>6s} {'OSR@20':>7s} {'NE-all':>7s}")
for (tag, mode), fl in sorted(lines.items()):
    t = [x for x in fl if x["tx"]]
    if not t:
        continue
    row = {"N": len(t)}
    for r in radii:
        row[f"SR@{r:g}"] = sum(1 for x in t if x["d"] is not None and x["d"] <= r and x["ok"])
        row[f"OSR@{r:g}"] = sum(1 for x in t if x["close"] is not None and x["close"] <= r)
    ds = [x["d"] for x in t if x["d"] is not None]
    row["NE_all"] = round(sum(ds) / len(ds), 2) if ds else None
    out["lines"][f"{tag}/{mode}"] = row
    print(f"{tag:14s} {mode:12s} {row['N']:3d} {row['SR@8']:6d} {row['OSR@8']:6d} {row['SR@20']:6d} {row['OSR@20']:7d} {row['NE_all']!s:>7s}")
print("\nGOAL CHECK (verified successful flights; estimated goal =", goal, ")")
for mode, pts in goal_pts.items():
    if len(pts) < 3 or goal is None:
        print(f"  {mode}: too few flights ({len(pts)})"); continue
    n = [p[0] for p in pts]; e = [p[1] for p in pts]
    dn, de = st.mean(n) - goal[0], st.mean(e) - goal[1]
    sn, se = st.stdev(n), st.stdev(e)
    out["goal"][mode] = {"n": len(pts), "mean_offset_n": round(dn, 2), "mean_offset_e": round(de, 2), "std_n": round(sn, 2), "std_e": round(se, 2),
                         "mean_dist": round(st.mean(math.hypot(a - goal[0], b - goal[1]) for a, b in pts), 2)}
    print(f"  {mode:12s} n={len(pts):3d}  mean offset (N {dn:+.1f}, E {de:+.1f}) m   spread (N {sn:.1f}, E {se:.1f}) m   mean distance {out['goal'][mode]['mean_dist']} m")
print("\nROUTE CHECK (median flown / reference length, successful flights)")
for tag, v in sorted(route.items()):
    out["route"][tag] = round(st.median(v), 3)
    print(f"  {tag:14s} {st.median(v):.3f}  (n={len(v)})")
json.dump(out, open("partA_check.json", "w"), indent=1)
print("\nwrote partA_check.json")
