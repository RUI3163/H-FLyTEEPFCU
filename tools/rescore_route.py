r"""Re-score the flights of ONE batch against the CORRECT goal, without flying again. Used for M2 W1 (scored against the goal of another route by mistake).
    python tools\rescore_route.py --tag W15_M2_W1 --scenario scenario_M2_W1.yaml          (run from the repo root; reads batch_comparison_<tag>.json and the mission_report.json of each flight)
Writes batch_comparison_<tag>_rescored.json and .md; the original files are not touched. What is recomputed from each report: distance of the final ground-truth position to the scenario's eval_goal (NE), reached = verified AND distance <= radius (SR),
the closest approach from the sampled ground-truth trace (OSR), SPL with the scenario's reference_path_m. Everything else (collisions, failure, flown length, VLM counts, time) is taken as flown.
Difference to the live scoring: the closest approach comes from the SAMPLED trace (gt_trace_t_n_e_route), the live code also tracks it continuously; it can only make OSR slightly stricter."""
import json, math, os, sys, yaml
sys.path.insert(0, os.getcwd())
args = sys.argv[1:]
opt = lambda k: args[args.index(k) + 1] if k in args else None
tag, scen = opt("--tag"), opt("--scenario")
if not tag or not scen:
    sys.exit(__doc__)
sc = yaml.safe_load(open(scen, encoding="utf-8")); g = sc["eval_goal"]; refp = sc.get("reference_path_m")
cmp_ = json.load(open(f"batch_comparison_{tag}.json"))

def wil(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 2), round(min(1, c + h), 2))

out = {}; md = [f"# {tag} re-scored against goal ({g['n']}, {g['e']}) r {g['radius_m']} m, reference path {refp} m\n", "| method | n | SR [95% CI] | OSR | NE-all m | NE-success m | SPL | collisions | search exhausted |", "|---|---|---|---|---|---|---|---|---|"]
for mode, v in cmp_.items():
    rows = []
    for fl in v["flights"]:
        rep = json.load(open(fl["report"].replace("\\", os.sep), encoding="utf-8"))
        gt = rep["evaluation_ground_truth"]
        d = math.hypot(gt["final_gt_n"] - g["n"], gt["final_gt_e"] - g["e"])
        tr = gt.get("gt_trace_t_n_e_route") or []
        close = min([d] + [math.hypot(p[1] - g["n"], p[2] - g["e"]) for p in tr if len(p) >= 3])
        verified = bool(rep.get("mission_verified_by_evidence"))
        sr = verified and d <= g["radius_m"]
        flown = gt.get("path_length_m") or fl.get("flown_m")
        shortest = refp or fl.get("shortest_m")
        spl = round(shortest / max(flown, shortest), 3) if sr and flown and shortest else 0.0
        rows.append({**fl, "distance_to_goal_m": round(d, 1), "ne_m": round(d, 1), "sr": sr, "osr": close <= g["radius_m"], "spl": spl, "shortest_m": shortest, "success": sr})
    n = len(rows); k = sum(r["sr"] for r in rows); o = sum(r["osr"] for r in rows)
    ok = [r["ne_m"] for r in rows if r["sr"]]
    summ = {"flights": n, "SR": k / n, "SR_ci95": wil(k, n), "OSR": o / n, "NE_all_m": round(sum(r["ne_m"] for r in rows) / n, 1), "NE_success_m": round(sum(ok) / len(ok), 1) if ok else None,
            "SPL": round(sum(r["spl"] for r in rows) / n, 3), "collisions": sum(r.get("failure") == "collision" for r in rows), "search_exhausted": sum(r.get("failure") == "search_exhausted" for r in rows)}
    out[mode] = {"summary": summ, "flights": rows}
    md.append(f"| {mode} | {n} | {k}/{n} = {k / n:.2f} [{summ['SR_ci95'][0]}, {summ['SR_ci95'][1]}] | {o}/{n} | {summ['NE_all_m']} | {summ['NE_success_m']} | {summ['SPL']} | {summ['collisions']} | {summ['search_exhausted']} |")
json.dump(out, open(f"batch_comparison_{tag}_rescored.json", "w"), indent=1)
open(f"batch_comparison_{tag}_rescored.md", "w").write("\n".join(md) + "\n")
print("\n".join(md)); print("\nwritten: batch_comparison_%s_rescored.json / .md" % tag)
