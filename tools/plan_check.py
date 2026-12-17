r"""Is the plan a flight actually flew the RIGHT route? Compares runs\mission_*\plan.json with the reference plan of the base scenario
(the exact "Follow it for about N metres, then turn right" wording, parsed by the deterministic rule parser). No sim, no model. Run from the repo root:
    python tools\plan_check.py                  (every run folder with a plan.json whose instruction is one of the scenario_*_L*.yaml)
    python tools\plan_check.py runs\mission_20261207_145018 ...
Right route = same turns in the same order (left/right) and every distance within 20 % or 15 m of the reference (the unclear prompts round the
numbers on purpose). Writes plan_check.csv. A flight with a WRONG plan measures the parser, not the navigation: report it as such."""
import csv, glob, json, os, sys
ROOT = os.getcwd(); sys.path.insert(0, ROOT)
import yaml
from vlnav.instruction import decompose_rules

def norm(subgoals):
    out = []
    for g in subgoals:
        if g["action"] == "turn":
            out.append(("turn", g["direction"]))
        elif g["action"] == "follow_road":
            out.append(("leg", float(g.get("distance_m") or 0)))
    return out

def compare(ref, got):
    if len(ref) != len(got):
        return False, f"{len(got)} route steps in the plan, {len(ref)} expected"
    for i, (r, g) in enumerate(zip(ref, got), 1):
        if r[0] != g[0]:
            return False, f"step {i}: {g[0]} where {r[0]} was expected"
        if r[0] == "turn" and r[1] != g[1]:
            return False, f"step {i}: turn {g[1]} where turn {r[1]} was expected"
        if r[0] == "leg" and abs(r[1] - g[1]) > max(15.0, 0.2 * r[1]):
            return False, f"step {i}: leg {g[1]:g} m where {r[1]:g} m was expected"
    return True, ""

inst = {}
for f in glob.glob(os.path.join(ROOT, "scenario_*_L[123].yaml")):
    sc = yaml.safe_load(open(f, encoding="utf-8")); base = os.path.basename(f)
    inst[" ".join(sc["instruction"].split())] = (base, base.rsplit("_L", 1)[0] + ".yaml")
dirs = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "runs", "mission_*")))
rows = []
for d in dirs:
    p = os.path.join(d, "plan.json")
    if not os.path.isfile(p):
        continue
    pl = json.load(open(p, encoding="utf-8")); text = " ".join(pl["instruction"].split())
    if text not in inst:
        continue
    scen, basef = inst[text]
    ref = norm(decompose_rules(" ".join(yaml.safe_load(open(os.path.join(ROOT, basef), encoding="utf-8"))["instruction"].split())).subgoals)
    ok, why = compare(ref, norm(pl["subgoals"]))
    rows.append({"run": os.path.basename(d), "scenario": scen, "plan_source": pl.get("source", ""), "plan_correct": ok, "why": why})
    print(f"{os.path.basename(d):26s} {scen:24s} {'PLAN OK' if ok else 'PLAN WRONG: ' + why}")
if rows:
    with open("plan_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{sum(r['plan_correct'] for r in rows)}/{len(rows)} flights had the right route in their plan | saved plan_check.csv")
