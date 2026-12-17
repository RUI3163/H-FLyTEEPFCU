"""Write scenario_<route>_L1..L3.yaml from unclear_prompts.yaml. Each copy keeps EVERYTHING of the base scenario (goal, radius,
reference path, altitude, time limit) and replaces only the instruction text. Run from the repo root:  python tools\\make_unclear_scenarios.py
Edit unclear_prompts.yaml and run it again to change the wording; the base scenario files are never modified."""
import os, sys, yaml
ROOT = os.getcwd()
BASE = {"A": "scenario_routeA.yaml", "M1": "scenario_M1.yaml", "H1": "scenario_H1.yaml"}
SUFFIX = "Keep clear of obstacles on the way."
prompts = yaml.safe_load(open(os.path.join(ROOT, "unclear_prompts.yaml"), encoding="utf-8"))
for key, fname in BASE.items():
    path = os.path.join(ROOT, fname)
    if not os.path.exists(path):
        sys.exit("missing base scenario: " + fname + " (run from the repo root)")
    base = yaml.safe_load(open(path, encoding="utf-8"))
    for level in ("L1", "L2", "L3"):
        new = dict(base)
        text = " ".join(str(prompts[key][level]).split())
        if base["instruction"].strip().endswith(SUFFIX) and not text.endswith(SUFFIX):
            text += " " + SUFFIX
        new["instruction"] = text
        new["name"] = str(base.get("name", key)) + "_" + level
        out = fname.replace(".yaml", "_" + level + ".yaml")
        with open(os.path.join(ROOT, out), "w", encoding="utf-8") as f:
            yaml.safe_dump(new, f, width=100000, sort_keys=False, allow_unicode=True)
        print("wrote", out, "|", text[:90] + "...")
