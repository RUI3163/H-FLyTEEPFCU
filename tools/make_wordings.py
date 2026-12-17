r"""Write scenario_<route>_W1..W3.yaml from wordings.yaml. Each copy keeps EVERYTHING of the base scenario (goal, landmark, radius,
reference path, altitude, time limit, difficulty) and replaces only the instruction text. Run from the repo root:  python tools\make_wordings.py
The base scenario files are never modified. Routes E1, M3, H3 (the Week 12-14 routes A, M1, H1) take the
Week 15 fields from the _meta block of wordings.yaml."""
import os, sys, yaml
ROOT = os.getcwd()
SUFFIX = "Keep clear of obstacles on the way."
BASE_FILE = {}                                                   # every route: scenario_<route>.yaml (E1 = the old routeA file, renamed by tools\rename_routes.py)
words = yaml.safe_load(open(os.path.join(ROOT, "wordings.yaml"), encoding="utf-8"))
meta = words.pop("_meta", {}) or {}
for route, levels in words.items():
    base_f = os.path.join(ROOT, BASE_FILE.get(route, f"scenario_{route}.yaml"))
    if not os.path.exists(base_f):
        sys.exit("missing base scenario: " + base_f)
    base = yaml.safe_load(open(base_f, encoding="utf-8"))
    base.update(meta.get(route, {}))
    for w in ("W1", "W2", "W3"):
        new = dict(base)
        text = " ".join(str(levels[w]).split())
        if base["instruction"].strip().endswith(SUFFIX) and not text.endswith(SUFFIX):
            text += " " + SUFFIX
        new["instruction"] = text
        new["name"] = f"{route}_{w}"
        out = f"scenario_{route}_{w}.yaml"
        with open(os.path.join(ROOT, out), "w", encoding="utf-8") as f:
            yaml.safe_dump(new, f, width=100000, sort_keys=False, allow_unicode=True)
        print("wrote", out, "|", text[:90] + "...")
