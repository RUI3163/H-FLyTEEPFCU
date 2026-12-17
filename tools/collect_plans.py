r"""Collect the parsed plan of EVERY flight of the 540 (no simulator, nothing is changed). Run from the repo root:
    python tools\collect_plans.py
Reads every batch_comparison_W15_<route>_W<1-3>.json (the _alt10, _wrongprompt and old* sets are skipped), opens the mission_report.json of each flight
and writes plans_all.json (route, wording, method, flight number, instruction, plan, plan_source, parser_model, failure) and plans_all.csv. Missing reports are listed, not fatal."""
import csv, glob, json, os, re, sys
rows, missing = [], []
for f in sorted(glob.glob("batch_comparison_W15_*_W[123].json")):
    m = re.match(r"batch_comparison_W15_(E[123]|M[123]|H[123])_(W[123])\.json$", os.path.basename(f))
    if not m:
        continue
    route, wording = m.groups()
    d = json.load(open(f, encoding="utf-8"))
    for method in ("onboard-ai", "enav-clip"):
        for i, fl in enumerate(d.get(method, {}).get("flights", []), 1):
            rp = (fl.get("report") or "").replace("\\", os.sep).replace("/", os.sep)
            try:
                rep = json.load(open(rp, encoding="utf-8"))
            except Exception as e:
                missing.append(f"{route} {wording} {method} #{i}: {rp} ({type(e).__name__})"); continue
            rows.append({"route": route, "wording": wording, "method": method, "n": i, "report": rp, "instruction": rep.get("instruction"),
                         "plan": rep.get("plan"), "plan_source": rep.get("plan_source"), "parser_model": rep.get("parser_model"), "failure": rep.get("failure")})
json.dump({"rows": rows, "missing": missing}, open("plans_all.json", "w", encoding="utf-8"), indent=1)
with open("plans_all.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["route", "wording", "method", "n", "plan_source", "parser_model", "steps", "instruction"])
    for r in rows:
        w.writerow([r["route"], r["wording"], r["method"], r["n"], r["plan_source"], r["parser_model"], len(r["plan"] or []), (r["instruction"] or "")[:200]])
print(f"{len(rows)} flights read, {len(missing)} reports missing")
for x in missing[:20]:
    print("  missing:", x)
