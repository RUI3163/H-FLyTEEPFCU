"""Open-item check for the technical report: what did each flight actually run?
Usage (repo root):  python tools\\check_open_items.py runs
Prints, per method, the parser model, the detector backend, the verifier mode and the number of ground queries, over every
runs/**/mission_report.json, so the Method section can be checked against the flights themselves."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
rows = defaultdict(Counter)
queries = defaultdict(list)
for p in sorted(root.glob("**/mission_report.json")):
    try:
        j = json.load(open(p, encoding="utf-8"))
    except Exception:
        continue
    per = j.get("perception", {})
    m = per.get("mode", "?")
    rows[m][(j.get("parser_model"), per.get("backend"), (j.get("vlm") or {}).get("backend"), (j.get("vlm") or {}).get("real"))] += 1
    queries[m].append((j.get("ground_link") or {}).get("queries", 0))
for m, c in rows.items():
    q = queries[m]
    print(f"\n== perception mode: {m}   flights: {len(q)}   ground queries per flight: min {min(q)}, max {max(q)}")
    for (parser, backend, vlm, real), n in c.most_common():
        print(f"   {n:4d} x parser={parser} | detector/matcher={backend} | verifier={vlm} (real={real})")
