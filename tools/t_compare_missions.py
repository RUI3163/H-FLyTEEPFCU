"""Compare whole flights of the two methods from their mission_report.json files. No simulator, no models.
  python tools\\t_compare_missions.py runs\\mission_20261110_*          (YOLO flights only)
  python tools\\t_compare_missions.py --all runs\\mission_2026111*   (adds the red-blob baseline)
Flights are grouped by the method recorded in each report (reports written before the onboard AI count as redblob).
Prints a table and writes perception_comparison.json / .md in the current folder:
perception latency, VLM calls (per flight and per minute), VLM NO answers (candidates the ground rejected), calls withheld by the
candidate gate, missed landmarks, verification failures, SR / OSR / NE / SPL (the metrics of UAV E-Nav, IEEE JSTARS 2026) and distance to the goal."""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.perception_eval import mission_row, summarise                    # noqa: E402

ROWS = [("flights", "Flights"), ("SR", "SR: success rate (reached + verified)"), ("OSR", "OSR: oracle success rate"),
        ("CR", "CR: correct rejection rate (negative-search flights)"), ("false_positives", "False positives (negative-search flights)"),
        ("NE_m", "NE: navigation error (m)"), ("SPL", "SPL: success weighted by path length"), ("flown_m", "Path flown (m)"),
        ("success", "Reached the goal"), ("distance_mean_m_successes", "Distance to goal, successes (m)"),
        ("perception_ms_median", "Perception latency, median (ms)"), ("perception_ms_p95", "Perception latency, p95 (ms)"),
        ("vlm_calls_per_flight", "VLM calls per flight"), ("vlm_calls_per_min", "VLM calls per minute"),
        ("vlm_no_per_flight", "VLM NO answers per flight"), ("withheld_by_gate_per_flight", "Calls withheld by the candidate gate"),
        ("landmark_missed_flights", "Flights with a missed landmark"), ("verification_failed_flights", "Verification failures"), ("collisions", "Collisions (stuck against an obstacle)"),
        ("duration_s", "Flight time (s)")]


def collect(paths):
    reps = []
    for p in paths:
        for q in glob.glob(p):
            f = os.path.join(q, "mission_report.json") if os.path.isdir(q) else q
            if os.path.isfile(f):
                reps.append((f, json.load(open(f))))
    return reps


def build(reps):
    groups = {}
    for f, r in reps:
        row = mission_row(r); row["report"] = f
        groups.setdefault(row["mode"], []).append(row)
    return {m: {"summary": summarise(rows), "flights": rows} for m, rows in groups.items()}


def table(res) -> str:
    modes = sorted(res)
    head = "| Measure | " + " | ".join({"redblob": "Red blob + VLM", "onboard-ai": "YOLO + colour + VLM (ours)", "enav-clip": "E-Nav-style (CLIP + pilot rules)"}.get(m, m) for m in modes) + " |"
    lines = [head, "|---|" + "---|" * len(modes)]
    for k, lab in ROWS:
        vals = []
        for m in modes:
            v = res[m]["summary"].get(k)
            vals.append("-" if v is None else (f"{v} of {res[m]['summary']['flights']}" if k == "success" else str(v)))
        lines.append(f"| {lab} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--all"]
    reps = collect(args)
    if "--all" not in sys.argv[1:]:                       # default: score the YOLO (onboard-ai) method only; --all adds the red-blob baseline
        reps = [(f, r) for f, r in reps if (r.get("perception") or {}).get("mode") == "onboard-ai"]
    if not reps:
        print("no mission_report.json found: give run folders or report files"); return 2
    res = build(reps)
    md = table(res)
    print(md)
    json.dump(res, open("perception_comparison.json", "w"), indent=2)
    open("perception_comparison.md", "w").write(md + "\n")
    print("saved perception_comparison.json and perception_comparison.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
