"""Collect the raw per-flight data of the batch flights into ONE csv, so SR / OSR / NE / SPL / CR and their intervals
can be calculated by hand (Excel). One row per flight; nothing is pre-computed except plain copies of report fields.

Run from the repo folder (the one that has runs\\ and the batch_manifest_*.json files), in the uavloc env:
    python collect_raw_flights.py
Output: raw_flights.csv (opens in Excel; UTF-8 with BOM) and a printed check summary to compare with your Excel.
Options:
    --root DIR       folder that holds runs\\ and the manifests (default: current folder)
    --manifests "batch_manifest_A.json,batch_manifest_M1.json,..."   (default: every batch_manifest_*.json in --root)
    --all-runs       also add every run folder NOT in a manifest (tag = dev): the development flights, e.g. the M1 crashes
    --out FILE       default raw_flights.csv

How to calculate in Excel (definitions used in the paper tables; goal radius is 8 m):
    flights with a target (target_exists = TRUE):
      SR   = share of flights with  reached_goal = TRUE  AND  mission_verified = TRUE
             (reached_goal is the same as distance_to_goal_m <= radius_m)
      OSR  = share of flights with  closest_approach_m <= radius_m
      NE   = distance_to_goal_m   (mean over successful flights in the report table; the mean over all flights is also possible)
      SPL  = per flight: if success then  reference_path_m / MAX(path_length_m, reference_path_m)  else 0;  then the mean over flights
    no-target flights (target_exists = FALSE, route N1):
      CR   = share of flights with  mission_verified = FALSE  AND  failure = "search_exhausted"
      false positive = flight with mission_verified = TRUE
    95% Wilson interval for k successes in n flights (z = 1.96), p = k/n:
      lower = (p + z^2/(2n) - z*SQRT(p*(1-p)/n + z^2/(4n^2))) / (1 + z^2/n)
      upper = (p + z^2/(2n) + z*SQRT(p*(1-p)/n + z^2/(4n^2))) / (1 + z^2/n)
    collisions = count of failure = "collision"
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re

METHOD = {"onboard-ai": "ours", "enav-clip": "enav", "redblob": "redblob"}
COLS = ["tag", "flight_in_batch", "method", "run_folder", "target_exists", "plan_source", "failure", "collision", "mission_verified",
        "reached_goal", "goal_n", "goal_e", "radius_m", "final_gt_n", "final_gt_e", "distance_to_goal_m", "closest_approach_m",
        "path_length_m", "reference_path_m", "spawn_n", "spawn_e", "mission_s", "duration_s", "perception_ms_median", "perception_ms_p95",
        "vlm_calls", "vlm_yes", "vlm_no", "uplink_kb", "clip_looks", "climbs", "landmark_missed", "last_route_m", "n_events",
        "recovery_triggers", "recovery_recovered", "recovery_creep_m", "recovery_scans", "avoid_on", "avoid_slowdowns", "avoid_sidesteps", "avoid_sidestep_m", "avoid_min_clear_m"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def row_of(rep, tag, idx, run_folder, method_hint=None):
    gt = rep.get("evaluation_ground_truth") or {}
    p = rep.get("perception") or {}
    g = rep.get("ground_link") or {}
    ev = rep.get("events") or []
    sp = gt.get("spawn_gt") or [None, None]
    mode = p.get("mode", "redblob")
    lat = (p.get("latency_ms") or {}).get("total", {}) if mode in ("onboard-ai", "enav-clip") else (p.get("red_blob_ms") or {})
    enav = p.get("enav") or {}
    last_route = next((e.get("route_m") for e in reversed(ev) if e.get("kind") == "mission_end"), None)
    te = gt.get("target_exists")
    return {
        "tag": tag, "flight_in_batch": idx, "method": method_hint or METHOD.get(mode, mode), "run_folder": run_folder,
        "target_exists": True if te is None else bool(te), "plan_source": rep.get("plan_source"), "failure": rep.get("failure") or "",
        "collision": int(rep.get("failure") == "collision"), "mission_verified": int(bool(rep.get("mission_verified_by_evidence"))),
        "reached_goal": "" if "reached_goal" not in gt else int(bool(gt["reached_goal"])),
        "goal_n": gt.get("goal_n"), "goal_e": gt.get("goal_e"), "radius_m": gt.get("radius_m"),
        "final_gt_n": gt.get("final_gt_n"), "final_gt_e": gt.get("final_gt_e"), "distance_to_goal_m": gt.get("distance_to_goal_m"),
        "closest_approach_m": gt.get("closest_approach_m"), "path_length_m": gt.get("path_length_m"), "reference_path_m": gt.get("reference_path_m"),
        "spawn_n": sp[0], "spawn_e": sp[1], "mission_s": g.get("mission_s"), "duration_s": rep.get("duration_s"),
        "perception_ms_median": lat.get("median"), "perception_ms_p95": lat.get("p95"),
        "vlm_calls": g.get("queries"), "vlm_yes": g.get("yes"), "vlm_no": g.get("no"),
        "uplink_kb": None if g.get("uplink_bytes") is None else round(g["uplink_bytes"] / 1024.0, 1),
        "clip_looks": enav.get("looks"), "climbs": enav.get("climbs"),
        "landmark_missed": int(any(e.get("kind") in ("landmark_visual_only", "landmark_unconfirmed") for e in ev) or rep.get("failure") == "search_exhausted"),
        "recovery_triggers": (rep.get("recovery") or {}).get("triggers"), "recovery_recovered": (rep.get("recovery") or {}).get("recovered"),
        "recovery_creep_m": (rep.get("recovery") or {}).get("creep_m"), "recovery_scans": (rep.get("recovery") or {}).get("scans"),
        "avoid_on": int(bool((rep.get("avoidance") or {}).get("enabled"))), "avoid_slowdowns": (rep.get("avoidance") or {}).get("slowdowns"),
        "avoid_sidesteps": (rep.get("avoidance") or {}).get("sidesteps"), "avoid_sidestep_m": (rep.get("avoidance") or {}).get("sidestep_m"),
        "avoid_min_clear_m": (rep.get("avoidance") or {}).get("min_centre_clearance_m"),
        "last_route_m": last_route, "n_events": len(ev)}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def check(rows):
    print("\nCheck summary (same definitions as the comparison tables); compare with your Excel:")
    keys = sorted({(r["tag"], r["method"]) for r in rows})
    for tag, m in keys:
        rs = [r for r in rows if r["tag"] == tag and r["method"] == m]
        pos = [r for r in rs if r["target_exists"]]
        neg = [r for r in rs if not r["target_exists"]]
        if pos:
            ok = [r for r in pos if r["reached_goal"] == 1 and r["mission_verified"] == 1]
            osr = [r for r in pos if r["closest_approach_m"] is not None and r["radius_m"] is not None and r["closest_approach_m"] <= r["radius_m"]]
            lo, hi = wilson(len(ok), len(pos))
            spl = []
            for r in pos:
                sr = r in ok; sh, fl = r["reference_path_m"], r["path_length_m"]
                if sh and fl:
                    spl.append(sh / max(fl, sh) if sr else 0.0)
            ne = [r["distance_to_goal_m"] for r in ok if r["distance_to_goal_m"] is not None]
            print(f"  {tag:>4} {m:>4}  n={len(pos):<3} SR={len(ok)}/{len(pos)} [{lo:.2f}-{hi:.2f}]  OSR={len(osr)}/{len(pos)}  "
                  f"SPL={sum(spl) / len(spl) if spl else float('nan'):.2f}  NE(successes)={sum(ne) / len(ne) if ne else float('nan'):.2f} m  "
                  f"collisions={sum(r['collision'] for r in pos)}")
        if neg:
            cr = [r for r in neg if r["mission_verified"] == 0 and r["failure"] == "search_exhausted"]
            lo, hi = wilson(len(cr), len(neg))
            print(f"  {tag:>4} {m:>4}  n={len(neg):<3} CR={len(cr)}/{len(neg)} [{lo:.2f}-{hi:.2f}]  false positives={sum(r['mission_verified'] for r in neg)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--manifests", default="")
    ap.add_argument("--all-runs", action="store_true")
    ap.add_argument("--out", default="raw_flights.csv")
    a = ap.parse_args()
    man = [m.strip() for m in a.manifests.split(",") if m.strip()] or sorted(glob.glob(os.path.join(a.root, "batch_manifest_*.json")))
    man = [m if os.path.isabs(m) or os.path.exists(m) else os.path.join(a.root, m) for m in man]
    if not man:
        print("no batch_manifest_*.json found in", os.path.abspath(a.root)); return 1
    rows, used = [], set()
    for mp in man:
        tag = re.sub(r"^batch_manifest_?|\.json$", "", os.path.basename(mp)) or "batch"
        cnt = {}
        for f in load(mp).get("flights", []):
            run = f["run"].replace("\\", os.sep).replace("/", os.sep)
            rp = os.path.join(a.root, run, "mission_report.json")
            if not os.path.isfile(rp):
                print("missing report:", rp); continue
            m = {"yolo": "ours", "enav": "enav", "redblob": "redblob"}.get(f.get("method"), f.get("method"))
            cnt[m] = cnt.get(m, 0) + 1
            rows.append(row_of(load(rp), tag, cnt[m], os.path.basename(run), m)); used.add(os.path.basename(run))
    if a.all_runs:
        for d in sorted(glob.glob(os.path.join(a.root, "runs", "mission_*"))):
            rp = os.path.join(d, "mission_report.json")
            if os.path.basename(d) not in used and os.path.isfile(rp):
                rows.append(row_of(load(rp), "dev", len([r for r in rows if r["tag"] == "dev"]) + 1, os.path.basename(d)))
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} flights -> {os.path.abspath(a.out)}")
    check([r for r in rows if r["tag"] != "dev"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
