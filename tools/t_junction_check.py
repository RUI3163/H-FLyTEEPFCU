"""Test a saved junction prototype on a NEW rotation scan (the fair test: the prototype never saw these frames).
  python tools\\t_junction_check.py --proto junction_proto.npz --run-dir runs\\explore_junctionscan3_<ts> --junction-yaw 260 300 [--junction-yaw 30 80]
Prints the true / false YES rate, the headings of every wrong frame, and the result of the mission rule replayed in rotation
order (3 consecutive YES votes). Writes junction_check_report.json into the run folder."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlnav.conditions import gate, label_frames, score                         # noqa: E402
from vlnav.junction import JunctionConfirm, JunctionPrototype                  # noqa: E402


def evaluate(proto, emb: np.ndarray, yaw, ranges, margin_deg: float = 15.0, need: int = 3, keep=None, dedup_deg: float = 5.0) -> dict:
    lab = np.asarray(label_frames(list(yaw), ranges, margin_deg))
    if keep is not None:
        lab = np.where(np.asarray(keep), lab, 0)
    sc = np.array([proto.score(e) for e in emb])
    votes = sc > proto.margin
    s = score(["YES" if v else "NO" for v in votes], list(lab))
    ok, why = gate(s)
    order = np.argsort(yaw)
    conf, first, last_y = JunctionConfirm(need=need, refractory_m=1e9), None, None
    for i in order:
        if keep is not None and not keep[i]:
            continue
        if last_y is not None and yaw[i] - last_y < dedup_deg:        # frames at (almost) the same heading are ONE scan step
            continue
        last_y = yaw[i]
        if conf.update(bool(votes[i]), float(sc[i]), 0.0):
            first = float(yaw[i]); break
    inside = first is not None and any(lo - margin_deg <= first <= hi + margin_deg for lo, hi in ranges)
    return {**s, "gate": "PASS" if ok else "FAIL", "why": why,
            "missed_yaw": [round(float(yaw[i]), 1) for i in range(len(yaw)) if lab[i] == 1 and not votes[i]],
            "false_yaw": [round(float(yaw[i]), 1) for i in range(len(yaw)) if lab[i] == -1 and votes[i]],
            "scan_stops_at_yaw": None if first is None else round(first, 1), "scan_stop_in_range": bool(inside)}


def main(argv=None) -> int:
    from vlnav.config import Config
    from vlnav.features import Embedder
    from vlnav.frameio import load_frame
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--junction-yaw", nargs=2, type=float, action="append", required=True, metavar=("FROM", "TO"))
    ap.add_argument("--margin", type=float, default=15.0)
    ap.add_argument("--min-alt", type=float, default=3.0)
    ap.add_argument("--need", type=int, default=3)
    a = ap.parse_args(argv)
    metas = [m for m in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if m.get("stem")]
    frames = [load_frame(os.path.join(a.run_dir, "frames"), m["stem"])[0] for m in metas]
    y0 = metas[0]["yaw_deg"]
    yaw = [(m["yaw_deg"] - y0) % 360.0 for m in metas]
    keep = [m.get("alt", 99.0) >= a.min_alt for m in metas]
    em = Embedder(Config().features); emb = em.embed(frames); em.free()
    r = evaluate(JunctionPrototype.load(a.proto), emb, yaw, [tuple(x) for x in a.junction_yaw], a.margin, a.need, keep)
    print(f"TPR {r['tpr']}  FPR {r['fpr']}  (pos {r['n_pos']}, neg {r['n_neg']}) -> {r['gate']}  {r['why']}")
    print("missed junction frames at yaw:", r["missed_yaw"])
    print("false alarms at yaw:", r["false_yaw"])
    print("scan replay: stops at", r["scan_stops_at_yaw"], "deg ->", "INSIDE the junction range" if r["scan_stop_in_range"] else "OUTSIDE / never")
    json.dump({"ranges_deg": a.junction_yaw, "frames": len(frames), "result": r},
              open(os.path.join(a.run_dir, "junction_check_report.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
