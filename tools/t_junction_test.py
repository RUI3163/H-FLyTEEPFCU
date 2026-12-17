"""Can the VLM see the junction while the UAV rotates in place?  (offline, no simulator)

Record a scan with explore_flight.py: take off, then rotate in place with j/k through a full turn (--every-deg 15 saves a frame
every 15 degrees). Then:

  python tools/t_junction_test.py --run-dir runs/explore_<name> --junction-yaw 40 80

--junction-yaw A B = the heading range, in degrees clockwise from the spawn heading, in which the junction is visible in the
CENTRE of the image (several ranges allowed: repeat the option). Frames more than --margin degrees outside every range count as
negatives. Each prompt is scored like the car conditions (gate: TPR >= 0.7, FPR <= 0.1). `scan_outcome` (tested) is the replay
rule the scan phase will use: stop at the first heading with min_yes consecutive YES answers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from vlnav.frameio import load_frame                                           # noqa: E402

PROMPTS = {
    "junction_ahead": "Is there a road junction or intersection ahead, where two or more roads meet? Answer YES or NO.",
    "road_crossing": "Does the road ahead cross or branch into another road? Answer YES or NO.",
}


def rel_yaws(yaws: Sequence[float]) -> List[float]:
    """Degrees clockwise from the first frame's heading, in [0, 360)."""
    y0 = yaws[0]
    return [(y - y0) % 360.0 for y in yaws]


def scan_outcome(order_yaw: Sequence[float], answers: Sequence[str], ranges: Sequence[Tuple[float, float]], min_yes: int = 2,
                 margin: float = 10.0) -> Dict:
    """Replay the scan in rotation order: the first heading where min_yes consecutive answers are YES is where the UAV would
    stop. 'correct' = that heading lies inside a labelled range (+- margin)."""
    run = 0
    for y, a in zip(order_yaw, answers):
        run = run + 1 if a == "YES" else 0
        if run >= min_yes:
            ok = any(lo - margin <= y <= hi + margin for lo, hi in ranges)
            return {"stopped": True, "yaw_deg": round(y, 1), "correct": ok}
    return {"stopped": False, "yaw_deg": None, "correct": False}


def dino_loo(emb: np.ndarray, yaw: Sequence[float], labels: Sequence[int], exclude_deg: float = 15.0) -> Dict:
    """Leave-neighbours-out test of a DINOv2 junction prototype (no VLM). For each labelled frame the prototypes are the mean
    embeddings of the positive / negative frames farther than exclude_deg in heading from it (so near-duplicate neighbours cannot
    leak). Score = cos(frame, pos prototype) - cos(frame, neg prototype); YES when > 0. Returns TPR / FPR of that rule."""
    yaw = np.asarray(yaw, float); lab = np.asarray(labels)
    yes_pos, yes_neg = [], []
    for i in np.flatnonzero(lab != 0):
        d = np.abs((yaw - yaw[i] + 180.0) % 360.0 - 180.0)
        keep = d > exclude_deg
        P, N = emb[keep & (lab == 1)], emb[keep & (lab == -1)]
        if len(P) == 0 or len(N) == 0:
            continue
        pp, nn = P.mean(0), N.mean(0)
        pp, nn = pp / np.linalg.norm(pp), nn / np.linalg.norm(nn)
        (yes_pos if lab[i] == 1 else yes_neg).append(float(emb[i] @ pp - emb[i] @ nn) > 0.0)
    tpr = sum(yes_pos) / len(yes_pos) if yes_pos else None
    fpr = sum(yes_neg) / len(yes_neg) if yes_neg else None
    return {"n_pos": len(yes_pos), "n_neg": len(yes_neg), "tpr": None if tpr is None else round(tpr, 3),
            "fpr": None if fpr is None else round(fpr, 3)}


def main(argv=None) -> int:
    import t_vlm_compare as tc
    from vlnav.conditions import gate, label_frames, score
    from vlnav.tiling import region_crop
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--junction-yaw", nargs=2, type=float, action="append", required=True, metavar=("FROM", "TO"))
    ap.add_argument("--margin", type=float, default=15.0)
    ap.add_argument("--model", default=tc.BASELINE)
    ap.add_argument("--region", default="center", choices=["full", "center"])
    ap.add_argument("--min-yes", type=int, default=2)
    ap.add_argument("--dino", action="store_true", help="also score a DINOv2 junction prototype (leave-neighbours-out)")
    ap.add_argument("--vlm-test-backend", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    metas = [m for m in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if m.get("stem")]
    fdir = os.path.join(a.run_dir, "frames")
    frames = [load_frame(fdir, m["stem"])[0] for m in metas]
    yaw = rel_yaws([m["yaw_deg"] for m in metas])
    ranges = [tuple(r) for r in a.junction_yaw]
    conds = {n: {"prompt": p, "region": a.region, "positive": [list(r) for r in ranges], "margin_m": a.margin}
             for n, p in PROMPTS.items()}
    r = tc.evaluate_model(a.model, frames, yaw, conds, a.vlm_test_backend, no_4bit=False)
    out: Dict = {"model": a.model, "frames": len(frames), "ranges_deg": ranges, "result": r}
    if "error" in r:
        print("could not run:", r["error"])
    else:
        for n, v in r["conditions"].items():
            print(f"{n:<18} TPR {v['tpr']}  FPR {v['fpr']}  (pos {v['n_pos']}, neg {v['n_neg']}) -> {v['gate']}  {v['why']}")
        print(f"latency p50 {r['latency']['p50_s']} s")
    if a.dino:
        from vlnav.config import Config
        from vlnav.features import Embedder
        emb_model = Embedder(Config().features)
        emb = emb_model.embed(frames); emb_model.free()
        labels = label_frames(yaw, ranges, a.margin)
        out["dino"] = dino_loo(emb, yaw, labels)
        print("DINOv2 prototype (leave-neighbours-out):", out["dino"])
    json.dump(out, open(os.path.join(a.run_dir, "junction_test_report.json"), "w"), indent=2, default=float)
    print("saved:", os.path.join(a.run_dir, "junction_test_report.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
