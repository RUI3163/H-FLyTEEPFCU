"""Cross-scan test of the junction cue: build it on one rotation scan, test it on the other, and back.
  python tools\\t_junction_cross.py --scan runs\\explore_junctionscan2_<ts> 260 300 --scan runs\\explore_junctionscan3_<ts> 262 299
Each --scan takes a run folder and the heading range (deg clockwise from its first frame) where the target junction is in view.
Variants: mean prototype or k-NN (k=1,3) x CLS or patch-mean DINOv2 pooling. The scan replay needs 3 consecutive YES steps
(frames closer than 5 deg in heading are one step). Writes junction_cross_report.json to the current folder."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from vlnav.conditions import label_frames                                      # noqa: E402
from vlnav.junction import JunctionPrototype, KnnJunction                      # noqa: E402
import t_junction_check as jc                                                  # noqa: E402


def make_scorer(kind: str, emb: np.ndarray, lab):
    if kind == "mean":
        P = JunctionPrototype.build(emb, lab)
        sp = np.mean([P.score(e) for e in emb[np.asarray(lab) == 1]]); sn = np.mean([P.score(e) for e in emb[np.asarray(lab) == -1]])
        P.margin = float((sp + sn) / 2.0)
        return P
    return KnnJunction.build(emb, lab, k=int(kind[3:]))


def cross(train: dict, test: dict, kind: str, margin_deg: float = 15.0, need: int = 3) -> dict:
    lab = np.where(np.asarray(train["keep"]), label_frames(list(train["yaw"]), train["ranges"], margin_deg), 0)
    scorer = make_scorer(kind, train["emb"], lab)
    return jc.evaluate(scorer, test["emb"], test["yaw"], test["ranges"], margin_deg, need, test["keep"])


def load_scan(path: str, ranges, emb_fn) -> dict:
    from vlnav.frameio import load_frame
    metas = [m for m in (json.loads(l) for l in open(os.path.join(path, "index.jsonl"))) if m.get("stem")]
    frames = [load_frame(os.path.join(path, "frames"), m["stem"])[0] for m in metas]
    y0 = metas[0]["yaw_deg"]
    return {"path": path, "frames": frames, "yaw": [(m["yaw_deg"] - y0) % 360.0 for m in metas],
            "keep": [m.get("alt", 99.0) >= 3.0 for m in metas], "ranges": [tuple(r) for r in ranges]}


def main(argv=None) -> int:
    from vlnav.config import Config
    from vlnav.features import Embedder
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", nargs=3, action="append", required=True, metavar=("RUN_DIR", "FROM", "TO"))
    ap.add_argument("--margin", type=float, default=15.0)
    ap.add_argument("--need", type=int, default=3)
    a = ap.parse_args(argv)
    scans = [load_scan(d, [(float(f), float(t))], None) for d, f, t in a.scan]
    rows = []
    for pooling in ("cls", "mean"):
        cfg = Config().features; cfg.pooling = pooling
        em = Embedder(cfg)
        for s in scans:
            s["emb"] = em.embed(s["frames"])
        em.free()
        for kind in ("mean", "knn1", "knn3"):
            for i, tr in enumerate(scans):
                for j, te in enumerate(scans):
                    if i == j:
                        continue
                    r = cross(tr, te, kind, a.margin, a.need)
                    rows.append({"pooling": pooling, "scorer": kind, "train": os.path.basename(tr["path"]),
                                 "test": os.path.basename(te["path"]), **r})
    print(f"{'pool':<5}{'scorer':<7}{'train->test':<34}{'TPR':>6}{'FPR':>6}  scan stop   gate")
    for r in rows:
        print(f"{r['pooling']:<5}{r['scorer']:<7}{r['train'][-24:] + '->' + r['test'][-8:]:<34}{str(r['tpr']):>6}{str(r['fpr']):>6}  "
              f"{str(r['scan_stops_at_yaw']):>6} {'ok ' if r['scan_stop_in_range'] else 'BAD'}  {r['gate']}")
    json.dump(rows, open("junction_cross_report.json", "w"), indent=2)
    print("saved: junction_cross_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
