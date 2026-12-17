"""Build the junction prototype file from a recorded rotation scan.
  python tools/t_build_junction_proto.py --run-dir runs\\explore_junctionscan2_<ts> --junction-yaw 260 300 --out junction_proto.npz
Frames inside --junction-yaw are positives, frames farther than --margin degrees from it are negatives (frame 0, taken on the
ground, is skipped when its altitude is below --min-alt). The decision margin is the midpoint between the mean positive and the
mean negative score of the training frames."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlnav.conditions import label_frames                                      # noqa: E402
from vlnav.junction import JunctionPrototype                                   # noqa: E402


def build(emb: np.ndarray, yaw, ranges, margin_deg: float = 15.0, keep=None) -> JunctionPrototype:
    lab = np.asarray(label_frames(list(yaw), ranges, margin_deg))
    if keep is not None:
        lab = np.where(np.asarray(keep), lab, 0)
    proto = JunctionPrototype.build(emb, lab)
    s_pos = np.mean([proto.score(e) for e in emb[lab == 1]])
    s_neg = np.mean([proto.score(e) for e in emb[lab == -1]])
    proto.margin = float((s_pos + s_neg) / 2.0)
    return proto


def main(argv=None) -> int:
    from vlnav.config import Config
    from vlnav.features import Embedder
    from vlnav.frameio import load_frame
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--junction-yaw", nargs=2, type=float, action="append", required=True, metavar=("FROM", "TO"))
    ap.add_argument("--margin", type=float, default=15.0)
    ap.add_argument("--min-alt", type=float, default=3.0)
    ap.add_argument("--out", default="junction_proto.npz")
    a = ap.parse_args(argv)
    metas = [m for m in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if m.get("stem")]
    frames = [load_frame(os.path.join(a.run_dir, "frames"), m["stem"])[0] for m in metas]
    y0 = metas[0]["yaw_deg"]
    yaw = [(m["yaw_deg"] - y0) % 360.0 for m in metas]
    keep = [m.get("alt", 99.0) >= a.min_alt for m in metas]
    em = Embedder(Config().features); emb = em.embed(frames); em.free()
    proto = build(emb, yaw, [tuple(r) for r in a.junction_yaw], a.margin, keep)
    proto.save(a.out)
    print(f"saved {a.out}: {proto.n_pos} positive / {proto.n_neg} negative frames, margin {proto.margin:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
