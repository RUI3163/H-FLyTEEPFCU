"""Build the 'ground below me is road' gate from frames of a recorded route that are over the road.
  python tools\\t_road_proto.py --run-dir runs\\explore_routeA2_20261103_100547 --frames 4 49 --out road_gate.npz
--frames A B = first and last frame NUMBER (the fNNNN in the sheet) to use. Prints the cosine of every frame in the run to the
gate so you can see where it would switch the road cue off."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlnav.frameio import load_frame                                           # noqa: E402
from vlnav.road import RoadGate, seed_token                                    # noqa: E402


def main(argv=None) -> int:
    from vlnav.config import Config
    from vlnav.features import Embedder
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--frames", nargs=2, type=int, required=True, metavar=("FROM", "TO"))
    ap.add_argument("--out", default="road_gate.npz")
    a = ap.parse_args(argv)
    metas = [m for m in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if m.get("stem")]
    frames = [load_frame(os.path.join(a.run_dir, "frames"), m["stem"])[0] for m in metas]
    em = Embedder(Config().features); grids = em.patch_grid(frames); em.free()
    num = [int("".join(ch for ch in str(m["stem"])[-5:] if ch.isdigit()) or -1) for m in metas]
    use = [i for i, n in enumerate(num) if a.frames[0] <= n <= a.frames[1]]
    gate = RoadGate.build(np.stack([seed_token(grids[i]) for i in use]))
    gate.save(a.out)
    print(f"saved {a.out}: built from {len(use)} frames, threshold {gate.thr:.3f}")
    for n, g in zip(num, grids):
        c = gate.cos(g)
        print(f"  f{n:04d}  cos {c:.3f}  {'road' if c >= gate.thr else 'NOT road'}{'   (training frame)' if a.frames[0] <= n <= a.frames[1] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
