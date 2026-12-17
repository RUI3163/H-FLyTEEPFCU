"""Camera-based localisation along the route, offline.

  1) build the route map from a recorded run with known positions:
     python tools\\t_route_loc.py build --run-dir runs\\explore_routeA2_20261103_100547 --out route_map.npz
  2) localise another recording against it and compare with ground truth and with odometry alone:
     python tools\\t_route_loc.py eval --map route_map.npz --run-dir runs\\explore_routeA2rev_20261103_130718

eval replays the frames in recording order. Odometry is simulated from the true positions with the flight's error model (speed scale
N(0, 1.5%) plus 3% over-read option and heading bias N(0, 1 deg)), starting from the true start of the replay (the known P0). For every
frame: true distance along the road, odometry-only estimate, camera-corrected estimate. Writes route_loc_report.json."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlnav.frameio import load_frame                                           # noqa: E402
from vlnav.route_loc import RouteLocalizer, RouteMap, along_route, select_reference  # noqa: E402


def load_run(run_dir: str):
    return [m for m in (json.loads(l) for l in open(os.path.join(run_dir, "index.jsonl"))) if m.get("stem")]


def embed_run(metas, run_dir):
    from vlnav.config import Config
    from vlnav.features import Embedder
    frames = [load_frame(os.path.join(run_dir, "frames"), m["stem"])[0] for m in metas]
    em = Embedder(Config().features); e = em.embed(frames); em.free()
    return e


def simulate_odometry(xy: np.ndarray, over_read: float, scale_sigma: float, bias_deg: float, rng) -> np.ndarray:
    """Dead reckoning from true displacements: speed scale, heading bias; relative to the first position."""
    d = np.diff(xy, axis=0)
    s = 1.0 + over_read + rng.normal(0, scale_sigma)
    a = math.radians(rng.normal(0, bias_deg))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    inc = (d * s) @ R.T
    return np.vstack([[0.0, 0.0], np.cumsum(inc, axis=0)])


def evaluate(rmap: RouteMap, emb: np.ndarray, xy: np.ndarray, over_read: float = 0.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    odo = simulate_odometry(xy, over_read, 0.015, 1.0, rng)
    rl = RouteLocalizer(rmap, xy[0])
    rows = []
    for k in range(len(xy)):
        r = rl.step(emb[k], odo[k])
        s_true = along_route(xy[k], xy[0])
        rows.append({"k": k, "s_true": round(s_true, 1), "s_odo": r["s_odo"], "s_est": r["s_est"], "fix": r["fix"], "reason": r["reason"]})
    st = np.array([r["s_true"] for r in rows]); so = np.array([r["s_odo"] for r in rows]); se = np.array([r["s_est"] for r in rows])
    fixes = [r for r in rows if r["fix"]]
    half = len(rows) // 2
    return {"frames": len(rows), "fixes": len(fixes),
            "odo_err_median_m": round(float(np.median(np.abs(so - st))), 2), "est_err_median_m": round(float(np.median(np.abs(se - st))), 2),
            "odo_err_last_m": round(float(abs(so[-1] - st[-1])), 2), "est_err_last_m": round(float(abs(se[-1] - st[-1])), 2),
            "odo_err_second_half_median_m": round(float(np.median(np.abs(so[half:] - st[half:]))), 2),
            "est_err_second_half_median_m": round(float(np.median(np.abs(se[half:] - st[half:]))), 2), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--run-dir", required=True); b.add_argument("--out", default="route_map.npz")
    e = sub.add_parser("eval"); e.add_argument("--map", required=True); e.add_argument("--run-dir", required=True)
    e.add_argument("--over-read", type=float, default=0.10, help="extra odometry over-read (the flight showed about 10 percent)")
    a = ap.parse_args(argv)
    metas = load_run(a.run_dir)
    idx = select_reference(metas)
    sel = [metas[i] for i in idx]
    emb = embed_run(sel, a.run_dir)
    xy = np.array([[m["n"], m["e"]] for m in sel])
    if a.cmd == "build":
        rm = RouteMap.build(emb, xy); rm.save(a.out)
        print(f"saved {a.out}: {len(rm.emb)} reference frames of {len(metas)}, spacing {rm.spacing:.1f} m, east {xy[:,1].max():.0f} to {xy[:,1].min():.0f}")
        return 0
    rm = RouteMap.load(a.map)
    r = evaluate(rm, emb, xy, a.over_read)
    print(f"frames {r['frames']}  fixes {r['fixes']}")
    print(f"error along the road, median:   odometry {r['odo_err_median_m']} m   camera-corrected {r['est_err_median_m']} m")
    print(f"error at the end of the replay: odometry {r['odo_err_last_m']} m   camera-corrected {r['est_err_last_m']} m")
    print(f"error, second half, median:     odometry {r['odo_err_second_half_median_m']} m   camera-corrected {r['est_err_second_half_median_m']} m")
    json.dump(r, open(os.path.join(a.run_dir, "route_loc_report.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
