r"""Where are ALL the red cars the drone has already seen?  Reads the exploration runs you already flew (no simulator, no model, no new flight).
    python tools\t_redcar_map.py                         (every runs\explore_*)
    python tools\t_redcar_map.py runs\explore_E3_<ts> runs\explore_M3_<ts>
For every saved frame (RGB + depth + ground-truth pose in index.jsonl) the red blobs are found (same HSV rule as the red-car recogniser) and placed in the
world with the depth at the blob and the pose:  position = drone + depth * forward + depth * (2*cx-1) * right  (assumes a 90 deg horizontal camera, as the controller does).
Observations of the same car from different frames and runs are merged (6 m radius).  Writes redcars.csv and redcars_map.png (all flown paths in grey, every red car numbered,
the goals/landmarks of the scenario files as black crosses so you can see how accurate the positions are).  Positions are estimates (a few metres), not ground truth."""
import csv, glob, json, math, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.getcwd())
from vlnav.redblob import red_blobs

MIN_AREA, Z_MIN, Z_MAX, MERGE_M = 30, 6.0, 70.0, 6.0


def observations(run):
    idx = [json.loads(x) for x in open(os.path.join(run, "index.jsonl")) if x.strip()]
    obs, path = [], [(e["n"], e["e"]) for e in idx if e.get("n") is not None]
    fdir = os.path.join(run, "frames") if os.path.isdir(os.path.join(run, "frames")) else run
    for e in idx:
        if not e.get("stem"):
            continue
        rgb = os.path.join(fdir, f"{e['stem']}_rgb.png"); dp = os.path.join(fdir, f"{e['stem']}_depth.npy")
        if not (os.path.isfile(rgb) and os.path.isfile(dp)):
            continue
        bgr, depth = cv2.imread(rgb), np.load(dp)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]; dh, dw = depth.shape[:2]
        yaw = math.radians(e["yaw_deg"]); f = (math.cos(yaw), math.sin(yaw)); r = (-math.sin(yaw), math.cos(yaw))
        for b in red_blobs(bgr):
            if b["area"] < MIN_AREA:
                continue
            x0, x1 = int(b["x"] * dw / W), max(int((b["x"] + b["w"]) * dw / W), int(b["x"] * dw / W) + 1)
            y0, y1 = int(b["y"] * dh / H), max(int((b["y"] + b["h"]) * dh / H), int(b["y"] * dh / H) + 1)
            d = depth[y0:y1, x0:x1].astype(float).ravel()
            d = d[np.isfinite(d) & (d > 0.5) & (d < 500)]
            if not d.size:
                continue
            z = float(np.median(d))
            if not (Z_MIN <= z <= Z_MAX):
                continue
            lat = z * (2 * b["cx"] - 1)
            obs.append({"n": e["n"] + z * f[0] + lat * r[0], "e": e["e"] + z * f[1] + lat * r[1], "z": z, "area": b["area"], "run": os.path.basename(run), "path_m": e["path_m"]})
    return obs, path


def cluster(obs):
    cl = []
    for o in sorted(obs, key=lambda o: o["z"]):                         # nearest (most accurate) observations first
        for c in cl:
            if math.hypot(o["n"] - c["n"], o["e"] - c["e"]) <= MERGE_M:
                c["members"].append(o); w = [1.0 / m["z"] ** 2 for m in c["members"]]
                c["n"] = sum(wi * m["n"] for wi, m in zip(w, c["members"])) / sum(w); c["e"] = sum(wi * m["e"] for wi, m in zip(w, c["members"])) / sum(w)
                break
        else:
            cl.append({"n": o["n"], "e": o["e"], "members": [o]})
    return cl


def known_points():
    import yaml
    pts = []
    for f in sorted(glob.glob("scenario_*.yaml")):
        if any(f.endswith(f"_{s}.yaml") for s in ("W1", "W2", "W3", "L1", "L2", "L3")):
            continue
        try:
            d = yaml.safe_load(open(f, encoding="utf-8")) or {}
        except Exception:
            continue
        for k, lab in (("eval_goal", "goal"), ("landmark_gt", "landmark")):
            v = d.get(k)
            if isinstance(v, dict) and "n" in v and "e" in v:
                pts.append((os.path.basename(f)[9:-5] + " " + lab, float(v["n"]), float(v["e"])))
    return pts


def main():
    runs = [a for arg in sys.argv[1:] for a in (glob.glob(arg) or [arg])] or sorted(glob.glob(os.path.join("runs", "explore_*")))
    runs = [r for r in runs if os.path.isfile(os.path.join(r, "index.jsonl"))]
    if not runs:
        sys.exit("no exploration run with index.jsonl found")
    allobs, paths = [], {}
    for r in runs:
        o, p = observations(r); allobs += o; paths[r] = p
        print(f"{os.path.basename(r):40s} {len(o):4d} red observations")
    cl = [c for c in cluster(allobs) if len(c["members"]) >= 2]           # a car seen in one frame only is probably noise
    cl.sort(key=lambda c: (-len(c["members"])))
    rows = [{"id": i + 1, "n": round(c["n"], 1), "e": round(c["e"], 1), "observations": len(c["members"]), "closest_z_m": round(min(m["z"] for m in c["members"]), 1),
             "runs": ";".join(sorted({m["run"] for m in c["members"]}))} for i, c in enumerate(cl)]
    with open("redcars.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["id"]); w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} red cars (seen in >= 2 frames):")
    for r in rows:
        print(f"  #{r['id']:<3d} n {r['n']:8.1f}  e {r['e']:8.1f}   {r['observations']:3d} obs, closest {r['closest_z_m']:5.1f} m   {r['runs']}")
    kp = known_points()
    if kp and rows:
        print("\naccuracy check against the scenario files (nearest red car to each goal / landmark):")
        for name, n, e in kp:
            d, c = min((math.hypot(r["n"] - n, r["e"] - e), r["id"]) for r in rows)
            print(f"  {name:22s} nearest red car #{c} at {d:5.1f} m")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 10))
        for r, p in paths.items():
            if p: ax.plot([q[1] for q in p], [q[0] for q in p], color="0.75", lw=1)
        for r in rows:
            ax.plot(r["e"], r["n"], "r*", ms=11); ax.annotate(str(r["id"]), (r["e"], r["n"]), color="darkred", fontsize=9, xytext=(4, 4), textcoords="offset points")
        for name, n, e in kp:
            ax.plot(e, n, "kx"); ax.annotate(name, (e, n), fontsize=7, xytext=(3, -9), textcoords="offset points")
        ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)"); ax.set_aspect("equal"); ax.grid(alpha=.3)
        ax.set_title("Red cars seen in the exploration runs (stars) and scenario goals (crosses)")
        fig.savefig("redcars_map.png", dpi=130, bbox_inches="tight")
        print("saved redcars.csv and redcars_map.png")
    except Exception as exc:
        print("map not drawn:", exc, "| redcars.csv written")


if __name__ == "__main__":
    main()
