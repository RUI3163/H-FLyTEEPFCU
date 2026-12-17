"""Pin X1 onto the map (offline). Run on the ground, sim NOT needed:
  python tools\\tag_x1.py --map-dir runs\\m2_<ts>\\map --landmarks landmarks.yaml
Writes runs/x1tag_<ts>/grounding.json (same schema as m4_ground) with grounding_method="map_annotation" and a contact
sheet of the goal nodes so you can SEE that they are at/just before the junction."""
from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.annotate import annotate_x1            # noqa: E402
from vlnav.config import Config                   # noqa: E402
from vlnav.landmarks import load_landmarks        # noqa: E402
from vlnav.map_store import load_map              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--landmarks", default="landmarks.yaml")
    a = ap.parse_args()
    cfg = Config()
    nodes, _e, _g, _m = load_map(a.map_dir)
    base = os.path.dirname(os.path.normpath(a.map_dir))
    lm = load_landmarks(a.landmarks)
    x1 = (lm["x1"]["n"] - lm["p0"]["n"], lm["x1"]["e"] - lm["p0"]["e"])
    res = annotate_x1(nodes, x1)
    out = os.path.join(cfg.runs_dir, f"x1tag_{datetime.now():%Y%m%d_%H%M%S}"); os.makedirs(out, exist_ok=True)
    rep = {"grounding_method": "map_annotation", "goal_node_ids": res["goal_node_ids"], "centroid_map_xy": res["centroid_map_xy"],
           "vlm_visual_check_real": False, "verified_by_vlm": False, "details": res}
    json.dump(rep, open(os.path.join(out, "grounding.json"), "w"), indent=2)
    tiles = []
    for r in res["goal_rows"][:6]:
        im = cv2.resize(cv2.imread(os.path.join(base, nodes[r]["image"])), (320, 240))
        cv2.putText(im, f"goal node {nodes[r]['id']} root {nodes[r]['root']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(im)
    if tiles:
        cv2.imwrite(os.path.join(out, "goal_nodes.png"), np.hstack(tiles))
    print(json.dumps(rep, indent=2)); print("saved:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
