"""Where is the red object in each frame?  Writes redblob.csv + redblob.png (overlay sheet) in the run folder.
  python tools\\t_redblob.py --run-dir runs\\explore_routeA2_<timestamp>"""
import argparse, csv, json, os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.redblob import red_blobs   # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--width", type=int, default=320)
    a = ap.parse_args()
    idx = [json.loads(x) for x in open(os.path.join(a.run_dir, "index.jsonl")) if x.strip()]
    rows, tiles = [], []
    for e in idx:
        if not e.get("stem"):
            continue
        img = cv2.imread(os.path.join(a.run_dir, "frames", f"{e['stem']}_rgb.png"))
        if img is None:
            continue
        bl = red_blobs(img)
        for b in bl[:3]:
            rows.append(dict(stem=e["stem"], path_m=e["path_m"], **b))
        vis = img.copy()
        for b in bl[:3]:
            cv2.rectangle(vis, (b["x"] - 4, b["y"] - 4), (b["x"] + b["w"] + 4, b["y"] + b["h"] + 4), (0, 255, 255), 2)
        hh = int(vis.shape[0] * a.width / vis.shape[1]); vis = cv2.resize(vis, (a.width, hh))
        cv2.putText(vis, f"{e['path_m']:.0f}m", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(vis)
    with open(os.path.join(a.run_dir, "redblob.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "path_m", "area", "cx", "cy", "x", "y", "w", "h"]); w.writeheader(); w.writerows(rows)
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(a.run_dir, "redblob.png"), sheet); print("wrote redblob.csv and redblob.png in", a.run_dir)
