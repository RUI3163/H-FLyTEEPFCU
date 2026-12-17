"""Contact sheet of the frames in a path range, labelled with path_m, so you can eyeball them.
  python tools\\t_peek.py --run-dir runs\\explore_routeA2_<timestamp> --from 0 --to 4 --out peek_start.png
  python tools\\t_peek.py --run-dir runs\\explore_routeA2_<timestamp> --from 70 --to 100 --out peek_70_100.png"""
import argparse, json, os, sys
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True); ap.add_argument("--from", dest="a", type=float, required=True)
ap.add_argument("--to", dest="b", type=float, required=True); ap.add_argument("--out", default="peek.png")
ap.add_argument("--cols", type=int, default=4); ap.add_argument("--width", type=int, default=480)
a = ap.parse_args()
idx = [json.loads(x) for x in open(os.path.join(a.run_dir, "index.jsonl")) if x.strip()]
sel = [e for e in idx if e.get("stem") and a.a <= e["path_m"] <= a.b]
if not sel:
    sys.exit("no frames in that range")
tiles = []
for e in sel:
    img = cv2.imread(os.path.join(a.run_dir, "frames", f"{e['stem']}_rgb.png"))
    if img is None:
        continue
    h = int(img.shape[0] * a.width / img.shape[1]); img = cv2.resize(img, (a.width, h))
    cv2.rectangle(img, (0, 0), (a.width, 26), (0, 0, 0), -1)
    cv2.putText(img, f"{e['stem']}  path {e['path_m']:.1f} m  yaw {e['yaw_deg']:.0f}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    tiles.append(img)
while len(tiles) % a.cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
cv2.imwrite(a.out, np.vstack(rows)); print("wrote", a.out, "frames:", len(sel))
