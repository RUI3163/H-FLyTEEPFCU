"""GO / NO-GO check of the onboard detector on YOUR frames. Simulator closed. Examples:
  python tools\\t_yolo_check.py --run-dir runs\\explore_routeA2_<ts> --from-m 60 --to-m 135
  python tools\\t_yolo_check.py --image some_frame.png
Prints, per frame, what the onboard AI reports (category, confidence, colour, left/centre/right, track id) and the latency, and
writes yolo_check.png (contact sheet). If the red cars are NOT detected as car/truck here, the YOLO method cannot work on this
scene with the pretrained model: say so before flying (the fallback is a few labelled frames and a short fine-tune)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.onboard import OnboardPerception, YoloBackend, draw_detections, to_blobs   # noqa: E402


def check(frames, labels_txt, onboard, out_png=None, cols=4, width=400):
    rows, tiles = [], []
    for name, img in zip(labels_txt, frames):
        out = onboard.process(img)
        ds = out["dets"]
        red = to_blobs(ds, "red")
        rows.append({"frame": name, "n_vehicles": len(ds), "n_red_vehicles": len(red), "ms": round(out["latency_ms"]["total"], 1),
                     "detections": [d.to_dict() for d in ds]})
        print(f"{name:>14}: {len(ds)} vehicle(s), {len(red)} red | {out['latency_ms']['total']:.0f} ms | " +
              "; ".join(f"{d.label} {d.conf:.2f} {d.colour} {d.side}" for d in ds))
        vis = draw_detections(img, ds, width=width)
        cv2.putText(vis, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(vis)
    if out_png and tiles:
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(out_png, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    st = onboard.stats()
    summary = {"frames": len(rows), "frames_with_vehicle": sum(1 for r in rows if r["n_vehicles"]),
               "frames_with_red_vehicle": sum(1 for r in rows if r["n_red_vehicles"]), "latency_ms": st["latency_ms"]["total"]}
    print("summary:", json.dumps(summary))
    return {"summary": summary, "frames": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--image")
    ap.add_argument("--from-m", type=float, default=0.0)
    ap.add_argument("--to-m", type=float, default=1e9)
    ap.add_argument("--max-frames", type=int, default=24)
    ap.add_argument("--yolo-model", default="yolo11n.pt")
    ap.add_argument("--yolo-device", default="cpu")
    ap.add_argument("--yolo-imgsz", type=int, default=640)
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    a = ap.parse_args()
    if not (a.run_dir or a.image):
        ap.error("give --run-dir or --image")
    names, frames = [], []
    if a.image:
        names, frames = [os.path.basename(a.image)], [cv2.imread(a.image)]
    else:
        idx = [json.loads(x) for x in open(os.path.join(a.run_dir, "index.jsonl")) if x.strip()]
        sel = [m for m in idx if m.get("stem") and a.from_m <= m["path_m"] <= a.to_m]
        step = max(1, len(sel) // a.max_frames)
        for m in sel[::step]:
            names.append(f"{m['path_m']:.0f} m"); frames.append(cv2.imread(os.path.join(a.run_dir, "frames", f"{m['stem']}_rgb.png")))
    ob = OnboardPerception(YoloBackend(a.yolo_model, a.yolo_imgsz, a.yolo_conf, a.yolo_device), min_conf=a.yolo_conf)
    out_dir = a.run_dir or os.path.dirname(os.path.abspath(a.image))
    rep = check(frames, names, ob, os.path.join(out_dir, "yolo_check.png"))
    json.dump(rep, open(os.path.join(out_dir, "yolo_check.json"), "w"), indent=2)
    print("saved yolo_check.png and yolo_check.json in", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
