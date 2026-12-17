"""Look at the road-centre cue on recorded frames (no simulator):
  python tools\\t_road_mask.py --run-dir runs\\explore_routeA2_20261103_100547 --every 4
Writes road_sheet.jpg into the run folder: every Nth frame with the road region tinted green and the road centre at three image rows
(red dots), plus the offset numbers. Send the sheet so the cue can be judged by eye before it steers anything."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlnav.frameio import load_frame                                           # noqa: E402
from vlnav.road import BANDS, patch_road_mask, region_from_mask, road_center, road_mask  # noqa: E402


def overlay(bgr: np.ndarray, label: str, mask=None) -> np.ndarray:
    out = bgr.copy()
    mask = road_mask(bgr) if mask is None else mask
    reg = region_from_mask(mask)
    if reg is not None:
        out[reg] = (0.55 * out[reg] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    rc = road_center(bgr, mask=mask)
    h, w = out.shape[:2]
    txt = "NO ROAD" if rc is None else f"near {rc['offset_near']:+.2f} far {rc['offset_far']:+.2f}"
    if rc is not None:
        for name, fy in zip(("far", "mid", "near"), BANDS):
            if name in rc["bands"]:
                cv2.circle(out, (int((rc["bands"][name][0] + 0.5) * w), int(fy * h)), 6, (0, 0, 255), -1)
    cv2.line(out, (w // 2, h - 1), (w // 2, int(0.8 * h)), (255, 255, 255), 1)
    cv2.rectangle(out, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(out, f"{label}  {txt}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--max", type=int, default=24)
    ap.add_argument("--gate", default=None, help="road_gate.npz from t_road_proto.py: switch the cue off when the ground below is not road")
    ap.add_argument("--dino", action="store_true", help="road = patches that look like the ground below the UAV (DINOv2)")
    a = ap.parse_args(argv)
    metas = [m for m in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if m.get("stem")]
    pick = metas[::max(1, a.every)][:a.max]
    tiles = []
    frames = [load_frame(os.path.join(a.run_dir, "frames"), m["stem"])[0] for m in pick]
    masks = [None] * len(frames)
    if a.dino:
        from vlnav.config import Config
        from vlnav.features import Embedder
        em = Embedder(Config().features); grids = em.patch_grid(frames); em.free()
        sz = (frames[0].shape[1], frames[0].shape[0])
        masks = [patch_road_mask(g, sz) for g in grids]
    notes = [""] * len(frames)
    if a.gate:
        from vlnav.road import RoadGate
        gate = RoadGate.load(a.gate)
        for i, g in enumerate(grids):
            c = gate.cos(g); notes[i] = f" g{c:.2f}"
            if c < gate.thr:
                masks[i] = np.zeros((frames[0].shape[0], frames[0].shape[1]), np.uint8)
    for m, f, mk, nt in zip(pick, frames, masks, notes):
        t = overlay(f, str(m["stem"])[-8:] + nt, mk)
        tiles.append(cv2.resize(t, (400, int(400 * t.shape[0] / t.shape[1]))))
    th, tw = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / a.cols)
    sheet = np.full((rows * th, a.cols * tw, 3), 30, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, a.cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    out = os.path.join(a.run_dir, "road_sheet_dino.jpg" if a.dino else "road_sheet.jpg")
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("saved:", out, f"({len(tiles)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
