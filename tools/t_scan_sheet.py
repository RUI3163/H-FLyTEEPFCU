"""One picture of a whole rotation scan:  python tools/t_scan_sheet.py --run-dir runs\\explore_junctionscan2_<ts> [--junction-yaw 40 80]

Every saved frame is tiled in rotation order and labelled with its heading (degrees clockwise from the first frame). Frames inside
the --junction-yaw range get a green border. Attach the resulting scan_sheet.jpg so the junction labels and the size of the
junction in the image can be checked by eye."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlnav.frameio import load_frame                                           # noqa: E402


def tile_sheet(frames: Sequence[np.ndarray], yaws: Sequence[float], ranges: Sequence[Tuple[float, float]] = (),
               cols: int = 6, tile_w: int = 320) -> np.ndarray:
    th = int(tile_w * frames[0].shape[0] / frames[0].shape[1])
    rows = math.ceil(len(frames) / cols)
    sheet = np.full((rows * th, cols * tile_w, 3), 30, np.uint8)
    for k, (f, y) in enumerate(zip(frames, yaws)):
        t = cv2.resize(f, (tile_w, th), interpolation=cv2.INTER_AREA)
        pos = any(lo <= y <= hi for lo, hi in ranges)
        if pos:
            cv2.rectangle(t, (0, 0), (tile_w - 1, th - 1), (0, 200, 0), 6)
        cv2.rectangle(t, (0, 0), (92, 22), (0, 0, 0), -1)
        cv2.putText(t, f"{y:5.0f} deg", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tile_w:(c + 1) * tile_w] = t
    return sheet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--junction-yaw", nargs=2, type=float, action="append", default=[], metavar=("FROM", "TO"))
    ap.add_argument("--cols", type=int, default=6)
    a = ap.parse_args(argv)
    metas = [m for m in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if m.get("stem")]
    fdir = os.path.join(a.run_dir, "frames")
    frames = [load_frame(fdir, m["stem"])[0] for m in metas]
    y0 = metas[0]["yaw_deg"]
    yaws = [(m["yaw_deg"] - y0) % 360.0 for m in metas]
    order = sorted(range(len(frames)), key=lambda i: yaws[i])
    sheet = tile_sheet([frames[i] for i in order], [yaws[i] for i in order], [tuple(r) for r in a.junction_yaw], a.cols)
    out = os.path.join(a.run_dir, "scan_sheet.jpg")
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("saved:", out, sheet.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
