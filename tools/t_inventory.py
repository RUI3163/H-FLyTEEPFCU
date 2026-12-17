"""Landmark inventory for scenario design. Run on the ground, simulator closed (the VLM needs the GPU):
  python tools\\t_inventory.py --run-dir runs\\explore_<name>_<ts> [--stride 1]
For every saved frame the VLM lists landmark-like things and picks a road layout. Writes next to the frames:
  inventory.json  (per frame + aggregated tags + road-layout segments along the path)
  route.png       (top-down path with distance ticks and your numbered marks; layout changes shaded)
  tags_sheet.png  (example frames for the most frequent landmark tags)
Ground-truth positions come from your own exploration flight and are used only to label WHERE along the path a tag occurs."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.config import Config                                              # noqa: E402
from vlnav.frameio import load_frame                                         # noqa: E402
from vlnav.inventory import (LAYOUT_PROMPT, TAG_PROMPT, aggregate_tags, classify_layout, layout_segments, parse_tags)  # noqa: E402
from vlnav.vlm_worker import VLMClient, VLMKind                              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stride", type=int, default=1, help="use every k-th saved frame")
    ap.add_argument("--device", default=None)
    ap.add_argument("--vlm-test-backend", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = Config()
    if a.device: cfg.vlm.device = a.device
    cfg.vlm.mode = "test" if a.vlm_test_backend else "qwen"
    idx = [json.loads(x) for x in open(os.path.join(a.run_dir, "index.jsonl"))]
    marks = [x for x in idx if x["kind"] == "mark"]
    frames_meta = [x for x in idx if x.get("stem")][:: max(1, a.stride)]
    fdir = os.path.join(a.run_dir, "frames")
    vlm = VLMClient(cfg.vlm); vlm.start()

    def ask(rgb, prompt, key, fake):
        rid = vlm.submit(VLMKind.CAPTION, {"rgb": rgb, "node_id": 0, "plan_id": 0, "prompt": prompt, "answer": fake}, key=key)
        while vlm.result(rid) is None:
            time.sleep(0.05)
        return vlm.result(rid).answer or ""

    out_frames, imgs, t0 = [], {}, time.time()
    for n, m in enumerate(frames_meta):
        rgb, _ = load_frame(fdir, m["stem"])
        if rgb is None:
            continue
        tags_raw = ask(rgb, TAG_PROMPT, f"t{m['i']}", "red-roof house, trees, parked car")
        lay_raw = ask(rgb, LAYOUT_PROMPT, f"l{m['i']}", "T-junction")
        out_frames.append({**m, "tags": parse_tags(tags_raw), "tags_raw": tags_raw, "layout": classify_layout(lay_raw), "layout_raw": lay_raw})
        imgs[m["i"]] = cv2.resize(rgb, (320, 240))
        if n % 10 == 0:
            print(f"{n + 1}/{len(frames_meta)} frames  ({time.time() - t0:.0f} s)")
    backend, degraded = vlm.backend_name, vlm.degraded_reason
    vlm.stop()
    tags = aggregate_tags(out_frames)
    segs = layout_segments(out_frames)
    rep = {"backend": backend, "degraded": degraded, "n_frames": len(out_frames), "path_m": idx[-1]["path_m"] if idx else 0.0,
           "marks": marks, "tags": tags, "layout_counts": dict(Counter(f["layout"] for f in out_frames)), "layout_segments": segs,
           "frames": out_frames}
    if degraded:
        rep["INVALID_RUN"] = f"VLM did not answer ({degraded}); tags and layouts are placeholders, ignore them"
        print("!!! INVALID RUN:", degraded)
    json.dump(rep, open(os.path.join(a.run_dir, "inventory.json"), "w"), indent=2)

    # ---- route.png: top-down path (E right, N up), distance ticks every 25 m, marks, layout changes ----
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 7))
        n_, e_ = np.array([f["n"] for f in out_frames]), np.array([f["e"] for f in out_frames])
        ax.plot(e_, n_, "-", color="#9fb3d9", lw=2, zorder=1)
        col = {"straight": "#8a94a0", "t_junction": "#C55A11", "crossroads": "#C55A11", "fork": "#C55A11", "bend_left": "#2F5597",
               "bend_right": "#2F5597", "dead_end": "#a00", "unknown": "#cccccc"}
        ax.scatter(e_, n_, c=[col[f["layout"]] for f in out_frames], s=16, zorder=2)
        for f in out_frames:
            if round(f["path_m"]) % 25 < 3 and f["path_m"] > 0:
                ax.annotate(f"{f['path_m']:.0f} m", (f["e"], f["n"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        for mk in marks:
            ax.plot(mk["e"], mk["n"], "*", color="#c00", ms=14, zorder=3); ax.annotate(str(mk["mark"]), (mk["e"], mk["n"]), fontsize=10, color="#c00", xytext=(6, 6), textcoords="offset points")
        ax.set_aspect("equal"); ax.set_xlabel("East (m, ground truth of your flight)"); ax.set_ylabel("North (m)")
        ax.set_title("Route: dots coloured by VLM road layout (orange = junction/fork, blue = bend, grey = straight)", fontsize=8)
        fig.savefig(os.path.join(a.run_dir, "route.png"), dpi=140, bbox_inches="tight"); plt.close(fig)
    except Exception as exc:                                                 # the plot is a convenience, not the result
        print("route.png skipped:", exc)

    # ---- tags_sheet.png: example frames for the top tags ----
    rows = []
    for t in tags[:8]:
        tiles = []
        for i in t["examples"][:4]:
            im = imgs[i].copy(); cv2.rectangle(im, (0, 0), (320, 22), (0, 0, 0), -1)
            cv2.putText(im, f"{t['tag']} #{i}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(im)
        while len(tiles) < 4:
            tiles.append(np.zeros((240, 320, 3), np.uint8))
        rows.append(np.hstack(tiles))
    if rows:
        cv2.imwrite(os.path.join(a.run_dir, "tags_sheet.png"), np.vstack(rows))
    print("\nTOP TAGS (frames, path range m):")
    for t in tags[:15]:
        print(f"  {t['tag']:<28} {t['n_frames']:>3}   {t['path_m_first']:>6.0f} - {t['path_m_last']:<6.0f}")
    print("\nROAD LAYOUT along the path:", rep["layout_counts"])
    for s in segs:
        print(f"  {s['path_m_first']:>6.0f} - {s['path_m_last']:<6.0f} m  {s['layout']}")
    print("saved:", a.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
