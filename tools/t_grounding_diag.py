"""Why does grounding miss X1?  Measures, against ground truth (EVALUATION ONLY):
  A  OpenCLIP: for several prompt sets, how well does the score separate nodes within 5 m of X1 from the rest (AUC; 0.5 = chance)
  B  Qwen (optional): yes-rate on nodes near X1 vs far from X1, for several prompts
Also writes contact sheets of near and far nodes so the images can be inspected.
  python tools\\t_grounding_diag.py --map-dir runs\\m2_<ts>\\map --landmarks landmarks.yaml [--vlm-mode qwen] [--device cpu] [--n-probe 6]
Run from the repo root. Models run one at a time (CLIP first, freed, then Qwen)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.config import Config                                    # noqa: E402
from vlnav.grounding import NEG_PROMPTS, POS_PROMPTS, ClipScorer, clip_scores    # noqa: E402
from vlnav.tiling import make_tiles      # noqa: E402
from vlnav.grounding_eval import auc, prompt_set_report, view_mask, yes_rates_by_group      # noqa: E402
from vlnav.landmarks import load_landmarks                         # noqa: E402
from vlnav.map_store import load_map                               # noqa: E402
from vlnav.vlm_worker import GROUND_PROMPT, VLMClient, VLMKind    # noqa: E402

PROMPT_SETS = {
    "current_contrast": (POS_PROMPTS, NEG_PROMPTS),
    "current_pos_only": (POS_PROMPTS, None),
    "cross_street_ahead": (("a street crossing another street ahead", "a road meeting a cross street seen from a drone",
                            "a T-junction between two roads"), NEG_PROMPTS),
    "cross_street_pos_only": (("a street crossing another street ahead", "a road meeting a cross street seen from a drone",
                               "a T-junction between two roads"), None),
    "short_words": (("an intersection", "a crossroads"), ("a straight road", "a house")),
}
VLM_PROMPTS = {
    "current": GROUND_PROMPT,
    "cross": "Do you see a road crossing another road in this image? Answer YES or NO.",
    "ahead": "Is there an intersection of two roads visible ahead of or below the camera? Answer YES or NO.",
    "layout": "Does the road ahead cross or meet another road within the visible distance? Answer YES or NO.",
}
TILE_PROMPTS = ("cross", "layout")
SWEEP = [("Qwen/Qwen3-VL-2B-Instruct", 448), ("Qwen/Qwen3-VL-2B-Instruct", 640), ("Qwen/Qwen3-VL-4B-Instruct", 640)]
SWEEP_4B = [("Qwen/Qwen3-VL-4B-Instruct", 448), ("Qwen/Qwen3-VL-4B-Instruct", 640)]


def label(img, text):
    img = cv2.resize(img, (320, 240))
    cv2.rectangle(img, (0, 0), (320, 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def sheet(imgs, texts, cols=3):
    tiles = [label(i, t) for i, t in zip(imgs, texts)]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def spaced(rows, k):
    rows = list(rows)
    if len(rows) <= k:
        return rows
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, k)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--landmarks", default="landmarks.yaml")
    ap.add_argument("--vlm-mode", choices=["none", "qwen"], default="none")
    ap.add_argument("--device", default=None)
    ap.add_argument("--vlm-test-backend", action="store_true", help=argparse.SUPPRESS)   # smoke tests only
    ap.add_argument("--n-probe", type=int, default=14, help="junction-ahead and far nodes each sent to the VLM")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--max-side", type=int, default=None, help="longest image side sent to the VLM (default 448)")
    ap.add_argument("--sweep-set", choices=["all", "4b"], default="all", help="with --sweep: which setups to run")
    ap.add_argument("--tiles", action="store_true", help="also run the paper-style full-image + overlapping-tiles test (any-tile YES)")
    ap.add_argument("--skip-clip", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="run 2B@448, 2B@640 and 4B@640 one after another")
    a = ap.parse_args()
    cfg = Config()
    if a.device: cfg.grounding.device = cfg.vlm.device = a.device
    cfg.vlm.mode = "test" if a.vlm_test_backend else "qwen"
    out = os.path.join(cfg.runs_dir, f"gdiag_{datetime.now():%Y%m%d_%H%M%S}"); os.makedirs(out, exist_ok=True)
    nodes, _e, _g, _m = load_map(a.map_dir)
    base = os.path.dirname(os.path.normpath(a.map_dir))
    imgs = [cv2.imread(os.path.join(base, n["image"])) for n in nodes]
    lm = load_landmarks(a.landmarks)
    x1 = (lm["x1"]["n"] - lm["p0"]["n"], lm["x1"]["e"] - lm["p0"]["e"])
    d_gt = np.array([math.hypot(n["gt"][0] - x1[0], n["gt"][1] - x1[1]) for n in nodes])
    gtn = np.array([n["gt"][0] for n in nodes]); gte = np.array([n["gt"][1] for n in nodes]); gty = np.array([n["gt"][2] for n in nodes])
    hd = lm.get("road_heading_deg", 0.0)
    view = view_mask(gtn, gte, gty, x1, hd, 0.0, 25.0)                       # facing X1, junction 0-25 m ahead
    facing = view_mask(gtn, gte, gty, x1, hd, -1e9, 1e9)                     # any node facing along the road toward north
    far_out = facing & (np.array([x1[0] - n for n in gtn]) > 40.0)
    rep = {"n_nodes": len(nodes), "n_within_5m": int((d_gt <= 5).sum()), "n_view_junction_ahead_0_25m": int(view.sum()),
           "n_facing_road_dir": int(facing.sum()), "n_far_outbound_gt40m": int(far_out.sum())}

    rep["A_clip"] = {}
    clip = None if a.skip_clip else ClipScorer(cfg.grounding)
    emb = None if a.skip_clip else clip.encode_images(imgs)
    for name, (pos, neg) in ({} if a.skip_clip else PROMPT_SETS).items():
        s = clip_scores(emb, clip.encode_text(pos), clip.encode_text(neg) if neg else None)
        rep["A_clip"][name] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in prompt_set_report(s, d_gt).items()}
        rep["A_clip"][name]["auc_view_ahead_vs_rest"] = round(auc(s, view), 3)                  # direction-aware positives
        rep["A_clip"][name]["auc_view_ahead_vs_facing_rest"] = round(auc(s[facing], view[facing]), 3)
        print(name, rep["A_clip"][name])
    if clip is not None:
        clip.free(); del clip

    near = np.where(view)[0]; far = np.where(far_out)[0]                      # probe: junction ahead vs far outbound views
    nr, fr = spaced(near, a.n_probe), spaced(far, a.n_probe)
    cv2.imwrite(os.path.join(out, "near_x1.png"), sheet([imgs[r] for r in nr], [f"node {nodes[r]['id']} d={d_gt[r]:.1f}m" for r in nr]))
    cv2.imwrite(os.path.join(out, "far_from_x1.png"), sheet([imgs[r] for r in fr], [f"node {nodes[r]['id']} d={d_gt[r]:.1f}m" for r in fr]))

    if a.vlm_mode == "qwen":
        configs = (SWEEP_4B if a.sweep_set == "4b" else SWEEP) if a.sweep else [(a.model_id or cfg.vlm.model_id, a.max_side or cfg.vlm.max_side_px)]
        probe = list(nr) + list(fr)
        is_pos = [True] * len(nr) + [False] * len(fr)
        rep["B_vlm"] = {}
        for model_id, side in configs:
            cfg.vlm.model_id, cfg.vlm.max_side_px = model_id, side
            tag = f"{model_id.split('/')[-1]}@{side}px"
            vlm = VLMClient(cfg.vlm); vlm.start()
            entry = {}

            def ask(kind, r, prompt, key):
                rid = vlm.submit(kind, {"rgb": imgs[r], "node_id": nodes[r]["id"], "plan_id": 0, "prompt": prompt}, key=key)
                while vlm.result(rid) is None:
                    time.sleep(0.05)
                return vlm.result(rid)

            t0 = time.time()
            entry["describe"] = {f"node_{nodes[r]['id']}_d{d_gt[r]:.0f}m": ask(VLMKind.CAPTION, r,
                                 "Describe the road layout in this image in two sentences.", f"cap{r}").answer for r in list(nr[:2]) + list(fr[:1])}
            for pname, prompt in VLM_PROMPTS.items():
                res = [ask(VLMKind.GROUNDING, r, prompt, f"{pname}{r}") for r in probe]
                entry[pname] = {"prompt": prompt, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in
                                yes_rates_by_group([x.answer for x in res], is_pos).items()},
                                "raw_text_sample": [x.raw for x in res[:3]] + [x.raw for x in res[-3:]]}
                print(tag, pname, "yes(junction)=%.2f yes(none)=%.2f" % (entry[pname]["yes_rate_junction_ahead"], entry[pname]["yes_rate_no_junction"]))
            if a.tiles:
                tile_imgs = {r: make_tiles(imgs[r]) for r in probe}
                for pname in TILE_PROMPTS:
                    per_tile, any_ans = {}, []
                    for r in probe:
                        answers = {}
                        for tname, timg in tile_imgs[r]:
                            rid = vlm.submit(VLMKind.GROUNDING, {"rgb": timg, "node_id": nodes[r]["id"], "plan_id": 0, "prompt": VLM_PROMPTS[pname]}, key=f"tile{pname}{r}{tname}")
                            while vlm.result(rid) is None:
                                time.sleep(0.05)
                            answers[tname] = vlm.result(rid).answer
                        any_ans.append("YES" if "YES" in answers.values() else "NO")
                        for tname, ans in answers.items():
                            per_tile.setdefault(tname, []).append(ans)
                    entry[f"tiles_{pname}"] = {"prompt": VLM_PROMPTS[pname], "any_tile": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in
                                               yes_rates_by_group(any_ans, is_pos).items()},
                                               "per_tile": {t: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in yes_rates_by_group(ans, is_pos).items()}
                                                            for t, ans in per_tile.items()}}
                    print(tag, "tiles", pname, entry[f"tiles_{pname}"]["any_tile"])
            entry["backend"], entry["degraded"], entry["seconds"] = vlm.backend_name, vlm.degraded_reason, round(time.time() - t0, 1)
            entry["latency"] = vlm.latency_stats()
            if vlm.degraded_reason:                               # the rule backend answers YES to everything: NOT a model result
                entry["INVALID_RUN"] = f"model did not answer ({vlm.degraded_reason}); rates below are the rule fallback, ignore them"
                for k, v in entry.items():
                    if isinstance(v, dict) and "prompt" in v:
                        v.update(yes_rate_junction_ahead=None, yes_rate_no_junction=None, separation=None)
                        v.pop("any_tile", None); v.pop("per_tile", None)
                print("!!! INVALID RUN", tag, vlm.degraded_reason)
            rep["B_vlm"][tag] = entry
            vlm.stop()
            json.dump(rep, open(os.path.join(out, "diag.json"), "w"), indent=2)      # keep partial results if a config fails
    json.dump(rep, open(os.path.join(out, "diag.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2)); print("saved:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
