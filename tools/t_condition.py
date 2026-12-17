"""Gate each scenario condition on your labelled exploration frames. Simulator closed. Example:
  python tools\\t_condition.py --run-dir runs\\explore_routeA_<ts> --conditions conditions.yaml [--tiles]
conditions.yaml:
  conditions:
    red_car_right:
      prompt: "Is there a red car parked on the right side of the road? Answer YES or NO."
      region: right_half          # optional: full | right_half | left_half | center  (side = geometry, not the VLM's left/right)
      positive: [[100, 125]]      # path_m ranges (from index.jsonl / route.png) where the condition is TRUE
      margin_m: 5                 # frames this close to a range edge are ignored
      ignore: [[128, 999]]        # optional: path ranges you cannot label (detours); those frames are skipped
Writes condition_report.json next to the frames. Pass = TPR >= 0.7 and FPR <= 0.1 with enough labelled frames."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.conditions import gate, label_frames, score                       # noqa: E402
from vlnav.config import Config                                              # noqa: E402
from vlnav.frameio import load_frame                                         # noqa: E402
from vlnav.tiling import make_tiles, region_crop                                          # noqa: E402
from vlnav.vlm_worker import VLMClient, VLMKind                              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--tiles", action="store_true", help="also test full frame + overlapping crops (any crop says YES)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--no-4bit", action="store_true", help="fp16 (small models)")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--vlm-test-backend", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = Config()
    cfg.vlm.mode = "test" if a.vlm_test_backend else "qwen"
    if a.model_id: cfg.vlm.model_id = a.model_id
    if a.no_4bit: cfg.vlm.load_4bit = False
    if a.max_side: cfg.vlm.max_side_px = a.max_side
    conds = yaml.safe_load(open(a.conditions, encoding="utf-8"))["conditions"]
    idx = [json.loads(x) for x in open(os.path.join(a.run_dir, "index.jsonl"))]
    metas = [x for x in idx if x.get("stem")]
    fdir = os.path.join(a.run_dir, "frames")
    frames = [load_frame(fdir, m["stem"])[0] for m in metas]
    vlm = VLMClient(cfg.vlm); vlm.start()

    def ask(img, prompt, key):
        rid = vlm.submit(VLMKind.GROUNDING, {"rgb": img, "node_id": 0, "plan_id": 0, "prompt": prompt, "answer": "YES"}, key=key)
        while vlm.result(rid) is None:
            time.sleep(0.05)
        return vlm.result(rid).answer

    report = {"backend": None, "conditions": {}}
    pm = [m["path_m"] for m in metas]
    for name, c in conds.items():
        labels = label_frames(pm, [tuple(r) for r in c["positive"]], float(c.get("margin_m", 5.0)),
                              [tuple(r) for r in c.get("ignore", [])])
        region = c.get("region", "full")
        crops = [region_crop(f, region) for f in frames]
        modes = {region: [ask(f, c["prompt"], f"{name}f{i}") for i, f in enumerate(crops)]}
        if a.tiles:
            modes["any_tile"] = []
            for i, f in enumerate(crops):
                ans = [ask(t, c["prompt"], f"{name}t{i}{tn}") for tn, t in make_tiles(f)]
                modes["any_tile"].append("YES" if "YES" in ans else "NO")
        report["conditions"][name] = {"prompt": c["prompt"], "positive_ranges_m": c["positive"], "modes": {}}
        for mode, answers in modes.items():
            s = score(answers, labels); ok, why = gate(s)
            report["conditions"][name]["modes"][mode] = {**s, "gate": "PASS" if ok else "FAIL", "why": why,
                                                         "answers": [{"path_m": p, "label": l, "answer": x} for p, l, x in zip(pm, labels, answers)]}
            print(f"{name:<22} {mode:<9} TPR {s['tpr']}  FPR {s['fpr']}  (pos {s['n_pos']}, neg {s['n_neg']})  -> {'PASS' if ok else 'FAIL'}: {why}")
    report["backend"], report["degraded"] = vlm.backend_name, vlm.degraded_reason
    if vlm.degraded_reason:
        report["INVALID_RUN"] = f"VLM did not answer ({vlm.degraded_reason}); results are the rule fallback, ignore them"
        print("!!! INVALID RUN:", vlm.degraded_reason)
    vlm.stop()
    json.dump(report, open(os.path.join(a.run_dir, "condition_report.json"), "w"), indent=2)
    print("saved:", os.path.join(a.run_dir, "condition_report.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
