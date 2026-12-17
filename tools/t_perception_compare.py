"""Offline comparison of the two perception front-ends on your labelled exploration frames. Simulator closed.
  python tools\\t_perception_compare.py --run-dir runs\\explore_routeA2_<ts> --conditions conditions_routeA.yaml
  python tools\\t_perception_compare.py --run-dir ... --conditions ... --vlm      (also asks the ground-side VLM on the cue frames)
Methods:  redblob  = red-blob recogniser; VLM (if --vlm) gets the generic question on the left/right image half
          onboard  = YOLO nano + HSV colour + tracker (candidate gate: confidence); VLM gets the sub-goal's wording on a crop
Per condition (right / left car): TPR, FPR, false detections (frames and runs), first persistent cue, missed landmark.
Per method: perception latency, number of cue frames (= the frames that would trigger a ground query).
Writes perception_compare_report.json and perception_compare.png in the run folder."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.conditions import label_frames                                   # noqa: E402
from vlnav.ground_link import GroundLink                                    # noqa: E402
from vlnav.instruction import attach_phrases, decompose_rules               # noqa: E402
from vlnav.mission_exec import ExecCfg                                      # noqa: E402
from vlnav.onboard import OnboardPerception, draw_detections, to_blobs      # noqa: E402
from vlnav.perception_eval import score_cue, side_cue, side_of_condition   # noqa: E402
from vlnav.redblob import red_blobs                                         # noqa: E402
from vlnav.redcar import RedCarCfg, pick                                    # noqa: E402


def _q(v: List[float]) -> Dict:
    a = np.asarray(v) if v else np.zeros(1)
    return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


def compare(metas: List[Dict], frames: List[np.ndarray], conds: Dict, onboard: OnboardPerception, instruction: str,
            ask=None, gate_conf: float = ExecCfg().cand_min_conf) -> Dict:
    """metas: index entries (path_m); frames: BGR images in the same order; ask(img, prompt, key) -> 'YES'|'NO' (optional)."""
    pm = [m["path_m"] for m in metas]
    blobs_b, blobs_o, blobs_raw, dets_all, ms_b = [], [], [], [], []
    for img in frames:
        t0 = time.perf_counter(); bl = red_blobs(img); ms_b.append((time.perf_counter() - t0) * 1e3)
        out = onboard.process(img)
        blobs_b.append(bl); dets_all.append(out["dets"])
        raw = to_blobs(out["dets"], "red")
        blobs_raw.append(raw); blobs_o.append([b for b in raw if b["conf"] >= gate_conf])
    plan = attach_phrases(decompose_rules(instruction))
    finds = [g for g in plan.subgoals if g["action"] == "find"]
    links = {"redblob": GroundLink(None, "generic", "half"), "onboard": GroundLink(None, "semantic", "box")}
    methods = {"redblob": blobs_b, "onboard": blobs_o}
    rep: Dict = {"frames": len(frames), "gate_conf": gate_conf, "instruction": instruction,
                 "latency_ms": {"redblob": _q(ms_b), "onboard": onboard.stats()["latency_ms"]["total"]}, "conditions": {}}
    for name, c in conds.items():
        side = side_of_condition(name, c.get("region", "full"))
        labels = label_frames(pm, [tuple(r) for r in c["positive"]], float(c.get("margin_m", 5.0)), [tuple(r) for r in c.get("ignore", [])])
        goal = next((g for g in finds if g.get("side") == side), finds[-1])
        rep["conditions"][name] = {"side": side, "positive_ranges_m": c["positive"], "methods": {}}
        for mname, blobs in methods.items():
            cue = [side_cue(b, side) for b in blobs]
            r = {"cue": score_cue(pm, cue, labels)}
            if ask is not None:
                r["vlm"] = _vlm_stage(mname, links[mname], blobs, cue, labels, pm, img_list=frames, side=side, goal=goal, ask=ask, name=name)
            if mname == "onboard":                                   # where do the positive frames get lost?
                pos = [i for i, l in enumerate(labels) if l == 1]
                sd = lambda d: side is None or (d.cx < 0.5) == (side == "left")      # same image halves as the executor's regions
                sb = lambda b: side is None or (b["cx"] < 0.5) == (side == "left")
                r["funnel"] = {"positive_frames": len(pos),
                               "car_detected": sum(any(d.label in ("car", "truck", "bus") and sd(d) for d in dets_all[i]) for i in pos),
                               "colour_red": sum(any(sb(b) for b in blobs_raw[i]) for i in pos),
                               "passes_gate": sum(any(sb(b) for b in blobs_o[i]) for i in pos),
                               "gate_conf": gate_conf}
            rep["conditions"][name]["methods"][mname] = r
    return rep


def _vlm_stage(mname, link, blobs, cue, labels, pm, img_list, side, goal, ask, name) -> Dict:
    accepted, calls = [], 0
    for i, (bl, c) in enumerate(zip(blobs, cue)):
        if not c:
            accepted.append(False); continue
        cfg = RedCarCfg.for_side(side or "right")
        cand = pick(bl, cfg) if side else (pick(bl, RedCarCfg.for_side("left")) or pick(bl, RedCarCfg.for_side("right")))
        q = {"region": f"{side}_half" if side else "full", "key": f"{name}{mname}{i}", "candidate": cand, "phrase": goal.get("phrase"),
             "role": goal["role"], "side": side, "colour": "red", "object": "car",
             "prompt": "Is there a red car parked beside the road? Answer YES or NO."}
        crop, _ = link.make_crop(img_list[i], q, cand)
        accepted.append(ask(crop, link.build_prompt(q, cand), q["key"]) == "YES"); calls += 1
    s = score_cue(pm, accepted, labels)
    s["vlm_calls"] = calls
    return s


def sheet(frames, metas, dets_all_blobs, conds, onboard_dets, path, cols=6, width=320):
    ranges = [tuple(r) for c in conds.values() for r in c["positive"]]
    lo, hi = min(a for a, _ in ranges) - 12, max(b for _, b in ranges) + 6
    tiles = []
    for m, img, ds, bl in zip(metas, frames, onboard_dets, dets_all_blobs):
        if lo <= m["path_m"] <= hi:
            v = draw_detections(img, ds, bl, width=width)
            cv2.putText(v, f"{m['path_m']:.0f} m", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(v)
    if tiles:
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


def show(rep: Dict) -> None:
    print(f"latency per frame (ms): red blob {rep['latency_ms']['redblob']['median']} median / {rep['latency_ms']['redblob']['p95']} p95 | "
          f"onboard AI {rep['latency_ms']['onboard']['median']} / {rep['latency_ms']['onboard']['p95']}")
    for name, c in rep["conditions"].items():
        for mname, r in c["methods"].items():
            s = r["cue"]
            print(f"{name:<22} {mname:<8} cue: TPR {s['tpr']} FPR {s['fpr']} | false frames {s['false_detection_frames']} runs {s['false_detection_runs']} "
                  f"| first cue {s['first_persistent_cue_m']} m (range starts {s['positive_range_starts_m']}) | missed {s['missed']} | cue frames {s['cue_frames']}")
            if "funnel" in r:
                f = r["funnel"]
                print(f"{'':<22} {'':<8} funnel on {f['positive_frames']} positive frames: car detected {f['car_detected']} -> red {f['colour_red']} -> passes gate (conf >= {f['gate_conf']}) {f['passes_gate']}")
            if "vlm" in r:
                v = r["vlm"]
                print(f"{'':<22} {'':<8} +VLM: TPR {v['tpr']} FPR {v['fpr']} | VLM calls {v['vlm_calls']} | missed {v['missed']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--scenario", default="scenario_routeA.yaml")
    ap.add_argument("--yolo-model", default="yolo11n.pt")
    ap.add_argument("--yolo-device", default="cpu")
    ap.add_argument("--yolo-imgsz", type=int, default=640)
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--gate-conf", type=float, default=ExecCfg().cand_min_conf, help="candidate gate: minimum detector confidence")
    ap.add_argument("--vlm", action="store_true", help="also ask the ground-side VLM (Qwen3-VL-2B) on the cue frames of each method")
    a = ap.parse_args()
    conds = yaml.safe_load(open(a.conditions, encoding="utf-8"))["conditions"]
    instruction = " ".join(yaml.safe_load(open(a.scenario, encoding="utf-8"))["instruction"].split())
    idx = [json.loads(x) for x in open(os.path.join(a.run_dir, "index.jsonl")) if x.strip()]
    metas = [m for m in idx if m.get("stem")]
    frames = [cv2.imread(os.path.join(a.run_dir, "frames", f"{m['stem']}_rgb.png")) for m in metas]
    from vlnav.onboard import YoloBackend
    ob = OnboardPerception(YoloBackend(a.yolo_model, a.yolo_imgsz, a.yolo_conf, a.yolo_device), min_conf=a.yolo_conf)
    ask, vlm = None, None
    if a.vlm:
        from vlnav.config import Config
        from vlnav.vlm_worker import VLMClient, VLMKind
        cfg = Config(); cfg.vlm.mode = "qwen"; vlm = VLMClient(cfg.vlm); vlm.start()

        def ask(img, prompt, key):
            rid = vlm.submit(VLMKind.GROUNDING, {"rgb": img, "prompt": prompt}, key=key, ttl_s=120.0)
            while vlm.result(rid) is None:
                time.sleep(0.05)
            return vlm.result(rid).answer
    rep = compare(metas, frames, conds, ob, instruction, ask, a.gate_conf)
    if vlm is not None:
        rep["vlm_backend"], rep["vlm_degraded"] = vlm.backend_name, vlm.degraded_reason
        if vlm.degraded_reason:
            rep["INVALID_VLM_STAGE"] = f"the VLM did not answer ({vlm.degraded_reason}); ignore the +VLM rows"
        vlm.stop()
    show(rep)
    json.dump(rep, open(os.path.join(a.run_dir, "perception_compare_report.json"), "w"), indent=2)
    ob2 = OnboardPerception(YoloBackend(a.yolo_model, a.yolo_imgsz, a.yolo_conf, a.yolo_device), min_conf=a.yolo_conf)
    dets = [ob2.process(f)["dets"] for f in frames]
    sheet(frames, metas, [red_blobs(f) for f in frames], conds, dets, os.path.join(a.run_dir, "perception_compare.png"))
    print("saved perception_compare_report.json and perception_compare.png in", a.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
