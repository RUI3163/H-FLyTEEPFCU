"""Compare lighter / faster VLMs for the YES/NO visual confirmation, on your labelled exploration frames (simulator closed).

  python tools\\t_vlm_compare.py --run-dir runs\\explore_routeA_<ts> --conditions conditions_routeA.yaml
  python tools\\t_vlm_compare.py --run-dir ... --conditions ... --models HuggingFaceTB/SmolVLM-500M-Instruct HuggingFaceTB/SmolVLM-256M-Instruct --baseline

For each model (one after the other, the GPU is freed in between) it measures
  * load time, and the latency of every answer (p50 / p95 / max; the first answer is a warm-up and is not counted)
  * the same gate as t_condition.py: TPR >= 0.7 and FPR <= 0.1 per condition on the labelled frames
Writes vlm_compare_report.json in the run dir and prints one summary table.  A model is only recommended for the flight if
every condition PASSES and its median latency is lower than the baseline's.
Fly with a chosen model:  python fly_mission.py --vlm qwen --model-id HuggingFaceTB/SmolVLM-500M-Instruct --no-4bit"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.conditions import gate, label_frames, score                       # noqa: E402
from vlnav.config import Config                                              # noqa: E402
from vlnav.frameio import load_frame                                         # noqa: E402
from vlnav.tiling import region_crop                                         # noqa: E402
from vlnav.vlm_worker import VLMClient, VLMKind                              # noqa: E402

LIGHT_MODELS = ["HuggingFaceTB/SmolVLM-500M-Instruct", "HuggingFaceTB/SmolVLM-256M-Instruct"]
BASELINE = "Qwen/Qwen3-VL-2B-Instruct"


def _pct(v: List[float], q: float) -> Optional[float]:
    return round(float(np.percentile(v, q)), 3) if v else None


def _score_all(ask, frames, pm, conds: Dict, lat: List[float]) -> Dict:
    first = next(iter(conds.values()))
    ask(region_crop(frames[0], first.get("region", "full")), first["prompt"], "warm", False)       # warm-up, not timed
    res = {}
    for name, c in conds.items():
        labels = label_frames(pm, [tuple(r) for r in c["positive"]], float(c.get("margin_m", 5.0)),
                              [tuple(r) for r in c.get("ignore", [])])
        region = c.get("region", "full")
        answers = [ask(region_crop(f, region), c["prompt"], f"{name}{i}", True) for i, f in enumerate(frames)]
        s_ = score(answers, labels); ok, why = gate(s_)
        res[name] = {**s_, "gate": "PASS" if ok else "FAIL", "why": why}
    return res


def evaluate_ollama(model: str, frames, pm, conds: Dict, host: str = "http://localhost:11434", timeout_s: float = 120.0,
                    max_side: int = 640, post=None) -> Dict:
    """Same evaluation through a local Ollama server (ollama pull <model> first). `post` is injectable for tests."""
    import base64
    import urllib.request
    import cv2

    def _post(url, payload):
        req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return json.loads(r.read())
    post = post or _post
    out: Dict = {"model": "ollama:" + model, "ok": False, "backend": "ollama"}
    lat: List[float] = []

    def ask(img, prompt, key, count):
        h, w = img.shape[:2]
        sc = max_side / max(h, w)
        if sc < 1.0:
            img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        b64 = base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
        t = time.monotonic()
        r = post(host + "/api/chat", {"model": model, "stream": False, "keep_alive": "10m", "options": {"temperature": 0, "num_predict": 8},
                                      "messages": [{"role": "user", "content": prompt, "images": [b64]}]})
        if count:
            lat.append(time.monotonic() - t)
        txt = (r.get("message", {}).get("content") or "").strip().upper()
        return "YES" if txt.startswith("YES") else "NO"
    t0 = time.monotonic()
    try:
        out["conditions"] = _score_all(ask, frames, pm, conds, lat)
    except Exception as e:                                                  # server not running / model not pulled
        out["error"] = f"{type(e).__name__}: {e}  (is 'ollama serve' running and 'ollama pull {model}' done?)"
        return out
    out["load_s"] = round(time.monotonic() - t0 - sum(lat), 1)             # incl. first-call model load
    out["latency"] = {"n": len(lat), "p50_s": _pct(lat, 50), "p95_s": _pct(lat, 95), "max_s": round(max(lat), 3) if lat else None}
    out["all_pass"] = all(v["gate"] == "PASS" for v in out["conditions"].values())
    out["ok"] = True
    return out


def evaluate_model(model_id: str, frames, pm, conds: Dict, test_backend: bool = False, no_4bit: bool = True,
                   max_side: Optional[int] = None, timeout_s: float = 300.0) -> Dict:
    cfg = Config()
    cfg.vlm.mode = "test" if test_backend else "qwen"
    cfg.vlm.model_id = model_id
    cfg.vlm.load_4bit = not no_4bit
    cfg.vlm.request_timeout_s = timeout_s
    if max_side:
        cfg.vlm.max_side_px = max_side
    out: Dict = {"model": model_id, "ok": False}
    t0 = time.monotonic()
    vlm = VLMClient(cfg.vlm)
    try:
        vlm.start()
    except Exception as e:                                                   # model could not be downloaded / loaded
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    lat: List[float] = []

    def ask(img, prompt, key, count=True):
        t = time.monotonic()
        rid = vlm.submit(VLMKind.GROUNDING, {"rgb": img, "node_id": 0, "plan_id": 0, "prompt": prompt, "answer": "YES"}, key=key)
        while vlm.result(rid) is None:
            if time.monotonic() - t > timeout_s:
                return "TIMEOUT"
            time.sleep(0.02)
        if count:
            lat.append(time.monotonic() - t)
        return vlm.result(rid).answer

    try:
        first = next(iter(conds.values()))
        ask(region_crop(frames[0], first.get("region", "full")), first["prompt"], "warm", count=False)
        out["load_s"] = round(time.monotonic() - t0, 1)                      # start() is non-blocking: the first answer includes the model load
        out["conditions"] = {}
        for name, c in conds.items():
            labels = label_frames(pm, [tuple(r) for r in c["positive"]], float(c.get("margin_m", 5.0)),
                                  [tuple(r) for r in c.get("ignore", [])])
            region = c.get("region", "full")
            answers = [ask(region_crop(f, region), c["prompt"], f"{name}{i}") for i, f in enumerate(frames)]
            s = score(answers, labels); ok, why = gate(s)
            out["conditions"][name] = {**s, "gate": "PASS" if ok else "FAIL", "why": why}
        out["backend"], out["degraded"] = vlm.backend_name, vlm.degraded_reason
        out["latency"] = {"n": len(lat), "p50_s": _pct(lat, 50), "p95_s": _pct(lat, 95), "max_s": round(max(lat), 3) if lat else None}
        out["all_pass"] = all(v["gate"] == "PASS" for v in out["conditions"].values())
        out["ok"] = vlm.degraded_reason is None
        if vlm.degraded_reason:
            out["INVALID_RUN"] = f"VLM did not answer ({vlm.degraded_reason}); ignore these numbers"
    finally:
        vlm.stop()
    return out


def recommend(results: List[Dict], baseline_id: Optional[str]) -> str:
    base = next((r for r in results if r["model"] == baseline_id and r.get("ok")), None)
    good = [r for r in results if r.get("ok") and r.get("all_pass") and r["model"] != baseline_id]
    if not good:
        return "no lighter model passes every condition: keep the baseline for the flight" if base else "no model passes every condition"
    if base and base.get("latency", {}).get("p50_s"):
        good = [r for r in good if r["latency"]["p50_s"] < base["latency"]["p50_s"]]
        if not good:
            return "passing models are not faster than the baseline: keep the baseline"
    best = min(good, key=lambda r: r["latency"]["p50_s"])
    return f"use {best['model']} (median {best['latency']['p50_s']} s)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--models", nargs="+", default=LIGHT_MODELS)
    ap.add_argument("--ollama", nargs="*", default=[], metavar="MODEL",
                    help="also test Ollama models, e.g. moondream qwen2.5vl:3b gemma3:4b granite3.2-vision:2b (needs 'ollama serve' and 'ollama pull')")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--no-hf", action="store_true", help="skip the Hugging Face models (only --ollama / --baseline)")
    ap.add_argument("--baseline", action="store_true", help=f"also run {BASELINE} (4-bit) for comparison")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--vlm-test-backend", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    conds = yaml.safe_load(open(a.conditions, encoding="utf-8"))["conditions"]
    metas = [x for x in (json.loads(l) for l in open(os.path.join(a.run_dir, "index.jsonl"))) if x.get("stem")]
    fdir = os.path.join(a.run_dir, "frames")
    frames = [load_frame(fdir, m["stem"])[0] for m in metas]
    pm = [m["path_m"] for m in metas]
    results: List[Dict] = []
    todo = [(m, True) for m in ([] if a.no_hf else a.models)] + [("ollama:" + m, True) for m in a.ollama] + ([(BASELINE, False)] if a.baseline else [])
    for mid, small in todo:
        print(f"--- {mid} ---")
        if mid.startswith("ollama:"):
            r = evaluate_ollama(mid[7:], frames, pm, conds, a.ollama_host, max_side=a.max_side or 640)
            r["quantisation"] = "ollama default (usually 4-bit GGUF)"
        else:
            r = evaluate_model(mid, frames, pm, conds, a.vlm_test_backend, no_4bit=small, max_side=a.max_side)
            r["quantisation"] = "fp16/fp32" if small else "4-bit"
        results.append(r)
        if "error" in r:
            print("   could not run:", r["error"])
        else:
            for n, v in r["conditions"].items():
                print(f"   {n:<22} TPR {v['tpr']}  FPR {v['fpr']}  -> {v['gate']}")
            print(f"   load {r['load_s']} s | latency p50 {r['latency']['p50_s']} s  p95 {r['latency']['p95_s']} s  | backend {r.get('backend')}")
    verdict = recommend(results, BASELINE if a.baseline else None)
    print("\n" + f"{'model':<44}{'p50 s':>7}{'p95 s':>7}{'load s':>8}  all conditions")
    for r in results:
        lat = r.get("latency", {})
        print(f"{r['model']:<44}{str(lat.get('p50_s', '-')):>7}{str(lat.get('p95_s', '-')):>7}{str(r.get('load_s', '-')):>8}  "
              f"{'PASS' if r.get('all_pass') else 'FAIL' if r.get('ok') else 'n/a'}")
    print("\nRECOMMENDATION:", verdict)
    path = os.path.join(a.run_dir, "vlm_compare_report.json")
    json.dump({"results": results, "recommendation": verdict, "frames": len(frames)}, open(path, "w"), indent=2)
    print("saved:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
