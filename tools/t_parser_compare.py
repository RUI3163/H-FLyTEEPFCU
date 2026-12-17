"""Compare lighter / faster TEXT LLMs for the instruction parsing, with llama.cpp (GGUF, 4-bit, CPU) as the runtime
(a different runtime from Hugging Face transformers and Ollama).  Simulator closed.

  pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
  pip install huggingface_hub
  python tools\\t_parser_compare.py                    # the three default GGUF models
  python tools\\t_parser_compare.py --constrained      # + grammar-constrained JSON (guaranteed valid JSON syntax)
  python tools\\t_parser_compare.py --hf-baseline      # + Qwen2.5-1.5B on Hugging Face (CPU, fp32) as the reference
  python tools\\t_parser_compare.py --models REPO:FILE.gguf ...   (or a local .gguf path)

The 10 test sentences are the ones of t_decompose.py.  Expected outcome per sentence is fixed below (8 valid plans, 2 that must be
rejected).  Per model: correct plans (out of 10), plans taken STRAIGHT from the LLM (source 'llm', not rescued by the rule parser),
seconds per instruction (median / max), load time and file size.  Writes parser_compare_report.json."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from t_decompose import TEXTS                                              # noqa: E402
from vlnav.instruction import PlanError, decompose                         # noqa: E402

STD = ["take off", "turn left (90 deg)", "follow the road (about 120 m, search prior)", "landmark: find a red car on the left",
       "target: find a red car on the right", "stop next to the target and verify"]
EXPECTED: List[Optional[List[str]]] = [
    STD, STD, STD, STD,
    [s.replace("120", "110") for s in STD],
    [s.replace("120", "130") for s in STD],
    None, None,                                                           # coordinates / vague: must be rejected
    ["take off", "turn left (90 deg)", STD[2], "target: find a blue truck on the right", STD[5]],
    ["take off", "turn right (90 deg)", STD[2], "target: find a red car on the left", STD[5]],
]

DEFAULT_MODELS = [("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
                  ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
                  ("bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf")]


def evaluate(name: str, ask: Callable[[str], str], texts=TEXTS, expected=EXPECTED) -> Dict:
    ask("Reply with the single word OK.")                                  # warm-up (not timed, not scored)
    rows, secs = [], []
    for t, exp in zip(texts, expected):
        t0 = time.monotonic()
        try:
            p = decompose(t, ask)
            got, src = p.describe(), p.source
        except PlanError:
            got, src = None, "REJECTED"
        except Exception:                                                  # the model itself crashed / timed out on this sentence
            got, src = None, "ERROR"
        dt = time.monotonic() - t0
        secs.append(dt)
        rows.append({"text": t[:80], "expected_ok": got == exp, "source": src, "seconds": round(dt, 2)})
    valid = [r for r, e in zip(rows, expected) if e is not None]
    srt = sorted(secs)
    return {"model": name, "correct": sum(r["expected_ok"] for r in rows), "of": len(rows),
            "straight_from_llm": sum(r["source"] == "llm" for r in valid), "valid_plans": len(valid),
            "p50_s": round(srt[len(srt) // 2], 2), "max_s": round(srt[-1], 2), "rows": rows}


def recommend(results: List[Dict]) -> str:
    ok = [r for r in results if "error" not in r and r["correct"] == r["of"] and r["straight_from_llm"] == r["valid_plans"]]
    if not ok:
        return "no model got every plan right straight from the LLM: keep the current parser (Qwen2.5-1.5B on Hugging Face)"
    best = min(ok, key=lambda r: r["p50_s"])
    return f"use {best['model']} (all {best['of']} correct, all plans straight from the LLM, median {best['p50_s']} s)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="REPO:FILE.gguf or a local .gguf path")
    ap.add_argument("--constrained", action="store_true", help="grammar-constrained JSON output")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--hf-baseline", action="store_true")
    ap.add_argument("--out", default="parser_compare_report.json")
    a = ap.parse_args(argv)
    specs = [tuple(m.split(":", 1)) if ":" in m and not os.path.isfile(m) and not m[1:3] == ":\\" else (m, None) for m in a.models] \
        if a.models else DEFAULT_MODELS
    results: List[Dict] = []
    for repo, fn in specs:
        label = f"llama.cpp:{os.path.basename(fn or repo)}" + ("+json" if a.constrained else "")
        print("---", label)
        try:
            from vlnav.llamacpp_llm import LlamaCppLLM
            t0 = time.monotonic()
            m = LlamaCppLLM(repo, fn, a.threads, constrained_json=a.constrained)
            load = round(time.monotonic() - t0, 1)
            r = evaluate(label, m.ask); r["load_s"], r["size_mb"] = load, m.size_mb
            m.free()
        except Exception as e:
            r = {"model": label, "error": f"{type(e).__name__}: {e}"}
            print("   could not run:", r["error"])
        results.append(r)
    if a.hf_baseline:
        print("--- hf:Qwen/Qwen2.5-1.5B-Instruct (cpu fp32)")
        from vlnav.text_llm import TextLLM
        t0 = time.monotonic(); m = TextLLM("Qwen/Qwen2.5-1.5B-Instruct", "cpu"); load = round(time.monotonic() - t0, 1)
        r = evaluate("hf:Qwen2.5-1.5B-Instruct (cpu fp32)", m.ask); r["load_s"] = load; m.free(); results.append(r)
    print(f"\n{'model':<48}{'correct':>8}{'from LLM':>9}{'p50 s':>7}{'max s':>7}{'load s':>8}{'MB':>7}")
    for r in results:
        if "error" in r:
            print(f"{r['model']:<48}  n/a  ({r['error'][:60]})"); continue
        print(f"{r['model']:<48}{r['correct']:>5}/{r['of']:<2}{r['straight_from_llm']:>6}/{r['valid_plans']:<2}{r['p50_s']:>7}{r['max_s']:>7}"
              f"{str(r.get('load_s', '-')):>8}{str(r.get('size_mb', '-')):>7}")
    verdict = recommend(results)
    print("\nRECOMMENDATION:", verdict)
    json.dump({"results": results, "recommendation": verdict}, open(a.out, "w"), indent=2)
    print("saved:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
