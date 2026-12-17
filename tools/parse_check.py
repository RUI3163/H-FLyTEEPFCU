r"""Parse-only check: does the text parser turn each instruction into the RIGHT route? No simulator, no VLM, no flight. Run from the repo root:
    python tools\parse_check.py                       (every scenario_*_W1/W2/W3.yaml; if there are none, every scenario_*_L1/L2/L3.yaml)
    python tools\parse_check.py scenario_H1_W2.yaml scenario_M2_W3.yaml     (just these; wildcards like scenario_*_W2.yaml also work on Windows)
    python tools\parse_check.py --runtime llamacpp     (Qwen2.5-1.5B Q4_K_M through llama.cpp, the same model 4-bit; default --runtime hf = fp32 Hugging Face)
Uses exactly the call a flight makes first (Qwen2.5-1.5B-Instruct on the CPU, the validator, 3 attempts). About 1-8 minutes per instruction on a CPU.
Each result is OK-ROUTE-CORRECT, OK-BUT-WRONG-ROUTE (the parser accepted a plan that is not the instructed route: turns or legs missing, landmark or target dropped or changed, wrong direction, a leg off by more than 20 % or 15 m)
or REFUSED. The reference route is the deterministic rule parse of the formal instruction (scenario_<route>_W1.yaml, else scenario_<route>.yaml).
It tests the FIRST parsing stage only: a flight whose text parser fails then tries the VLM as parser (yolo flights), which is not tested here.
Writes parse_check.json. Fix the wording BEFORE any flight, once, and never after seeing flight results."""
import glob, json, os, re, sys, time
ROOT = os.getcwd()
sys.path.insert(0, ROOT)
import yaml
from vlnav.instruction import decompose, decompose_rules, PlanError, _climbs


def norm(subgoals):
    out = []
    for g in subgoals:
        if g["action"] == "turn":
            out.append(("turn", g["direction"]))
        elif g["action"] == "follow_road":
            out.append(("leg", float(g.get("distance_m") or 0)))
    return out


def finds(subgoals):
    g = lambda c: "gray" if c == "grey" else c
    return [(x.get("role"), g(x.get("color")), x.get("object"), x.get("side")) for x in subgoals if x["action"] == "find"]


def compare_finds(ref, got):
    """The landmark and the target must both be in the plan with the same role, colour, object and side as the formal instruction."""
    if ref == got:
        return ""
    if len(got) < len(ref):
        return f"landmark/target dropped: {len(got)} find step(s) in the plan, {len(ref)} expected"
    return f"landmark/target differ: plan {got}, expected {ref}"


def compare(ref, got):
    if len(ref) != len(got):
        return f"{len(got)} route steps in the plan, {len(ref)} expected"
    for i, (r, g) in enumerate(zip(ref, got), 1):
        if r[0] != g[0]:
            return f"step {i}: {g[0]} where {r[0]} was expected"
        if r[0] == "turn" and r[1] != g[1]:
            return f"step {i}: turn {g[1]} where turn {r[1]} was expected"
        if r[0] == "leg" and abs(r[1] - g[1]) > max(15.0, 0.2 * r[1]):
            return f"step {i}: leg {g[1]:g} m where {r[1]:g} m was expected"
    return ""


def reference_file(f):
    stem = re.sub(r"_[LW][123]\.yaml$", "", os.path.basename(f))
    for cand in (f"{stem}_W1.yaml", f"{stem}.yaml"):      # the formal wording first: an old base file from an earlier week must not be the reference
        if os.path.isfile(os.path.join(ROOT, cand)):
            return os.path.join(ROOT, cand)
    return None


def text_of(f):
    return " ".join(yaml.safe_load(open(f, encoding="utf-8"))["instruction"].split())


def main():
    argv = sys.argv[1:]
    runtime = "hf"
    if "--runtime" in argv:
        i = argv.index("--runtime"); runtime = argv[i + 1]; del argv[i:i + 2]
    if runtime not in ("hf", "llamacpp"):
        sys.exit("--runtime must be hf or llamacpp")
    args = [a for a in argv if a != "--dry"]
    dry = "--dry" in argv                                   # test of this script only: the rule plan stands in for the model
    files = []
    for a in args:
        files += sorted(glob.glob(a)) or [a]
    if not files:
        files = sorted(glob.glob(os.path.join(ROOT, "scenario_*_W[123].yaml"))) or sorted(glob.glob(os.path.join(ROOT, "scenario_*_L[123].yaml")))
    if dry:
        def ask(prompt):
            t = re.findall(r"Instruction: (.*?)\nJSON:", prompt, re.S)[-1].strip()
            return json.dumps({"subgoals": [g if "degree" in t else {k: v for k, v in g.items() if k != "degrees"} for g in decompose_rules(t).subgoals]})
        tl = None
    else:
        if runtime == "llamacpp":
            from vlnav.llamacpp_llm import LlamaCppLLM
            tl = LlamaCppLLM("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
        else:
            from vlnav.text_llm import TextLLM
            tl = TextLLM("Qwen/Qwen2.5-1.5B-Instruct", "cpu")
        ask = tl.ask
    rows = []
    for f in files:
        text = text_of(f); rf = reference_file(f)
        rplan = decompose_rules(text_of(rf)).subgoals if rf else None
        ref = norm(rplan) if rf else None; ref_f = finds(rplan) if rf else None
        t0 = time.time()
        try:
            plan = decompose(text, ask)
            wrong = (compare(ref, norm(plan.subgoals)) or compare_finds(ref_f, finds(plan.subgoals))) if ref is not None else "no reference route found"
            cl_have = sorted(float(g["metres"]) for g in plan.subgoals if g["action"] == "climb"); cl_want = sorted(_climbs(text))
            if not wrong and cl_have != cl_want:                                     # the sign matters: a descend where the text says climb flies the drone into the ground
                wrong = f"altitude change: plan {cl_have} m, instruction {cl_want} m (positive = up)"
            res, detail = ("OK-ROUTE-CORRECT" if not wrong else "OK-BUT-WRONG-ROUTE"), plan.describe()
            note = wrong
        except (PlanError, ValueError) as e:
            res, detail, note = "REFUSED", str(e), str(e)
        rows.append({"scenario": os.path.basename(f), "result": res, "why": note, "seconds": round(time.time() - t0), "detail": detail})
        print(f"{os.path.basename(f):26s} {res:20s} {time.time() - t0:5.0f} s" + (f"  <- {note[:150]}" if note else ""))
        json.dump(rows, open("parse_check.json" if runtime == "hf" else f"parse_check_{runtime}.json", "w"), indent=2)
    if tl is not None:
        tl.free()
    n = lambda k: sum(r["result"] == k for r in rows)
    print(f"\nroute correct: {n('OK-ROUTE-CORRECT')} | accepted but WRONG route: {n('OK-BUT-WRONG-ROUTE')} | refused: {n('REFUSED')} | saved " + ("parse_check.json" if runtime == "hf" else f"parse_check_{runtime}.json"))


if __name__ == "__main__":
    main()
