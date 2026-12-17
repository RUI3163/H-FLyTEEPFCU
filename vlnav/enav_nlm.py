"""E-Nav Navigation Language Module (NLM), zero-shot variant. The paper fine-tunes Llama 3 (data not released); here an injected
instruct LLM (e.g. meta-llama/Llama-3.2-3B-Instruct via vlnav.text_llm.TextLLM) is prompted with three template styles (paper Fig. 4)
and must return JSON: landmarks, attributes, relations, regions, safety hints. STATUS: A (zero-shot, not fine-tuned). Paper wording is
paraphrased from our reading; check against Fig. 4 before the final report."""
from __future__ import annotations
import json, re
from typing import Callable, Dict, List

TEMPLATES = {
    "extract": "You are the navigation language module of a UAV. Read the instruction and output ONLY JSON with keys "
               "landmarks (ordered list of names), attributes (name -> list of adjectives/colours), relations (list of "
               "{{landmark, relation, reference}} e.g. left of, beside, behind), regions (name -> where it lies), safety (list of hints).\n"
               "Instruction: {text}\nJSON:",
    "sequence": "Split the navigation instruction into ordered sub-goals. Output ONLY JSON: {{\"steps\": [{{\"landmark\":..., "
                "\"attributes\":[...], \"relation\":..., \"action\":...}}]}}.\nInstruction: {text}\nJSON:",
    "safety": "List the safety constraints and stop conditions in this UAV instruction as JSON {{\"safety\": [...], \"stop\": ...}}.\n"
              "Instruction: {text}\nJSON:",
}


def _json(s: str) -> Dict:
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def parse(text: str, ask: Callable[[str], str]) -> Dict:
    """Run the three templates and merge. ask(prompt)->str is any chat model; failures yield empty fields, never exceptions."""
    out: Dict = {"landmarks": [], "attributes": {}, "relations": [], "regions": {}, "safety": [], "steps": [], "stop": None, "raw_ok": 0}
    for k, tpl in TEMPLATES.items():
        try:
            j = _json(ask(tpl.format(text=text)))
        except Exception:
            j = {}
        if j:
            out["raw_ok"] += 1
        for key in ("landmarks", "relations", "safety", "steps"):
            if isinstance(j.get(key), list):
                out[key] += [x for x in j[key] if x not in out[key]]
        for key in ("attributes", "regions"):
            if isinstance(j.get(key), dict):
                out[key].update(j[key])
        if j.get("stop"):
            out["stop"] = j["stop"]
    return out


def target_prompt(nlm: Dict) -> str:
    """CLIP text prompt for the final landmark: attributes + name (e.g. 'a red car')."""
    steps: List = nlm.get("steps") or []
    name = (steps[-1].get("landmark") if steps and isinstance(steps[-1], dict) else None) or (nlm["landmarks"][-1] if nlm["landmarks"] else None)
    if not name:
        return ""
    attrs = (steps[-1].get("attributes") if steps and isinstance(steps[-1], dict) else None) or nlm["attributes"].get(name, [])
    return "a photo of a " + " ".join(list(attrs) + [str(name)])
