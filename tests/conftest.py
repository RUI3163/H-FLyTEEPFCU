"""The simulated VLM backend ('test' mode) cannot write JSON, and the planner is LLM-only since week 12 (no rule override). For the offline
flight tests the 'text model' is therefore a stand-in that answers with the correct JSON for the instruction (computed with the rule
parser, which is test scaffolding only and never used by a real flight)."""
import json

import pytest


def _fake_llm(prompt: str) -> str:
    from vlnav.instruction import decompose_rules
    text = prompt.rsplit("Instruction:", 1)[1].split("\nJSON:", 1)[0].strip()
    sg = []
    for g in decompose_rules(text).subgoals:
        x = {k: v for k, v in g.items() if k in ("action", "direction", "distance_m", "role", "color", "object", "side", "metres")}
        if g["action"] == "turn" and g.get("degrees", 90) != 90:
            x["degrees"] = g["degrees"]
        sg.append(x)
    return json.dumps({"subgoals": sg})


@pytest.fixture(autouse=True)
def _llm_stand_in(monkeypatch):
    import vlnav.mission_flight as mf
    monkeypatch.setattr(mf, "ask_text_blocking", lambda client, timeout_s=150.0: _fake_llm)
