"""Instruction decomposition: human-like text -> ordered sub-goals.

Two parsers produce the SAME plan format:
  decompose_rules(text)            deterministic regex parser (always available, also the fallback)
  decompose(text, ask_text)        asks a text LLM (Qwen3-VL-2B, text only, greedy) for JSON, VALIDATES it (schema + every
                                   word/number must be grounded in the instruction text) and falls back to the rules.
No coordinates are ever accepted: only direction, approximate distance, object/colour/side and relations.

Plan = list of SubGoal dicts:
  {"action": "takeoff"}
  {"action": "turn", "direction": "left"|"right", "degrees": 90}
  {"action": "follow_road", "distance_m": 120.0 | None}            (last leg: the distance only opens a search window)
  {"action": "follow_road", "distance_m": 100.0, "exact": true}    (a leg followed by a turn: driven for exactly that distance)
  {"action": "find", "role": "landmark"|"target", "color": "red", "object": "car", "side": "left"|"right"|None}
  {"action": "stop", "relation": "next_to"}"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

COLORS = ("red", "blue", "green", "white", "black", "yellow", "orange", "grey", "gray", "silver", "brown")
OBJECTS = ("car", "truck", "van", "bus", "house", "tank", "building", "fence", "tree")
SIDES = ("left", "right")
ACTIONS = ("takeoff", "turn", "follow_road", "climb", "find", "stop")
_NUM_UNIT = r"(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?|meters?|metres?|m|ft|feet|foot)\b"
# "climb 5 metres", "go up by 5 m", "descend 3 metres": an altitude change in the instruction (the number is NOT a road distance)
CLIMB_RE = re.compile(r"\b(climb|ascend|rise|gain|go up|fly up|move up|descend|go down|fly down|move down|lower)\b(?:\s+(?:up|down))?(?:\s+(?:by|another|about|approximately|an additional))*\s+" + _NUM_UNIT, re.I)
_DOWN = ("descend", "go down", "fly down", "move down", "lower")


def _climbs(text: str) -> List[float]:
    """Signed metres of every altitude change in the text (+ up, - down)."""
    out = []
    for m in CLIMB_RE.finditer(text or ""):
        v = round(float(m.group(2)) * UNIT_M[m.group(3).lower()], 1)
        out.append(-v if m.group(1).lower() in _DOWN else v)
    return out
UNIT_M = {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "km": 1000.0, "kilometer": 1000.0,
          "kilometers": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0, "ft": 0.3048, "feet": 0.3048, "foot": 0.3048}
NUM_WORDS = {"ten": 10, "twenty": 20, "thirty": 30, "fifty": 50, "eighty": 80, "hundred": 100, "one hundred": 100}


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    text: str
    subgoals: List[Dict]
    source: str                          # "rules" | "llm" | "rules(llm_rejected)" | "rules(no_llm)"
    notes: List[str] = field(default_factory=list)
    raw_llm: Optional[str] = None

    def describe(self) -> List[str]:
        out = []
        for i, g in enumerate(self.subgoals):
            a = g["action"]
            if a == "takeoff":
                out.append("take off")
            elif a == "turn":
                out.append(f"turn {g['direction']} ({g.get('degrees', 90):g} deg)")
            elif a == "follow_road":
                d = g.get("distance_m")
                if g.get("exact"):
                    out.append(f"follow the road for {d:g} m, then continue")
                else:
                    out.append("follow the road" + (f" (about {d:g} m, search prior)" if d else " (no distance given)"))
            elif a == "climb":
                out.append(f"{'climb' if g['metres'] >= 0 else 'descend'} {abs(g['metres']):g} m")
            elif a == "find":
                side = f" on the {g['side']}" if g.get("side") else ""
                out.append(f"{g['role']}: find a {g['color']} {g['object']}{side}")
            elif a == "stop":
                out.append("stop next to the target and verify")
        return out


# ------------------------------------------------------------------------------------------------ rule parser
def _distance(clause: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?|meters?|metres?|m|ft|feet|foot)\b", clause, re.I)
    if m:
        return round(float(m.group(1)) * UNIT_M[m.group(2).lower()], 1)
    for w, v in NUM_WORDS.items():
        if re.search(rf"\b{w}\s*(meters?|metres?)\b", clause, re.I):
            return float(v)
    return None


def _all_distances(text: str) -> List[float]:
    text = CLIMB_RE.sub(" ", text or "")
    out = [round(float(m.group(1)) * UNIT_M[m.group(2).lower()], 1) for m in
           re.finditer(r"(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?|meters?|metres?|m|ft|feet|foot)\b", text, re.I)]
    return out or ([_distance(text)] if _distance(text) is not None else [])


def _split(text: str) -> List[str]:
    t = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.;!?])\s+|[,;]\s+(?:and\s+)?(?:then\s+)?|\s+(?:and\s+)?then\s+|\bafter that\b,?|\bnext\b,", t, flags=re.I)
    return [p.strip(" .;,") for p in parts if p and p.strip(" .;,")]


def _find_clause(c: str) -> Optional[Dict]:
    low = c.lower()
    obj = next((o for o in OBJECTS if re.search(rf"\b{o}s?\b", low)), None)
    if obj is None:
        return None
    col = next((k for k in COLORS if re.search(rf"\b{k}\b", low)), None)
    if col is None:
        return None
    side = None
    m = re.search(r"\b(?:on|to|at|in)\s+(?:your|the|my)\s+(left|right)\b|\b(left|right)[- ]hand side\b|\b(left|right) side\b", low)
    if m:
        side = next(g for g in m.groups() if g)
    return {"action": "find", "role": "landmark", "color": "gray" if col == "grey" else col, "object": obj, "side": side}


def decompose_rules(text: str) -> Plan:
    goals: List[Dict] = []
    notes: List[str] = []
    for clause in _split(text):
        for cm in CLIMB_RE.finditer(clause):
            v = round(float(cm.group(2)) * UNIT_M[cm.group(3).lower()], 1)
            goals.append({"action": "climb", "metres": -v if cm.group(1).lower() in _DOWN else v})
        had_climb = CLIMB_RE.search(clause) is not None
        clause = CLIMB_RE.sub(" ", clause)
        low = clause.lower()
        did = had_climb
        if re.search(r"\b(take ?off|lift ?off|launch|fly up|go up|rise|ascend)\b", low):
            goals.append({"action": "takeoff"}); did = True
        m = re.search(r"\b(?:turn|go|head|steer|veer|make a)\s+(?:a\s+)?(left|right)\b", low) or re.search(r"\b(left|right) turn\b", low)
        if m:
            dg = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg|°)", low)
            ang = float(dg.group(1)) if dg and 10 <= float(dg.group(1)) <= 170 else 90          # "turn left 85 degrees" tunes a corner that is not square
            goals.append({"action": "turn", "direction": m.group(1), "degrees": ang}); did = True
        d = _distance(clause)
        verbs = r"\b(follow|continue|keep|proceed|straight|fly|go|move|head|forward|travel|advance|drive)\b"
        if d is not None and re.search(verbs, low):
            goals.append({"action": "follow_road", "distance_m": d}); did = True
        elif re.search(r"\b(follow|continue|keep going|proceed|straight)\b", low) and not re.search(r"\b(stop|hover|halt)\b", low):
            goals.append({"action": "follow_road", "distance_m": None}); did = True
        f = _find_clause(clause)
        if f is not None:
            if re.search(r"\blandmark\b", low):
                f["hint"] = "landmark"
            elif re.search(r"\b(target|destination|goal)\b", low):
                f["hint"] = "target"
            goals.append(f); did = True
        if re.search(r"\b(stop|hover\w*|halt|wait|land)\b", low):
            goals.append({"action": "stop", "relation": "next_to"}); did = True
        if not did:
            notes.append(f"ignored clause: {clause!r}")
    plan = _normalise(goals, notes)
    d_text = _distance(CLIMB_RE.sub(" ", text))
    if d_text is not None and not any(x["action"] == "follow_road" and x.get("distance_m") for x in plan):
        raise PlanError(f"the instruction contains a distance ({d_text:g} m) that could not be attached to the route")
    return Plan(text, plan, "rules", notes)


# ------------------------------------------------------------------------------------------------ validation
def _normalise(goals: List[Dict], notes: List[str]) -> List[Dict]:
    """Order and sanity rules shared by both parsers. Raises PlanError when the plan cannot be executed."""
    g = [dict(x) for x in goals]
    first_find = next((i for i, x in enumerate(g) if x["action"] == "find"), len(g))
    pre = g[:first_find]
    multi_leg = any(x["action"] == "follow_road" and any(y["action"] == "turn" for y in pre[i + 1:]) for i, x in enumerate(pre))
    if multi_leg:
        # an ordered route: [turn | follow_road]* . Consecutive follow_road clauses are one leg; a leg that is followed by a turn is driven
        # for exactly its distance; the last leg only opens the search window for the landmark / target.
        legs: List[Dict] = []
        for x in pre:
            if x["action"] == "takeoff":
                continue
            if x["action"] == "follow_road" and legs and legs[-1]["action"] == "follow_road":
                if not legs[-1].get("distance_m") and x.get("distance_m"):
                    legs[-1] = x
                notes.append("merged consecutive follow_road clauses")
            else:
                legs.append(x)
        if next(x for x in reversed(legs) if x["action"] != "climb")["action"] != "follow_road":
            legs.append({"action": "follow_road", "distance_m": None}); notes.append("inserted follow_road (no distance) after the last turn")
        for k, x in enumerate(legs):
            if x["action"] == "follow_road" and any(y["action"] == "turn" for y in legs[k + 1:]):
                if not x.get("distance_m"):
                    raise PlanError("a route leg that is followed by a turn needs a distance")
                x["exact"] = True
        post = [x for x in g[first_find:] if x["action"] != "follow_road"]
        if len(post) != len(g[first_find:]):
            notes.append("ignored a follow_road after the first landmark")
        g = [{"action": "takeoff"}] + legs + post
    fr = [x for x in g if x["action"] == "follow_road"]
    if len(fr) > 1 and not multi_leg:
        keep = next((x for x in fr if x.get("distance_m")), fr[0]); notes.append("merged duplicate follow_road")
        g = [x for x in g if x["action"] != "follow_road"]
        idx = next((i for i, x in enumerate(g) if x["action"] == "find"), len(g)); g.insert(idx, keep)
    if not any(x["action"] == "takeoff" for x in g):
        g.insert(0, {"action": "takeoff"}); notes.append("inserted take-off")
    finds = [i for i, x in enumerate(g) if x["action"] == "find"]
    if not finds:
        raise PlanError("no object/landmark to look for was found in the instruction")
    hinted = [i for i in finds if g[i].get("hint") == "target"]
    tgt = hinted[-1] if hinted else finds[-1]
    if tgt != finds[-1]:
        raise PlanError("a landmark is described after the target: this order cannot be executed")
    for i in finds:
        g[i]["role"] = "landmark"
        g[i].pop("hint", None)
    g[tgt]["role"] = "target"
    if not g[finds[-1]].get("side"):
        notes.append("target side not stated: any side is accepted")
    if not any(x["action"] == "follow_road" for x in g):
        g.insert(finds[0], {"action": "follow_road", "distance_m": None}); notes.append("inserted follow_road (no distance)")
    if g[-1]["action"] != "stop":
        g.append({"action": "stop", "relation": "next_to"}); notes.append("inserted final stop")
    g = [x for x in g if not (x["action"] == "stop" and x is not g[-1])]
    order = {"takeoff": 0, "turn": 1, "follow_road": 1 if multi_leg else 2, "climb": 1 if multi_leg else 2, "find": 3, "stop": 4}
    if [order[x["action"]] for x in g] != sorted(order[x["action"]] for x in g):
        raise PlanError("sub-goals are not in an executable order (take off, turn, follow, find..., stop)")
    for x in g:
        if x["action"] == "turn" and x.get("direction") not in SIDES:
            raise PlanError("turn needs left or right")
        if x["action"] == "follow_road" and x.get("distance_m") is not None and not (5 <= float(x["distance_m"]) <= 2000):
            raise PlanError(f"implausible distance {x['distance_m']}")
        if x["action"] == "climb" and not (1.0 <= abs(float(x.get("metres", 0))) <= 30.0):
            raise PlanError(f"implausible altitude change {x.get('metres')}")
        if x["action"] == "find" and (x.get("color") not in COLORS or x.get("object") not in OBJECTS):
            raise PlanError("find needs a colour and an object")
    return g


# ------------------------------------------------------------------------------------------------ constraints (week 12)
_AVOID_RE = re.compile(r"\b(avoid(?:ing)?|keep clear of|steer clear of|stay clear of)\b[^.]*\b(obstacles?|poles?|wires?|buildings?|trees?|walls?)\b", re.I)


def parse_constraints(text: str) -> Dict:
    """Safety / style sentences of the instruction that are NOT sub-goals. Deterministic (no model): the small parser model never sees a
    constraint as an action. 'Keep clear of obstacles on the way.' switches the shared obstacle avoidance on for whichever method flies."""
    return {"avoid_obstacles": bool(_AVOID_RE.search(text or ""))}


# ------------------------------------------------------------------------------------------------ LLM path
LLM_PROMPT = """You convert a drone instruction into JSON sub-goals. Output ONLY the JSON, no explanation.
Allowed actions: takeoff, turn (direction left|right), follow_road (distance_m number or null), climb (metres: positive = up, negative = down; only when the
instruction asks to climb, rise, go up, descend or go down by a number of metres: that number is NOT a road distance), find (role landmark|target,
color, object, side left|right|null), stop. Use only words and numbers that appear in the instruction. Never invent coordinates.
The last find is the target, earlier finds are landmarks.
Sentences that only ask for safety or style (for example "Keep clear of obstacles on the way.") are NOT sub-goals: ignore them.
Keep the order of the instruction: "Climb 5 metres." written after the last follow_road is a climb sub-goal after it (the search altitude).
Every distance in the instruction (a number followed by metres) belongs to a follow_road sub-goal, in the order it is written, INCLUDING the last
leg after the final turn ("Follow it for about 50 metres." is follow_road with distance_m 50, not null). "Follow it" means follow the road again.
If the instruction names a turn angle in degrees, add "degrees": that number to the turn; otherwise leave it out.

Instruction: Fly up, turn right and follow the street for about 80 metres. You will pass a blue truck on your left. Then stop beside the green car on the right.
JSON: {"subgoals":[{"action":"takeoff"},{"action":"turn","direction":"right"},{"action":"follow_road","distance_m":80},{"action":"find","role":"landmark","color":"blue","object":"truck","side":"left"},{"action":"find","role":"target","color":"green","object":"car","side":"right"},{"action":"stop"}]}

Instruction: Take off, turn right and follow the street for about 60 metres, then turn left 85 degrees and follow it for about 40 metres. You will pass a blue truck on your left. Then stop beside the green car on the right.
JSON: {"subgoals":[{"action":"takeoff"},{"action":"turn","direction":"right"},{"action":"follow_road","distance_m":60},{"action":"turn","direction":"left","degrees":85},{"action":"follow_road","distance_m":40},{"action":"find","role":"landmark","color":"blue","object":"truck","side":"left"},{"action":"find","role":"target","color":"green","object":"car","side":"right"},{"action":"stop"}]}

Instruction: Take off and turn right onto the road. Follow it for about 90 metres, then turn left. Follow it for about 70 metres, then turn right. Follow it for about 40 metres. Climb 4 metres. You will pass a white van in a driveway on your right. Just after it, there is a white van parked beside the road on your left. Stop next to it. Keep clear of obstacles on the way.
JSON: {"subgoals":[{"action":"takeoff"},{"action":"turn","direction":"right"},{"action":"follow_road","distance_m":90},{"action":"turn","direction":"left"},{"action":"follow_road","distance_m":70},{"action":"turn","direction":"right"},{"action":"follow_road","distance_m":40},{"action":"climb","metres":4},{"action":"find","role":"landmark","color":"white","object":"van","side":"right"},{"action":"find","role":"target","color":"white","object":"van","side":"left"},{"action":"stop"}]}

Instruction: %s
JSON:"""


def _from_llm_json(raw: str, text: str) -> List[Dict]:
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        raise PlanError("no JSON object in the model output")
    try:
        obj = json.loads(raw[i:j + 1])
    except json.JSONDecodeError as e:
        raise PlanError(f"invalid JSON: {e}")
    def _nz(v):
        return None if v in (None, "null", "None", "none", "") else v
    obj = {"subgoals": [{k: _nz(v) for k, v in x.items()} if isinstance(x, dict) else x for x in obj.get("subgoals", [])]} \
        if isinstance(obj.get("subgoals"), list) else obj
    sg = obj.get("subgoals")
    if not isinstance(sg, list) or not sg:
        raise PlanError("missing 'subgoals' list")
    low = text.lower()
    out: List[Dict] = []
    for x in sg:
        if isinstance(x, dict) and x.get("action") == "descend":
            x = {**x, "action": "climb", "metres": -abs(float(x.get("metres") or 0))}
        if not isinstance(x, dict) or x.get("action") not in ACTIONS:
            raise PlanError(f"bad sub-goal: {x!r}")
        a = x["action"]
        g: Dict = {"action": a}
        if a == "turn":
            g["direction"] = x.get("direction"); g["degrees"] = 90
            dg = x.get("degrees")
            if dg is not None:
                dg = float(dg)
                if not any(abs(dg - float(m.group(1))) < 0.5 for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg|°)", low)):
                    raise PlanError(f"model turn angle {dg:g} is not in the instruction")
                if 10 <= dg <= 170:
                    g["degrees"] = dg
        elif a == "follow_road":
            d = x.get("distance_m")
            g["distance_m"] = None if d in (None, "null") else float(d)
        elif a == "climb":
            g["metres"] = float(x.get("metres"))
            if not any(abs(g["metres"] - c) <= 0.5 for c in _climbs(text)):      # SIGNED: "Climb 5 metres" is +5 (up); a plan with -5 (descend) would fly the drone into the ground
                raise PlanError(f"model altitude change {g['metres']:g} m is not in the instruction (the instruction says {_climbs(text)} m; climb = up = positive, descend = down = negative)")
        elif a == "find":
            g.update(role=x.get("role", "landmark"), color=x.get("color"), object=x.get("object"), side=x.get("side"))
        elif a == "stop":
            g["relation"] = "next_to"
        out.append(g)
        # grounding check: every word the model used must be in the instruction
        for k in ("direction", "color", "object", "side"):
            v = g.get(k)
            if v and not re.search(rf"\b{re.escape(str(v))}s?\b", low) and not (v == "gray" and "grey" in low):
                raise PlanError(f"model used {k}={v!r}, which is not in the instruction")
        if a == "follow_road" and g.get("distance_m") is not None:
            if not any(abs(dd - g["distance_m"]) <= 0.5 for dd in _all_distances(text)):
                raise PlanError(f"model distance {g['distance_m']} does not match the instruction")
    want_ang = sorted(float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg|°)", low) if 10 <= float(m.group(1)) <= 170 and abs(float(m.group(1)) - 90) > 0.5)
    have_ang = sorted(g["degrees"] for g in out if g["action"] == "turn" and abs(g.get("degrees", 90) - 90) > 0.5)
    if want_ang != have_ang:
        raise PlanError(f"the instruction names turn angles {want_ang} degrees but the plan has {have_ang}: add \"degrees\" to each turn that names one")
    if len(_climbs(text)) != sum(1 for g in out if g["action"] == "climb"):
        raise PlanError(f"the instruction asks for {len(_climbs(text))} altitude change(s) ({_climbs(text)} m) but the plan has "
                        f"{sum(1 for g in out if g['action'] == 'climb')} climb sub-goal(s); use climb with metres (negative = down)")
    # where the climb stands in the instruction must be where it stands in the plan: "Follow it for about 70 metres. Climb 5 metres." climbs AFTER the
    # leg (at the start of the search), not at the start of the flight
    t_clean = CLIMB_RE.sub("\x00", text)
    want_pos, seen = [], 0
    for part in t_clean.split("\x00")[:-1]:
        seen += len(_all_distances(part)); want_pos.append(seen)
    have_pos, nfollow = [], 0
    for g in out:
        if g["action"] == "follow_road" and g.get("distance_m") is not None:
            nfollow += 1
        elif g["action"] == "climb":
            have_pos.append(nfollow)
    if want_pos != have_pos:
        raise PlanError(f"the climb is in the wrong place: in the instruction it comes after {want_pos} stated distance(s), in the plan after {have_pos}; "
                        "keep the order of the instruction")
    want = sorted(_all_distances(text))
    have = sorted(float(g["distance_m"]) for g in out if g["action"] == "follow_road" and g.get("distance_m") is not None)
    for d in want:                                                            # every stated distance must be used once (a dropped last leg is the usual slip)
        hit = next((h for h in have if abs(h - d) <= 0.5), None)
        if hit is None:
            raise PlanError(f"the instruction states {d:g} m but no follow_road sub-goal uses it (every stated distance must appear, in order, "
                            "including the last leg after the final turn)")
        have.remove(hit)
    ds = [float(g["distance_m"]) for g in out if g["action"] == "follow_road" and g.get("distance_m") is not None]
    order = [d for d in _all_distances(text)]
    if len(ds) == len(order) and any(abs(a - b) > 0.5 for a, b in zip(ds, order)):
        raise PlanError("the follow_road distances are not in the order written in the instruction")
    return out


def decompose(text: str, ask_text: Optional[Callable[[str], str]] = None, retries: int = 3, rules_fallback: bool = False) -> Plan:
    """The LLM parses the instruction, and ONLY the LLM (week 12: no rule parser overriding it). The JSON is validated (schema, every word and
    number grounded in the instruction, every stated distance used, in order). A rejected answer is not replaced by rules: the model is asked
    again with the validator's complaint appended, up to `retries` times; if it still fails the mission is refused (PlanError) rather than
    flown on a guessed plan. Without a text model (ask_text None: the clearly labelled no-LLM flights) the rule parser is the only parser.
    `rules_fallback=True` restores the old behaviour (rules on rejection / disagreement) for offline comparisons only."""
    if ask_text is None:
        plan = decompose_rules(text)
        plan.source = "rules(no_llm)"
        return plan
    prompt = LLM_PROMPT % text
    raw, err, tries = "", "", []
    for k in range(max(1, retries)):
        try:
            raw = ask_text(prompt)
            notes: List[str] = []
            goals = _normalise(_from_llm_json(raw, text), notes)
            if tries:
                notes.append(f"LLM answer accepted on attempt {k + 1}; rejected before: {tries}")
            return Plan(text, goals, "llm", notes, raw)
        except (PlanError, ValueError, TypeError, KeyError) as e:
            err = str(e); tries.append(err)
            prompt = (LLM_PROMPT % text) + f" {raw.strip()}\nThat JSON is wrong: {err}. Output the corrected JSON only.\nJSON:"
    if rules_fallback:
        rules = decompose_rules(text)
        rules.source, rules.raw_llm = "rules(llm_rejected)", raw
        rules.notes.append(f"LLM output rejected {len(tries)} times: {tries}")
        return rules
    raise PlanError(f"the text model could not produce a valid plan after {len(tries)} attempts: {tries}")


# ------------------------------------------------------------------------------------------------ phrases for the ground-side check
def _descriptor(clause: str, obj: str) -> str:
    """What the instruction says about the object besides colour and side: 'in a front yard', 'parked beside the road'."""
    m = re.search(rf"\b{obj}s?\b\s*(.*)$", clause.lower())
    tail = m.group(1) if m else ""
    tail = re.sub(r"\b(?:on|to|at|in)\s+(?:your|the|my)\s+(?:left|right)\b.*$|\b(?:left|right)[- ]hand side\b.*$|\b(?:left|right) side\b.*$", "", tail)
    return re.sub(r"[\s.,;!?]+$", "", tail).strip()


def attach_phrases(plan: Plan) -> Plan:
    """Give every find sub-goal the instruction's own wording ("a red car in a front yard"), so the ground-side VLM can be asked
    whether an observation satisfies THE SENTENCE the operator wrote, not only a colour and an object. Works for plans from
    either parser (the i-th find sub-goal takes the i-th find clause with the same colour and object). Mutates and returns the plan."""
    clauses = []
    for c in _split(plan.text):
        f = _find_clause(c)
        if f is not None:
            clauses.append((f, c))
    used = set()
    for g in plan.subgoals:
        if g["action"] != "find":
            continue
        for k, (f, c) in enumerate(clauses):
            if k not in used and f["color"] == g["color"] and f["object"] == g["object"]:
                used.add(k)
                d = _descriptor(c, g["object"])
                g["phrase"] = f"a {g['color']} {g['object']}" + (f" {d}" if d else "")
                break
        else:
            g["phrase"] = f"a {g['color']} {g['object']}"
    return plan
