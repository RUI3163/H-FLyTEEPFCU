"""Landmark inventory helpers (pure, no models, no simulator): parse VLM tag lists and road-layout answers, then
aggregate them along the flown path so a scenario can be chosen from what the model actually recognises."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence

TAG_PROMPT = ("List the distinct things visible in this drone image that could serve as navigation landmarks: buildings (give "
              "colour or roof), vehicles, fences, water, signs, road structures. Answer with a comma-separated list of at most "
              "8 short noun phrases.")
LAYOUT_PROMPT = ("Which best describes the road ahead? Choose exactly one: straight road, bend to the left, bend to the right, "
                 "T-junction, crossroads, fork, dead end. Answer with the phrase only.")
LAYOUTS = ("straight", "bend_left", "bend_right", "t_junction", "crossroads", "fork", "dead_end", "unknown")
_ARTICLES = {"a", "an", "the", "some", "several", "many", "two", "three", "one"}


def parse_tags(text: str, max_tags: int = 8, max_words: int = 4) -> List[str]:
    """'A red-roof house, two trees; a parked car.' -> ['red-roof house', 'trees', 'parked car']."""
    out: List[str] = []
    for part in re.split(r"[,;\n]|\band\b", (text or "").lower()):
        words = [w for w in re.findall(r"[a-z][a-z\-']*", part) if w not in _ARTICLES]
        if not words or len(words) > max_words:
            continue
        tag = " ".join(words)
        if tag not in out:
            out.append(tag)
        if len(out) >= max_tags:
            break
    return out


def classify_layout(text: str) -> str:
    t = (text or "").lower()
    if re.search(r"\bt[\s\-]*(junction|intersection)\b", t): return "t_junction"
    if re.search(r"cross\s*road|four[\s\-]*way|\bcrossing\b", t): return "crossroads"
    if re.search(r"\bfork\b|\by[\s\-]*junction\b", t): return "fork"
    if re.search(r"dead[\s\-]*end|cul[\s\-]*de[\s\-]*sac", t): return "dead_end"
    if re.search(r"bend|curve|turn", t):
        if "left" in t: return "bend_left"
        if "right" in t: return "bend_right"
    if "straight" in t: return "straight"
    if "intersection" in t or "junction" in t: return "crossroads"
    return "unknown"


def aggregate_tags(frames: Sequence[dict], min_frames: int = 2) -> List[dict]:
    """frames: dicts with i, path_m, tags. Plural tags merge into the singular when both occur. Returns tags that occur
    in >= min_frames frames, most frequent first, with the path range they span and example frame ids."""
    vocab = {t for f in frames for t in f.get("tags", [])}
    canon = {t: (t[:-1] if t.endswith("s") and t[:-1] in vocab else t) for t in vocab}
    seen: Dict[str, List[dict]] = defaultdict(list)
    for f in frames:
        for t in {canon[t] for t in f.get("tags", [])}:
            seen[t].append(f)
    rows = []
    for t, fs in seen.items():
        if len(fs) < min_frames:
            continue
        pm = [f["path_m"] for f in fs]
        rows.append({"tag": t, "n_frames": len(fs), "path_m_first": round(min(pm), 1), "path_m_last": round(max(pm), 1),
                     "examples": [f["i"] for f in fs[:: max(1, len(fs) // 4)][:4]]})
    rows.sort(key=lambda r: (-r["n_frames"], r["tag"]))
    return rows


def layout_segments(frames: Sequence[dict], min_run: int = 2) -> List[dict]:
    """Consecutive frames with the same layout answer -> segments (runs shorter than min_run are merged away)."""
    segs: List[dict] = []
    for f in frames:
        lay = f.get("layout", "unknown")
        if segs and segs[-1]["layout"] == lay:
            segs[-1]["path_m_last"] = f["path_m"]; segs[-1]["n"] += 1
        else:
            segs.append({"layout": lay, "path_m_first": f["path_m"], "path_m_last": f["path_m"], "n": 1})
    return [s for s in segs if s["n"] >= min_run]
