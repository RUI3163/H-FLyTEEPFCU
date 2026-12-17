"""Condition recognition gate (pure logic, no models): label frames along a flown path from path-distance ranges you
supply, then score yes/no answers. A scenario condition is only accepted when it passes the gate."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def label_frames(path_m: Sequence[float], positive: Sequence[Tuple[float, float]], margin_m: float = 5.0,
                 ignore: Sequence[Tuple[float, float]] = ()) -> List[int]:
    """+1 inside a positive range, -1 clearly outside (farther than margin_m from every range), 0 in the margin band
    or inside an ignore range (e.g. a detour whose views you cannot label)."""
    out = []
    for p in path_m:
        if any(a <= p <= b for a, b in ignore):
            out.append(0)
        elif any(a <= p <= b for a, b in positive):
            out.append(1)
        elif all(p < a - margin_m or p > b + margin_m for a, b in positive):
            out.append(-1)
        else:
            out.append(0)
    return out


def score(answers: Sequence[str], labels: Sequence[int]) -> Dict:
    """answers 'YES'/'NO' aligned with labels; frames with label 0 are ignored."""
    pos = [a == "YES" for a, l in zip(answers, labels) if l == 1]
    neg = [a == "YES" for a, l in zip(answers, labels) if l == -1]
    tpr = sum(pos) / len(pos) if pos else None
    fpr = sum(neg) / len(neg) if neg else None
    return {"n_pos": len(pos), "n_neg": len(neg), "tpr": None if tpr is None else round(tpr, 3),
            "fpr": None if fpr is None else round(fpr, 3)}


def gate(s: Dict, min_tpr: float = 0.7, max_fpr: float = 0.1, min_pos: int = 4, min_neg: int = 8) -> Tuple[bool, str]:
    if s["n_pos"] < min_pos or s["n_neg"] < min_neg:
        return False, f"not enough labelled frames (pos {s['n_pos']}/{min_pos}, neg {s['n_neg']}/{min_neg}): fly more frames"
    if s["tpr"] < min_tpr:
        return False, f"misses the condition too often (TPR {s['tpr']:.2f} < {min_tpr})"
    if s["fpr"] > max_fpr:
        return False, f"false alarms (FPR {s['fpr']:.2f} > {max_fpr})"
    return True, "pass"
