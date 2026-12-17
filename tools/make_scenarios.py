"""Harder, more realistic scenario suite (Week 14). Reads a base scenario yaml and writes perturbed copies.
The ground-truth goal, radius and reference path are NEVER changed: only what the operator *says* changes.
Levels (seeded, reproducible):
  d15 / d30   every stated distance is scaled by 1+u*0.15 / 1+u*0.30, u~U(-1,1) per leg (a human estimates distances badly)
  open        the last leg loses its distance ("Follow it until you reach ...") -> open search window for BOTH methods
  para        wording paraphrased (parser robustness)
  combo       d30 + para
Usage: python tools/make_scenarios.py scenario_H1.yaml --levels d15 d30 open para combo --seeds 5 --out scenarios_w14
"""
from __future__ import annotations
import argparse, random, re, sys
from pathlib import Path
import yaml

DIST = re.compile(r"(about|around|roughly|approximately)\s+(\d+(?:\.\d+)?)\s+(metres|meters|m)\b", re.I)
PARA = [("Follow it for about", ["Continue along it for roughly", "Keep going for around", "Proceed for approximately"]),
        ("Take off and turn", ["Lift off, then turn", "Launch and turn"]),
        ("Stop next to it", ["Come to a halt beside it", "Halt next to it", "Stop alongside it"]),
        ("Keep clear of obstacles on the way.", ["Avoid any obstacles on the way.", "Stay clear of obstacles."])]


def perturb_distances(text: str, rel: float, rng: random.Random) -> str:
    def f(m):
        d = float(m.group(2)) * (1.0 + rng.uniform(-1, 1) * rel)
        return f"{m.group(1)} {max(5, round(d))} {m.group(3)}"
    return DIST.sub(f, text)


def open_last_leg(text: str) -> str:
    ms = list(DIST.finditer(text))
    if not ms:
        return text
    m = ms[-1]
    head = re.sub(r"\s+for\s*$", "", text[:m.start()].rstrip())
    return head + " until you reach the target" + text[m.end():]


def paraphrase(text: str, rng: random.Random) -> str:
    for old, alts in PARA:
        if old in text:
            if old == "Follow it for about":
                text = re.sub(old, lambda _: rng.choice(alts), text)          # each leg picks its own wording
            else:
                text = text.replace(old, rng.choice(alts))
    return text


def make(base: dict, level: str, seed: int) -> dict:
    rng = random.Random(f"{base['name']}-{level}-{seed}")
    t = " ".join(str(base["instruction"]).split())
    if level in ("d15", "d30", "combo"):
        t = perturb_distances(t, 0.15 if level == "d15" else 0.30, rng)
    if level == "open":
        t = open_last_leg(t)
    if level in ("para", "combo"):
        t = paraphrase(t, rng)
    sc = dict(base)
    sc["name"] = f"{base['name']}_{level}_s{seed}"
    sc["instruction"] = t
    sc["perturbation"] = {"level": level, "seed": seed, "base": base["name"]}
    return sc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("--levels", nargs="+", default=["d15", "d30", "open", "para", "combo"])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--out", default="scenarios_w14")
    a = ap.parse_args(argv)
    base = yaml.safe_load(open(a.base, encoding="utf-8"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n = 0
    for lv in a.levels:
        for s in range(1, (1 if lv in ("open", "para") else a.seeds) + 1):
            sc = make(base, lv, s)
            (out / f"scenario_{sc['name']}.yaml").write_text(yaml.safe_dump(sc, sort_keys=False, allow_unicode=True, width=10000), encoding="utf-8")
            n += 1
    print(f"wrote {n} scenarios to {out}")


if __name__ == "__main__":
    main()
