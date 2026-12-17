"""DINOv2 junction cue (pure logic on embeddings: no models, no simulator; unit-tested).

A junction is recognised from a PROTOTYPE: the mean DINOv2 embedding of a few example frames that show it (positive) and of
frames that do not (negative), both saved in a small .npz next to the scenario. Score = cos(frame, pos) - cos(frame, neg);
a frame votes YES when the score exceeds `margin`. A junction is CONFIRMED only after `need` consecutive YES votes (the scan
rotates in steps, one vote per step), so a single look-alike frame can never switch the sub-goal. After a confirmation a
refractory distance keeps the same junction from being counted twice."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass
class JunctionPrototype:
    pos: np.ndarray                      # (384,) unit
    neg: np.ndarray                      # (384,) unit
    margin: float = 0.0
    n_pos: int = 0
    n_neg: int = 0

    @classmethod
    def build(cls, emb: np.ndarray, labels: Sequence[int], margin: float = 0.0) -> "JunctionPrototype":
        lab = np.asarray(labels)
        P, N = emb[lab == 1], emb[lab == -1]
        if len(P) < 2 or len(N) < 2:
            raise ValueError(f"need >= 2 positive and >= 2 negative frames (have {len(P)} / {len(N)})")
        return cls(_unit(P.mean(0)), _unit(N.mean(0)), margin, len(P), len(N))

    def score(self, emb: np.ndarray) -> float:
        e = _unit(np.asarray(emb, np.float64))
        return float(e @ self.pos - e @ self.neg)

    def vote(self, emb: np.ndarray) -> bool:
        return self.score(emb) > self.margin

    def save(self, path: str) -> None:
        np.savez(path, pos=self.pos, neg=self.neg, margin=self.margin, n_pos=self.n_pos, n_neg=self.n_neg)

    @classmethod
    def load(cls, path: str) -> "JunctionPrototype":
        z = np.load(path)
        return cls(z["pos"], z["neg"], float(z["margin"]), int(z["n_pos"]), int(z["n_neg"]))


@dataclass
class JunctionConfirm:
    need: int = 3                        # consecutive YES votes
    refractory_m: float = 25.0           # distance flown after a confirmation before another one can count
    run: int = 0
    scores: list = field(default_factory=list)
    _blocked_until: Optional[float] = None

    def update(self, voted_yes: bool, score: float, dist_m: float) -> bool:
        """One vote per scan step / frame. Returns True exactly when the junction becomes confirmed."""
        self.scores.append(round(score, 3))
        if self._blocked_until is not None and dist_m < self._blocked_until:
            self.run = 0
            return False
        self.run = self.run + 1 if voted_yes else 0
        if self.run >= self.need:
            self._blocked_until = dist_m + self.refractory_m
            self.run = 0
            return True
        return False


@dataclass
class KnnJunction:
    """Same interface as JunctionPrototype (score / vote / margin) but keeps every example: score = mean of the top-k cosines to
    the positive examples minus the same for the negative ones. One average vector blurs views taken from different places."""
    P: np.ndarray                        # (n_pos, d) unit rows
    N: np.ndarray                        # (n_neg, d) unit rows
    k: int = 1
    margin: float = 0.0

    @classmethod
    def build(cls, emb: np.ndarray, labels: Sequence[int], k: int = 1, margin: float = 0.0) -> "KnnJunction":
        lab = np.asarray(labels)
        P, N = emb[lab == 1], emb[lab == -1]
        if len(P) < 2 or len(N) < 2:
            raise ValueError(f"need >= 2 positive and >= 2 negative frames (have {len(P)} / {len(N)})")
        u = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        return cls(u(P), u(N), k, margin)

    def score(self, emb: np.ndarray) -> float:
        e = _unit(np.asarray(emb, np.float64))
        top = lambda M: float(np.sort(M @ e)[-min(self.k, len(M)):].mean())
        return top(self.P) - top(self.N)

    def vote(self, emb: np.ndarray) -> bool:
        return self.score(emb) > self.margin
