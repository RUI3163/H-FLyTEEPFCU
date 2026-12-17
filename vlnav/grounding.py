"""Text-to-node grounding: OpenCLIP ViT-B/32 scores every map image against "road intersection" prompts, then a VLM
yes/no confirms the top candidates. Runs BEFORE take-off (sim idle), one model at a time on the GPU: CLIP is loaded,
used and freed before the VLM is asked.

Pure functions (ranking, selection, goal-node choice) are tested without any model. `ClipScorer` needs open_clip + weights
(NOT run in the sandbox)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

POS_PROMPTS = ("an aerial view of a road intersection",
               "a drone view above a crossroads where two streets meet",
               "a view from above of a four-way street junction")
NEG_PROMPTS = ("an aerial view of a straight residential road with houses",
               "a drone view of a quiet street with trees and lawns",
               "a view from above of a house and a driveway")


@dataclass
class GroundingCfg:
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    device: str = "auto"
    top_k: int = 3                        # candidates sent to the VLM (spec: top 3)
    contrast: bool = True                 # score = mean(sim to POS) - mean(sim to NEG)
    pos_prompts: Tuple[str, ...] = POS_PROMPTS
    neg_prompts: Tuple[str, ...] = NEG_PROMPTS


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def clip_scores(img_emb: np.ndarray, pos_emb: np.ndarray, neg_emb: Optional[np.ndarray]) -> np.ndarray:
    """img_emb (N,D), pos_emb (P,D), neg_emb (Q,D)|None, all L2-normalised -> (N,) scores."""
    s = (img_emb @ pos_emb.T).mean(axis=1)
    if neg_emb is not None and len(neg_emb):
        s = s - (img_emb @ neg_emb.T).mean(axis=1)
    return s


def top_candidates(scores: np.ndarray, k: int) -> List[int]:
    return [int(i) for i in np.argsort(-scores)[:k]]


@dataclass
class GroundingResult:
    goal_rows: List[int]                  # map-array rows of the chosen goal nodes (one per pass/root)
    candidates: List[int]
    verdicts: Dict[int, str]              # row -> "YES"/"NO"
    verified: bool                        # False = no candidate got a VLM yes (best CLIP guess used)
    centroid: Tuple[float, float]
    scores: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))


def choose_goals(scores: np.ndarray, xy: np.ndarray, root: np.ndarray, vlm_yes: Callable[[int], bool], top_k: int = 3,
                 max_spread_m: float = 15.0) -> GroundingResult:
    """1. top_k nodes by CLIP score; 2. VLM yes/no on each; 3. the goal place = centroid of the YES nodes (if none say
    yes: the CLIP top-1, verified=False); YES nodes farther than max_spread_m from the best YES node are ignored;
    4. one goal node PER PASS: that pass's node nearest the centroid. (Passes are separate graph components, so the
    planner needs a goal in whichever component the start node falls in.)"""
    cands = top_candidates(scores, top_k)
    verdicts = {r: ("YES" if vlm_yes(r) else "NO") for r in cands}
    yes = [r for r in cands if verdicts[r] == "YES"]
    verified = bool(yes)
    anchor = yes if yes else cands[:1]
    best = anchor[0]
    keep = [r for r in anchor if np.linalg.norm(xy[r] - xy[best]) <= max_spread_m]
    c = xy[keep].mean(axis=0)
    goals = []
    for r in sorted(set(int(x) for x in root)):
        rows = np.where(root == r)[0]
        goals.append(int(rows[np.argmin(np.linalg.norm(xy[rows] - c, axis=1))]))
    return GroundingResult(goals, cands, verdicts, verified, (float(c[0]), float(c[1])), scores)


class ClipScorer:
    """OpenCLIP ViT-B/32 (open_clip.create_model_and_transforms / get_tokenizer / encode_image / encode_text).
    NOT run in the sandbox: needs open_clip_torch + weights download on your laptop."""

    def __init__(self, cfg: GroundingCfg):
        import open_clip
        import torch
        self.cfg, self.torch = cfg, torch
        self.device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
        self.model = self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.tok = open_clip.get_tokenizer(cfg.clip_model)

    def _dtype(self):
        return self.torch.float16 if self.device == "cuda" else self.torch.float32

    def encode_text(self, prompts: Sequence[str]) -> np.ndarray:
        with self.torch.no_grad():
            t = self.model.encode_text(self.tok(list(prompts)).to(self.device))
        return l2n(t.float().cpu().numpy())

    def encode_images(self, bgr_list: Sequence[np.ndarray], batch: int = 16) -> np.ndarray:
        import cv2
        from PIL import Image
        out = []
        with self.torch.no_grad():
            for i in range(0, len(bgr_list), batch):
                x = self.torch.stack([self.preprocess(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)))
                                      for b in bgr_list[i:i + batch]]).to(self.device, dtype=self._dtype())
                out.append(self.model.encode_image(x).float().cpu().numpy())
        return l2n(np.concatenate(out))

    def free(self) -> None:
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
