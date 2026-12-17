"""Link between the UAV and the ground-station VLM/LLM.

Division of labour (the hierarchical architecture):
  onboard AI        "what and where": category, box, confidence, colour, left/centre/right, track id   (vlnav/onboard.py)
  ground VLM / LLM  "does this observation satisfy the CURRENT natural-language sub-goal?"           (this module)

Only a CANDIDATE observation crosses the link, one at a time: the sub-goal wording, the onboard observation and a JPEG crop
around the candidate. The ground answers YES / NO. Every message in both directions is logged with its size, so the
information exchanged between the two sides is on record (ground_link.jsonl) and the traffic can be quoted in the report.

The ground station is a separate OS process on the laptop (the VLM worker); `GroundLink` is the only place that talks to it.
Two prompt/crop settings reproduce the two methods that are compared:
  generic + half   "Is there a red car parked beside the road?" on the left or right image half   (the red-blob baseline)
  semantic + box   the instruction's own phrase + the onboard observation, on a crop around the detection"""
from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from .tiling import region_crop
from .vlm_worker import VLMKind

SEMANTIC_PROMPT = ("Task: find {phrase}. The onboard detector reports a {colour} {label} {where}; "
                   "this image is a crop around it. Does the crop show {phrase}? Answer YES or NO.")


def context_crop(rgb: np.ndarray, box_xywh, scale: float = 3.0, min_side: int = 160) -> np.ndarray:
    """A crop centred on the detection with `scale` x its larger side of context (min `min_side` px), kept inside the frame."""
    H, W = rgb.shape[:2]
    x, y, w, h = box_xywh
    side = int(max(min_side, scale * max(w, h)))
    side = min(side, W, H)
    x0 = int(round(x + w / 2 - side / 2)); y0 = int(round(y + h / 2 - side / 2))
    x0 = max(0, min(W - side, x0)); y0 = max(0, min(H - side, y0))
    return rgb[y0:y0 + side, x0:x0 + side]


def _where(side: str) -> str:
    return "near the centre of the camera view" if side == "centre" else f"on the {side} side of the camera view"


class GroundLink:
    def __init__(self, vlm, prompt_mode: str = "generic", crop_mode: str = "half", jpeg_quality: int = 85,
                 ttl_s: float = 20.0, log_path: Optional[str] = None):
        if prompt_mode not in ("generic", "semantic") or crop_mode not in ("half", "box"):
            raise ValueError("prompt_mode: generic|semantic, crop_mode: half|box")
        self.vlm, self.prompt_mode, self.crop_mode = vlm, prompt_mode, crop_mode
        self.jpeg_quality, self.ttl_s = jpeg_quality, ttl_s
        self._rid: Optional[int] = None
        self._sent_t = 0.0
        self._sent: Dict = {}
        self.records: List[Dict] = []
        self.rtt: List[float] = []
        self.n_sent = self.n_yes = self.n_no = self.n_stale = 0
        self.up_bytes = self.down_bytes = 0
        self.last_crop: Optional[np.ndarray] = None
        self.last_query: Optional[str] = None
        self.last_verdict: Optional[Dict] = None
        self._f = open(log_path, "w") if log_path else None

    # ---------------------------------------------------------------- message construction
    @property
    def busy(self) -> bool:
        return self._rid is not None

    def build_prompt(self, q: Dict, cand: Optional[Dict]) -> str:
        if self.prompt_mode == "semantic" and cand is not None and "label" in cand:
            return SEMANTIC_PROMPT.format(phrase=q.get("phrase") or f"a {q.get('colour', 'red')} {q.get('object', 'car')}",
                                          colour=cand.get("colour", q.get("colour", "red")), label=cand["label"],
                                          where=_where(cand.get("side", "centre")))
        return q["prompt"]

    def make_crop(self, rgb: np.ndarray, q: Dict, cand: Optional[Dict]):
        if self.crop_mode == "box" and cand is not None and "label" in cand:
            return context_crop(rgb, (cand["x"], cand["y"], cand["w"], cand["h"])), "box"
        return region_crop(rgb, q["region"]), q["region"]

    def send(self, q: Dict, rgb: np.ndarray, t: float) -> Dict:
        cand = q.get("candidate")
        crop, kind = self.make_crop(rgb, q, cand)
        prompt = self.build_prompt(q, cand)
        ok, jpg = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        obs = None if cand is None or "label" not in cand else {k: cand[k] for k in ("label", "conf", "colour", "side", "track_id", "age", "cx", "cy", "x", "y", "w", "h") if k in cand}
        msg = {"kind": "candidate", "t": round(t, 2), "subgoal": q.get("subgoal"), "role": q.get("role"), "phrase": q.get("phrase"),
               "observation": obs, "prompt": prompt, "crop": kind, "crop_wh": [int(crop.shape[1]), int(crop.shape[0])]}
        msg["bytes"] = int(len(jpg) if ok else 0) + len(json.dumps(msg, default=float))
        self._rid = self.vlm.submit(VLMKind.GROUNDING, {"rgb": crop, "prompt": prompt}, key=q["key"], ttl_s=self.ttl_s)
        self._sent_t, self._sent = time.monotonic(), msg
        self.n_sent += 1
        self.up_bytes += msg["bytes"]
        self.last_crop, self.last_query, self.last_verdict = crop.copy(), q.get("phrase") or prompt, None
        self._log(msg)
        return msg

    # ---------------------------------------------------------------- verdicts
    def poll(self, t: float) -> Optional[Dict]:
        """The ground's answer to the message in flight, or None (still waiting, or the request went stale)."""
        if self._rid is None:
            return None
        r = self.vlm.result(self._rid)
        if r is None:
            if self.vlm.is_stale(self._rid):
                self._rid = None
                self.n_stale += 1
                self._log({"kind": "stale", "t": round(t, 2), "subgoal": self._sent.get("subgoal")})
            return None
        self._rid = None
        yes = r.error is None and r.answer == "YES"
        rec = {"kind": "verdict", "t": round(t, 2), "subgoal": self._sent.get("subgoal"), "yes": bool(yes), "backend": r.backend,
               "latency_s": round(time.monotonic() - self._sent_t, 2), "model_s": round(float(r.latency_s or 0.0), 2), "error": r.error}
        rec["bytes"] = len(json.dumps(rec))
        self.n_yes += 1 if yes else 0
        self.n_no += 0 if yes else 1
        self.rtt.append(rec["latency_s"])
        self.down_bytes += rec["bytes"]
        self.last_verdict = rec
        self._log(rec)
        return rec

    # ---------------------------------------------------------------- bookkeeping
    def _log(self, rec: Dict) -> None:
        self.records.append(rec)
        if self._f:
            self._f.write(json.dumps(rec, default=float) + "\n"); self._f.flush()

    def stats(self, duration_s: float) -> Dict:
        a = np.asarray(self.rtt) if self.rtt else None
        return {"prompt_mode": self.prompt_mode, "crop_mode": self.crop_mode, "queries": self.n_sent, "yes": self.n_yes, "no": self.n_no,
                "stale": self.n_stale, "queries_per_min": round(self.n_sent / max(duration_s, 1e-6) * 60.0, 2),
                "uplink_bytes": self.up_bytes, "downlink_bytes": self.down_bytes,
                "uplink_kb_per_query": round(self.up_bytes / 1024.0 / max(self.n_sent, 1), 1),
                "round_trip_s": None if a is None else {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
                                                        "max": round(float(a.max()), 2)}}

    def close(self) -> None:
        if self._f:
            self._f.close(); self._f = None
