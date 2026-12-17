"""Overlay for the implementation video: camera view with the detections + a side panel showing the instruction, the
sub-goal checklist, the current decision, the search window, the recogniser evidence, the ONBOARD AI line (detector, latency),
the GROUND-SIDE verification (the sub-goal phrase asked, the crop sent, the YES/NO verdict) and the latest events."""
from __future__ import annotations

import textwrap
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

PANEL_W = 460
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG, FG, DIM = (32, 28, 26), (240, 240, 240), (150, 150, 150)
GREEN, AMBER, BLUE, RED = (110, 200, 110), (60, 180, 240), (240, 170, 80), (80, 80, 230)


def _text(img, s, x, y, scale=0.46, color=FG, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    return y


PANEL_H = 720


def draw(frame: np.ndarray, status: Dict, blobs: Sequence[Dict], instruction: str, events: List[Dict], plan_source: str,
         clock_s: float, backend: str = "-", extra: Optional[Dict] = None) -> np.ndarray:
    """extra (optional, onboard-AI mode): {"dets": [Detection.to_dict()...], "onboard": str, "ground": {"query": str, "verdict": bool|None,
    "latency_s": float|None, "crop": ndarray|None, "n": int}}"""
    h, w = frame.shape[:2]
    cam = frame.copy()
    sel = {b.get("track_id") for b in blobs if "track_id" in b}
    for d in (extra or {}).get("dets", []):                               # every detection the onboard AI reports: thin box + label
        chosen = d["track_id"] in sel
        col = (0, 255, 255) if chosen else (235, 235, 235)
        cv2.rectangle(cam, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), col, 2 if chosen else 1)
        lab = f"{d['label']} {d['conf']:.2f} {d['colour']} {d['side'][0].upper()} #{d['track_id']}"
        cv2.putText(cam, lab, (int(d["x1"]), max(12, int(d["y1"]) - 4)), FONT, 0.42, col, 1, cv2.LINE_AA)
    for b in blobs[:4]:
        if "label" in b:
            continue                                                     # already drawn above, with its label
        cv2.rectangle(cam, (b["x"] - 4, b["y"] - 4), (b["x"] + b["w"] + 4, b["y"] + b["h"] + 4), (0, 255, 255), 2)
    panel = np.full((max(h, PANEL_H), PANEL_W, 3), BG, np.uint8)
    y = 22
    _text(panel, "INSTRUCTION", 10, y, 0.42, DIM); y += 18
    for line in textwrap.wrap(instruction, 62)[:5]:
        _text(panel, line, 10, y, 0.42); y += 16
    y += 6
    _text(panel, f"SUB-GOALS  (parsed by {plan_source})", 10, y, 0.42, DIM); y += 18
    for lab, st in status["goals"]:
        mark, col = {"done": ("[x]", GREEN), "active": (">>", AMBER), "pending": ("[ ]", DIM)}[st]
        _text(panel, f"{mark} {lab[:44]}", 10, y, 0.42, col); y += 17
    y += 6
    _text(panel, "DECISION", 10, y, 0.42, DIM); y += 18
    for line in textwrap.wrap(status["text"], 56)[:2]:
        _text(panel, line, 10, y, 0.5, AMBER, 1); y += 18
    y += 4
    # search window bar (distance prior)
    hi = max(status["hi"], 1.0)
    bar_x0, bar_x1, bar_y = 10, PANEL_W - 10, y + 14
    cv2.rectangle(panel, (bar_x0, bar_y), (bar_x1, bar_y + 10), (70, 70, 70), -1)
    lo_x = int(bar_x0 + (bar_x1 - bar_x0) * min(status["lo"] / hi, 1.0))
    cv2.rectangle(panel, (lo_x, bar_y), (bar_x1, bar_y + 10), (90, 120, 60), -1)
    px = int(bar_x0 + (bar_x1 - bar_x0) * max(0.0, min(status["route_m"] / hi, 1.0)))
    cv2.circle(panel, (px, bar_y + 5), 7, AMBER, -1)
    _text(panel, f"odometry {status['route_m']:.0f} m   search window {status['lo']:.0f}-{status['hi']:.0f} m (prior)", 10, bar_y + 30, 0.4, DIM)
    y = bar_y + 52
    _text(panel, f"recogniser level: {status['tracker']}", 10, y, 0.44); y += 18
    ans = " ".join("YES" if a else "no" for a in status["vlm"][-6:]) or "-"
    _text(panel, f"VLM ({backend}) yes/no: {ans}", 10, y, 0.44); y += 22
    if extra:
        _text(panel, "ONBOARD AI", 10, y, 0.42, DIM); y += 16
        _text(panel, str(extra.get("onboard", "-"))[:66], 10, y, 0.42); y += 22
        g = extra.get("ground") or {}
        _text(panel, "GROUND VLM: does this satisfy the sub-goal?", 10, y, 0.42, DIM); y += 16
        top = y
        for line in textwrap.wrap(f"asked: {g.get('query') or '-'}", 34)[:3]:
            _text(panel, line, 10, y, 0.42); y += 16
        v = g.get("verdict")
        txt, col = ("waiting ...", AMBER) if v is None and g.get("query") else ("YES, satisfied", GREEN) if v else ("NO, not satisfied", RED) if v is False else ("-", DIM)
        _text(panel, txt + (f"  ({g['latency_s']:.1f} s)" if g.get("latency_s") else ""), 10, y, 0.5, col, 1); y += 18
        _text(panel, f"queries so far: {g.get('n', 0)}", 10, y, 0.4, DIM); y += 8
        crop = g.get("crop")
        if crop is not None and crop.size:
            th = 112
            tw = max(1, int(crop.shape[1] * th / crop.shape[0])); tw = min(tw, 150)
            thumb = cv2.resize(crop, (tw, th))
            x0 = PANEL_W - 10 - tw
            # a long instruction pushes this block down: clip the thumbnail to the panel instead of crashing the mission
            h_av = min(th, panel.shape[0] - top)
            if h_av > 8:
                panel[top:top + h_av, x0:x0 + tw] = thumb[:h_av]
                cv2.rectangle(panel, (x0 - 1, top - 1), (x0 + tw, top + h_av), col, 2)
        y = max(y, top + 112) + 14
    _text(panel, "EVENTS", 10, y, 0.42, DIM); y += 16
    for e in events[-5:]:
        s = f"{e['t']:5.1f}s {e['kind']}"
        extra = {k: v for k, v in e.items() if k in ("state", "level", "role", "yes", "why", "action")}
        s = s.replace("recogniser_state", "recogniser").replace("condition_confirmed", "confirmed")
        if extra:
            s += " " + " ".join(f"{k}={v}" for k, v in extra.items())
        _text(panel, s[:68], 10, y, 0.38, FG); y += 15
    if status["finished"]:
        col = GREEN if status["success"] else RED
        _text(panel, "DESTINATION VERIFIED" if status["success"] else f"STOPPED: {status['failure']}", 10, panel.shape[0] - 14, 0.6, col, 2)
    _text(cam, f"t={clock_s:5.1f}s", 8, 20, 0.55, (255, 255, 255), 2)
    out_h = max(h, panel.shape[0])
    canvas = np.full((out_h, w + PANEL_W, 3), BG, np.uint8)
    canvas[:h, :w] = cam
    canvas[:panel.shape[0], w:] = panel
    return canvas
