"""Day-1 scene exploration (EVALUATION/SURVEY ONLY: records the ground-truth pose next to each frame so a scenario can be
designed and its landmarks labelled). Keyboard flight like m1_survey; a frame (RGB + depth) is saved automatically every
every_m metres of path or every every_deg degrees of yaw, plus on demand. Number keys 1-9 drop a numbered mark at the
current position (write what each number means in marks.txt afterwards).

Keys (press, the command lasts ~0.4 s):  w/s forward/back  a/d strafe  j/k yaw LEFT/RIGHT  r/f climb/descend
  SPACE hover   g save a frame now   1-9 numbered mark   x finish: land and write index.jsonl
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import queue
import threading
import time
from typing import Optional

from .config import Config
from .frameio import save_frame

log = logging.getLogger("explore")
STEP_V, STEP_YAW_DPS, CMD_S = 3.0, 30.0, 0.4


class ExploreRecorder:
    """Pure decision/bookkeeping logic (unit-tested without the simulator)."""

    def __init__(self, out_dir: str, every_m: float = 5.0, every_deg: float = 30.0):
        self.out_dir, self.every_m, self.every_deg = out_dir, every_m, every_deg
        self.path_m = 0.0
        self._last_pos: Optional[tuple] = None          # last pose seen
        self._saved_pos: Optional[tuple] = None         # pose at the last saved frame
        self._saved_yaw = 0.0
        self._since_saved_m = 0.0
        self.entries: list = []

    @staticmethod
    def _dyaw(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    def update(self, n: float, e: float, yaw_deg: float) -> bool:
        """Feed every pose sample; True when a frame should be saved now."""
        if self._last_pos is not None:
            step = math.hypot(n - self._last_pos[0], e - self._last_pos[1])
            self.path_m += step; self._since_saved_m += step
        self._last_pos = (n, e)
        if self._saved_pos is None:
            return True
        return self._since_saved_m >= self.every_m or self._dyaw(yaw_deg, self._saved_yaw) >= self.every_deg

    def add(self, n: float, e: float, alt: float, yaw_deg: float, kind: str = "auto", mark: Optional[int] = None) -> dict:
        if kind != "mark":                              # marks do not reset the auto-save distance
            self._saved_pos, self._saved_yaw, self._since_saved_m = (n, e), yaw_deg, 0.0
        entry = {"i": len(self.entries), "stem": f"f{len(self.entries):04d}" if kind != "mark" else None, "kind": kind, "mark": mark,
                 "n": round(n, 2), "e": round(e, 2), "alt": round(alt, 2), "yaw_deg": round(yaw_deg % 360.0, 1),
                 "path_m": round(self.path_m, 1)}
        self.entries.append(entry)
        return entry

    def write(self) -> str:
        p = os.path.join(self.out_dir, "index.jsonl")
        with open(p, "w") as f:
            for en in self.entries:
                f.write(json.dumps(en) + "\n")
        return p


def _key_thread(q: "queue.Queue[str]", stop: threading.Event) -> None:
    import sys
    if os.name == "nt":
        import msvcrt
        while not stop.is_set():
            if msvcrt.kbhit():
                q.put(msvcrt.getwch().lower())
            else:
                time.sleep(0.02)
    else:
        for line in sys.stdin:
            for ch in line.rstrip("\n") or " ":
                q.put(ch.lower())
            if stop.is_set():
                break


async def run(cfg: Config, out_dir: str, yaw_sign: float, alt_m: float, every_m: float, every_deg: float) -> dict:
    from .groundtruth import GroundTruth
    from .sim_interface import SimInterface
    sim = SimInterface(cfg); sim.connect()
    gt = GroundTruth(sim, cfg.flight.ground_z_world)
    if not gt.wait(cfg.sim.pose_wait_s):
        raise RuntimeError("no actual_pose")
    rec = ExploreRecorder(out_dir, every_m, every_deg)
    frames_dir = os.path.join(out_dir, "frames")
    keys: "queue.Queue[str]" = queue.Queue(); stop = threading.Event()
    threading.Thread(target=_key_thread, args=(keys, stop), daemon=True).start()
    target_alt, cmd, t_cmd, last_print = alt_m, (0.0, 0.0, 0.0), 0.0, 0.0
    saving: Optional[asyncio.Task] = None

    async def grab(stem: str):
        rgb, dep = await asyncio.to_thread(sim.get_frame)
        save_frame(frames_dir, stem, rgb, dep)

    def maybe_grab(entry: dict):
        nonlocal saving
        if saving is not None and not saving.done():     # one capture at a time; the flight loop never waits for it
            entry["kind"] = "skipped_busy"; entry["stem"] = None
            return
        saving = asyncio.create_task(grab(entry["stem"]))

    try:
        await sim.takeoff(); print(__doc__)
        first = True
        while True:
            while not keys.empty():
                k = keys.get(); yaw = gt.yaw
                fwd = {"w": 1, "s": -1}.get(k, 0) * STEP_V
                right = {"d": 1, "a": -1}.get(k, 0) * STEP_V
                yr = {"k": 1, "j": -1}.get(k, 0) * math.radians(STEP_YAW_DPS) * yaw_sign
                target_alt += {"r": 1, "f": -1}.get(k, 0) * 1.0
                if k in "wsadjk":
                    cmd = (fwd * math.cos(yaw) - right * math.sin(yaw), fwd * math.sin(yaw) + right * math.cos(yaw), yr); t_cmd = time.monotonic()
                elif k == " ":
                    cmd = (0.0, 0.0, 0.0); t_cmd = 0.0
                elif k == "g":
                    maybe_grab(rec.add(gt.n, gt.e, gt.altitude, math.degrees(gt.yaw), "manual")); print("frame saved")
                elif k in "123456789":
                    rec.add(gt.n, gt.e, gt.altitude, math.degrees(gt.yaw), "mark", int(k)); print(f"mark {k} at path {rec.path_m:.0f} m")
                elif k == "x":
                    raise StopIteration
            active = time.monotonic() - t_cmd < CMD_S
            vn, ve, yr = cmd if active else (0.0, 0.0, 0.0)
            vd = max(-2.0, min(2.0, 0.7 * ((gt.ground_z0 - target_alt) - gt.z)))
            await sim.velocity(vn, ve, vd, 0.2, yaw_rate=yr)
            if rec.update(gt.n, gt.e, math.degrees(gt.yaw)) or first:
                first = False
                maybe_grab(rec.add(gt.n, gt.e, gt.altitude, math.degrees(gt.yaw), "auto"))
            if time.monotonic() - last_print > 3.0:
                last_print = time.monotonic()
                print(f"path {rec.path_m:6.0f} m   frames {sum(1 for x in rec.entries if x['stem'])}   alt {gt.altitude:.1f} m")
    except StopIteration:
        pass
    finally:
        stop.set()
        if saving is not None:
            await asyncio.gather(saving, return_exceptions=True)
        try:
            await sim.hover(); await sim.land(lambda: gt.altitude)
        except Exception as exc:
            log.error("landing failed: %s", exc)
        rec.write(); sim.disconnect()
    return {"frames": sum(1 for x in rec.entries if x["stem"]), "marks": [x for x in rec.entries if x["kind"] == "mark"],
            "path_m": round(rec.path_m, 1), "out_dir": out_dir}
