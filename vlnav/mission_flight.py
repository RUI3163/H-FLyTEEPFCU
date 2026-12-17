"""Live end-to-end mission: natural-language instruction -> sub-goals -> observe -> recognise -> act -> verify.

NAVIGATION uses only: the camera, the IMU gyro, the commanded velocity (dead reckoning) and an altitude reading for height
hold. The simulator's ground-truth pose is read ONLY to (a) hold height like the mapping flights and (b) score the result
at the end (distance to the evaluation goal); it never reaches the executor. Output (runs/mission_<ts>/): plan.json,
events.jsonl, mission.mp4 (camera + HUD), mission_report.json, mission.log."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from typing import Callable, Dict, Optional

import cv2
import numpy as np

from .avoid import AvoidCfg, Avoider, clearances
from .config import Config
from .ground_link import GroundLink
from .hud import draw
from .instruction import Plan, PlanError, attach_phrases, decompose
from .enav_style import EnavExecutor
from .mission_exec import ExecCfg, MissionExecutor, UnsupportedCondition
from .odometry import DeadReckoner
from .onboard import OnboardPerception, to_blobs
from .redblob import red_blobs
from .vlm_worker import VLMClient, VLMKind

COLLISION_WINDOW_M, COLLISION_RATIO = 12.0, 0.2      # odometry says 12 m flown but the ground truth moved < 20 % of it: the drone is stuck against something
log = logging.getLogger("mission")
CONTROL_HZ = 20.0


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def ask_text_blocking(client: VLMClient, timeout_s: float = 150.0) -> Callable[[str], str]:
    """Synchronous text request used BEFORE take-off (the drone is on the ground, nothing is time-critical)."""
    def ask(prompt: str) -> str:
        rid = client.submit(VLMKind.TEXT, {"prompt": prompt, "max_new": 400, "timeout_s": 120.0}, key="decompose")
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            r = client.result(rid)
            if r is not None:
                return (r.answer or "") if r.error is None else ""
            time.sleep(0.05)
        return ""
    return ask


def connect_with_wait(make_sim, wait_s: float, sleep=time.sleep, now=time.monotonic, say=print):
    """Connect to the simulator; with wait_s > 0 keep retrying until then. The VLM is loaded BEFORE this runs, so the person can start the
    flight command first, let the model warm up on an idle GPU, and only then launch the simulator (which renders at 100% GPU)."""
    deadline = now() + max(0.0, wait_s)
    last_say = -1e9
    while True:
        sim = make_sim()
        try:
            sim.connect()
            return sim
        except Exception as exc:
            if wait_s <= 0 or now() >= deadline:
                raise
            if now() - last_say >= 15.0:
                say(f"waiting for the simulator ({int(deadline - now())} s left): start it now ... ({type(exc).__name__})")
                last_say = now()
            sleep(3.0)


def warm_up(client: VLMClient, timeout_s: float = 170.0) -> bool:
    """One image request on the ground so the CUDA warm-up never happens in flight. True = a REAL model answered.
    The request gets a long time-to-live: loading + warm-up easily exceeds the 60 s default (that made it 'stale')."""
    gray = np.full((480, 640, 3), 127, np.uint8)
    t0 = time.monotonic()
    for attempt in range(2):
        rid = client.submit(VLMKind.GROUNDING, {"rgb": gray, "prompt": "Is there a red car? Answer YES or NO."},
                            key=f"warmup{attempt}", ttl_s=timeout_s)
        while time.monotonic() - t0 < timeout_s:
            r = client.result(rid)
            if r is not None:
                if r.error == "stale":                  # answered too late: the model is loaded now, ask once more
                    break
                return r.error is None and client.degraded_reason is None and client.backend_name != "rule"
            time.sleep(0.05)
        else:
            return False
    return False


def _q(v) -> Dict:
    if not v:
        return {"median": None, "p95": None, "max": None}
    a = np.asarray(v)
    return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


class Perception:
    """Background frame grabber: always keeps only the LATEST frame; the control loop never waits for it.
    With `onboard` (the lightweight AI) every frame also goes through detector + colour + tracker in a worker thread; the
    red-blob finder always runs too (1 ms) so both methods can be compared on the same frames."""

    def __init__(self, sim, odo: DeadReckoner, t0: float, onboard: Optional[OnboardPerception] = None, avoid_cfg: Optional[AvoidCfg] = None, height_fn=None):
        self.sim, self.odo, self.t0, self.onboard = sim, odo, t0, onboard
        self.height_fn = height_fn                  # height above the ground (m): lets the avoider remove the flat ground from the depth image
        self.avoid_cfg = avoid_cfg if (avoid_cfg is not None and avoid_cfg.enabled) else None      # the depth image is fetched only when avoidance is on
        self.seq = 0
        self.latest: Optional[Dict] = None
        self._task: Optional[asyncio.Task] = None
        self.n_frames = 0
        self.blob_ms: list = []
        self.agree = {"both": 0, "blob_only": 0, "onboard_only": 0, "neither": 0}        # red blob >= 150 px vs a red vehicle detection

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _loop(self) -> None:
        while True:
            try:
                rgb, depth = await asyncio.to_thread(self.sim.get_frame, self.avoid_cfg is not None)
                clear = clearances(depth, self.avoid_cfg, self.height_fn() if self.height_fn else None) if (self.avoid_cfg is not None and depth is not None) else None
                n, e, yaw = self.odo.pose()
                if clear is not None:
                    clear["_pose"] = (n, e, yaw)                          # where the frame was taken: the avoider keeps its points in the world frame
                dist = self.odo.dist
                tb = time.perf_counter()
                blobs = red_blobs(rgb)
                self.blob_ms.append((time.perf_counter() - tb) * 1e3)
                dets = lat = None
                if self.onboard is not None:
                    out = await asyncio.to_thread(self.onboard.process, rgb)
                    dets, lat = out["dets"], out["latency_ms"]
                    has_b, has_d = any(b["area"] >= 150 for b in blobs), any(d.colour_px.get("red", 0) >= 150 for d in dets)
                    self.agree["both" if has_b and has_d else "blob_only" if has_b else "onboard_only" if has_d else "neither"] += 1
                self.seq += 1; self.n_frames += 1
                self.latest = {"seq": self.seq, "rgb": rgb, "blobs": blobs, "dets": dets, "lat": lat, "t": time.monotonic() - self.t0,
                               "dist": dist, "yaw": yaw, "clear": clear}
            except asyncio.CancelledError:
                raise
            except Exception as exc:                    # noqa: BLE001 - one bad frame must not end the flight
                log.warning("frame grab failed: %s", exc)
                await asyncio.sleep(0.2)


async def run(cfg: Config, out_dir: str, instruction: str, vlm_mode: str, yaw_sign: float, alt_m: float,
              eval_goal: Optional[Dict], exec_cfg: ExecCfg, max_time_s: float = 240.0, allow_no_vlm: bool = False,
              sim=None, gt=None, vlm: Optional[VLMClient] = None, video_fps: float = 5.0, confirm: bool = False,
              parser_model: Optional[str] = None, parser_device: str = "cpu", parser_ask: Optional[Callable[[str], str]] = None,
              road_cue_fn: Optional[Callable] = None, road_period_s: float = 1.0,
              loc_fn: Optional[Callable] = None, loc_period_s: float = 0.5, loc_apply: bool = False,
              onboard: Optional[OnboardPerception] = None, ground_prompt: str = "generic", ground_crop: str = "half",
              target_exists: bool = True, reference_path_m: Optional[float] = None, enav: Optional[Dict] = None,
              avoid: Optional[AvoidCfg] = None, constraints: Optional[Dict] = None, sim_wait_s: float = 0.0) -> Dict:
    """enav = {"matcher": ClipMatcher-like (score(bgr, goal) -> dict), "cfg": EnavCfg}: fly the E-Nav-STYLE baseline instead of the hierarchical method
    (same parser, same turn/leg controller; CLIP matching + pilot rules replace YOLO + tracker + ground VLM). The VLM is not used (vlm_mode 'rule')."""
    t_wall0 = time.monotonic()
    os.makedirs(out_dir, exist_ok=True)
    # ---------------------------------------------------------------- 0. optional SEPARATE text model parses the instruction first
    plan: Optional[Plan] = None
    if parser_model or parser_ask is not None:
        print("parsing the instruction with a separate text model ...")
        tl = None
        try:
            if parser_ask is None and parser_model.startswith("gguf:"):          # llama.cpp runtime: "gguf:" (default file) or "gguf:REPO:FILE.gguf" / local path
                from .llamacpp_llm import LlamaCppLLM
                spec = parser_model[5:]
                if not spec:
                    repo, fn = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"
                elif os.path.isfile(spec):
                    repo, fn = spec, None
                else:
                    repo, fn = spec.split(":", 1)
                tl = LlamaCppLLM(repo, fn)
                parser_model = "llama.cpp:" + os.path.basename(fn or repo)
            elif parser_ask is None:
                from .text_llm import TextLLM
                tl = TextLLM(parser_model, parser_device)
            plan = decompose(instruction, parser_ask or tl.ask)
            plan.notes.append(f"parsed by the separate text model {parser_model or 'injected'}")
            print(f"plan source: {plan.source} (model {parser_model or 'injected'})")
        except Exception as e:                    # model missing / no download: fall back to the VLM as parser, then the rules
            plan = None
            print(f"WARNING: the separate parser model could not be used ({type(e).__name__}: {e}); falling back to the VLM parser")
        finally:
            if tl is not None:
                tl.free()
    # ---------------------------------------------------------------- 1. VLM up, instruction decomposed (on the ground)
    cfg.vlm.mode = vlm_mode
    own_vlm = vlm is None
    vlm = vlm or VLMClient(cfg.vlm)
    if own_vlm:
        vlm.start()
    real_vlm = False
    ask = None
    if vlm_mode != "rule":
        print("loading the VLM and warming it up (first run can take 1-2 minutes) ...")
        real_vlm = warm_up(vlm)
        if not real_vlm and not allow_no_vlm:
            vlm.stop()
            raise RuntimeError(f"the VLM did not start ({vlm.degraded_reason}); refusing to fly without the visual check. "
                               "Use --vlm rule (clearly labelled as no visual check) or fix the model.")
        ask = ask_text_blocking(vlm) if real_vlm else None
    if plan is None:
        plan = decompose(instruction, ask)
    if real_vlm and vlm.degraded_reason:                  # the model died or timed out while parsing: the 'rule' backend says YES to everything
        if not allow_no_vlm:
            if own_vlm:
                vlm.stop()
            raise RuntimeError(f"the VLM stopped working while parsing the instruction ({vlm.degraded_reason}); refusing to fly "
                               "without the visual check. Close other GPU programs (or start the simulator AFTER this step) and retry.")
        real_vlm = False
    attach_phrases(plan)                                  # the instruction's own wording per find sub-goal, for the ground-side check
    with open(os.path.join(out_dir, "plan.json"), "w") as f:
        json.dump({"instruction": instruction, "source": plan.source, "subgoals": plan.subgoals, "notes": plan.notes,
                   "raw_llm": plan.raw_llm, "readable": plan.describe()}, f, indent=2)
    print(f"instruction parsed by {plan.source}:"); [print("  -", s) for s in plan.describe()]
    ex = EnavExecutor(plan, exec_cfg, enav["cfg"]) if enav is not None else MissionExecutor(plan, exec_cfg, vlm_real=real_vlm)          # raises UnsupportedCondition for unknown objects
    if confirm:                                                       # a wrong plan costs a whole flight: let a human read it first
        if plan.source.startswith("rules("):
            print("WARNING: the language model's plan was not used (" + plan.source + "). Read the sub-goals above carefully.")
        ans = await asyncio.to_thread(input, "Is this what you meant? Press Enter to take off, or type n and Enter to cancel: ")
        if ans.strip().lower().startswith("n"):
            if own_vlm:
                vlm.stop()
            raise PlanError("cancelled by the operator after reading the parsed plan")

    # ---------------------------------------------------------------- 2. simulator, odometry, take-off
    if sim is None:
        from .groundtruth import GroundTruth
        from .sim_interface import SimInterface
        sim = connect_with_wait(lambda: SimInterface(cfg), sim_wait_s)
        gt = GroundTruth(sim, cfg.flight.ground_z_world)
        if not gt.wait(cfg.sim.pose_wait_s):
            raise RuntimeError("no actual_pose")
    odo = DeadReckoner(cfg.odom, cfg.seed, 0.0)
    sim.subscribe_gyro(odo.on_gyro)
    t0 = time.monotonic()
    ev_f = open(os.path.join(out_dir, "events.jsonl"), "w")
    n_written = 0
    writer: Optional[cv2.VideoWriter] = None
    avoider = Avoider(avoid or AvoidCfg(enabled=False))           # obstacle avoidance on the velocity command: identical for both methods
    perception = Perception(sim, odo, t0, onboard, avoid, height_fn=lambda: gt.altitude)
    clear_log_t = -1e9
    link = GroundLink(vlm, ground_prompt, ground_crop, log_path=os.path.join(out_dir, "ground_link.jsonl"))
    mission_s = 0.0
    target_alt = alt_m
    result: Dict = {}
    vid_dt, last_vid = 1.0 / video_fps, -1e9
    last_hud: Optional[np.ndarray] = None
    pending_look: Optional[asyncio.Task] = None          # E-Nav-style: a CLIP look running in a worker thread

    blobs_x: list = []

    def hud_frame(fr: Dict, blobs_x, now_s: float) -> np.ndarray:
        if enav is not None:
            txt = f"{ex.hud_text} | {getattr(enav['matcher'], 'backend', 'clip')} | looks {len(ex.looks)}"
        elif onboard is not None:
            st = onboard.stats()
            tot = (fr.get("lat") or {}).get("total")
            txt = f"{st['backend']} {st['model'] or ''} on {st['device']} | {0 if tot is None else tot:.0f} ms | {len(fr['dets'] or [])} vehicles | colour: HSV"
        else:
            txt = "red-blob recogniser (HSV + geometry), no detector"
        lv = link.last_verdict
        extra = {"dets": [d.to_dict() for d in (fr["dets"] or [])], "onboard": txt,
                 "ground": {"query": link.last_query, "verdict": None if lv is None else lv["yes"], "latency_s": None if lv is None else lv["latency_s"],
                            "crop": link.last_crop, "n": link.n_sent}}
        return draw(fr["rgb"], ex.status(), blobs_x, instruction, ex.events, plan.source, now_s, vlm.backend_name, extra)

    def hold_vd() -> float:
        return _clip(0.7 * ((gt.ground_z0 - (target_alt + getattr(ex, 'alt_delta', 0.0))) - gt.z), -2.0, 2.0)          # alt_delta: the E-Nav-style altitude-climb search

    try:
        await sim.takeoff()
        t_climb = time.monotonic()
        while abs(gt.altitude - target_alt) > cfg.flight.alt_tol_m and time.monotonic() - t_climb < cfg.flight.climb_timeout_s:
            await sim.velocity_nowait(0.0, 0.0, hold_vd(), 0.25)
            await asyncio.sleep(0.1)
        await sim.hover(); await asyncio.sleep(1.0)
        perception.start()
        t_mis = time.monotonic()
        t = lambda: time.monotonic() - t_mis                                      # noqa: E731
        _, _, yaw0 = odo.pose()
        ex.start(yaw0, odo.dist, t())
        last_tick, last_seq, last_road, last_loc = time.monotonic(), 0, -1e9, -1e9
        dist_off, n_fix_seen = 0.0, 0          # camera correction of the odometry distance (only used when loc_apply)
        gt_prev, gt_path_m, gt_closest_m = (gt.n, gt.e), 0.0, None      # scoring only: ground-truth path length and closest approach to the goal
        crash_ref = (odo.dist, gt_path_m)                               # scoring only: collision detector (odometry advances, ground truth does not)
        gt_trace, trace_t = [], -1e9                                    # scoring only: ground-truth position every ~2 s (shows where a crash happened)
        print("mission started: the executor now flies by what the camera sees")
        while not ex.finished:
            now = time.monotonic()
            dt, last_tick = now - last_tick, now
            if t() > max_time_s:
                ex._finish(t(), False, "mission_timeout"); break
            if real_vlm and vlm.degraded_reason:                 # never accept the rule backend's automatic YES during the flight
                ex.log(t(), "vlm_lost", why=vlm.degraded_reason)
                ex._finish(t(), False, "vlm_lost"); break
            n, e, yaw = odo.pose()
            gt_path_m += math.hypot(gt.n - gt_prev[0], gt.e - gt_prev[1]); gt_prev = (gt.n, gt.e)
            if odo.dist - crash_ref[0] >= COLLISION_WINDOW_M:
                if gt_path_m - crash_ref[1] < COLLISION_RATIO * (odo.dist - crash_ref[0]):
                    ex.log(t(), "collision", odo_m=round(odo.dist - crash_ref[0], 1), gt_m=round(gt_path_m - crash_ref[1], 1), true_n=round(gt.n, 2), true_e=round(gt.e, 2))
                    ex._finish(t(), False, "collision"); break
                crash_ref = (odo.dist, gt_path_m)
            if t() - trace_t >= 2.0:
                trace_t = t(); gt_trace.append([round(trace_t, 1), round(gt.n, 1), round(gt.e, 1), round(ex.route_dist, 1)])
            if eval_goal:
                dg = math.hypot(gt.n - eval_goal["n"], gt.e - eval_goal["e"]); gt_closest_m = dg if gt_closest_m is None else min(gt_closest_m, dg)
            fr = perception.latest
            if fr is not None and fr["seq"] != last_seq:
                last_seq = fr["seq"]
                blobs_x = [] if enav is not None else fr["blobs"]            # the E-Nav-style baseline does not use the red-blob finder
                if onboard is not None:                           # onboard AI: detections of the wanted object and colour feed the executor
                    gcur = ex.goals[ex.i] if 0 <= ex.i < len(ex.goals) else {}
                    blobs_x = to_blobs(fr["dets"], gcur.get("color", "red"), gcur.get("object", "car"))
                ex.on_frame(blobs_x, fr["dist"] + dist_off, t(), fr["yaw"])
                if road_cue_fn is not None and ex._phase == "follow" and now - last_road >= road_period_s:   # SHADOW mode: log only, never steers
                    last_road = now
                    try:
                        rc = road_cue_fn(fr["rgb"]) or {}
                        ex.log(t(), "road_cue", ok=bool(rc.get("ok")), offset_near=rc.get("offset_near"), gate_cos=rc.get("cos"),
                               true_n=round(gt.n, 2), true_e=round(gt.e, 2), odo_n=round(n, 2), odo_e=round(e, 2))
                    except Exception as exc:                                                     # noqa: BLE001 - a cue failure must not end the flight
                        log.warning("road cue failed: %s", exc); road_cue_fn = None
                if loc_fn is not None and ex._phase in ("follow", "find") and now - last_loc >= loc_period_s:     # SHADOW mode: log only
                    last_loc = now
                    try:
                        sp = (gt.spawn[0], gt.spawn[1])
                        lo = loc_fn(fr["rgb"], (n, e), sp) or {}
                        from .route_loc import along_route
                        n_fix_seen += 1 if lo.get("fix") else 0
                        searching = ex._phase == "follow" or (ex._phase == "find" and ex.tracker is not None and ex.tracker.state in ("searching", "seen"))
                        if loc_apply and searching and n_fix_seen >= 2 and lo.get("s_est") is not None and lo.get("s_odo") is not None:
                            tgt = max(-10.0, min(10.0, lo["s_est"] - lo["s_odo"]))               # frozen once the car is approached: the last metres stay odometry-only
                            dist_off = 0.6 * dist_off + 0.4 * tgt
                        ex.log(t(), "loc_cue", **lo, s_true=round(along_route((gt.n, gt.e), sp), 1), odo_n=round(n, 2), odo_e=round(e, 2),
                               true_n=round(gt.n, 2), true_e=round(gt.e, 2), dist_off=round(dist_off, 2))
                    except Exception as exc:                                                     # noqa: BLE001
                        log.warning("camera localisation failed: %s", exc); loc_fn = None
                q = ex.want_vlm(t())
                if q is not None and not link.busy:               # a meaningful candidate crosses the link to the ground-side VLM
                    msg = link.send(q, fr["rgb"], t())
                    ob = msg["observation"] or {}
                    ex.log(t(), "ground_query", phrase=q.get("phrase"), crop=msg["crop"], kb=round(msg["bytes"] / 1024.0, 1),
                           **{k: ob[k] for k in ("label", "conf", "colour", "side", "track_id") if k in ob})
                if now - last_vid >= vid_dt:
                    last_vid = now
                    last_hud = hud_frame(fr, blobs_x, t())
                    if writer is None:
                        h, w = last_hud.shape[:2]
                        writer = cv2.VideoWriter(os.path.join(out_dir, "mission.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
                    writer.write(last_hud)
            if enav is not None:                                       # step-and-look: the CLIP look runs off the control loop
                if pending_look is not None and pending_look.done():
                    try:
                        res = pending_look.result()
                    except Exception as exc:                            # noqa: BLE001 - a broken matcher must end the flight, not score zero forever
                        log.error("CLIP look failed: %s", exc); ex._finish(t(), False, "clip_error"); res = None
                    pending_look = None
                    if not ex.finished:
                        ex.on_scores(res, t(), yaw)
                elif pending_look is None and perception.latest is not None:
                    q = ex.want_look(t())
                    if q is not None:
                        pending_look = asyncio.create_task(asyncio.to_thread(enav["matcher"].score, perception.latest["rgb"], q))
            if link.busy:
                v = link.poll(t())
                if v is not None:
                    ex.on_vlm(v["yes"], v["backend"], t())
                    ex.log(t(), "ground_verdict", yes=v["yes"], latency_s=v["latency_s"])
            act = ex.command(yaw, odo.dist + dist_off, t())
            if act.kind == "forward":
                vn, ve = act.speed * math.cos(act.heading), act.speed * math.sin(act.heading)
            else:
                vn = ve = 0.0
            if avoider.cfg.enabled:
                pl = perception.latest
                clr = pl.get("clear") if pl is not None else None
                if clr is not None and t() - clear_log_t >= 2.0:
                    clear_log_t = t(); ex.log(t(), "clearance", **{k: (None if math.isinf(v) else round(v, 1)) for k, v in clr.items() if not k.startswith("_")})
                vn, ve, aev = avoider.update(vn, ve, yaw, clr, dt, pose=(n, e))
                if aev:
                    ex.log(t(), "avoid_" + aev, centre_m=None if clr is None or math.isinf(clr["centre"]) else round(clr["centre"], 1))
            yr = act.yaw_rate * yaw_sign if act.kind in ("turn", "forward", "hover") else 0.0
            if avoider.cfg.enabled and avoider.yaw_cmd is not None:               # the avoider turns the drone on the spot when boxed in
                yr = avoider.yaw_cmd * yaw_sign
            await sim.velocity_nowait(vn, ve, hold_vd(), 0.25, yaw_rate=yr)
            odo.update(vn, ve, dt)
            while n_written < len(ex.events):
                ev_f.write(json.dumps(ex.events[n_written], default=float) + "\n"); ev_f.flush(); n_written += 1
            await asyncio.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.monotonic() - now)))
        mission_s = t()
        await sim.hover(); await asyncio.sleep(1.5)
        fr = perception.latest
        if fr is not None:                                                       # last HUD frame, held for ~2 s in the video
            last_hud = hud_frame(fr, blobs_x, t())
            if writer is None:
                h, w = last_hud.shape[:2]
                writer = cv2.VideoWriter(os.path.join(out_dir, "mission.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
            for _ in range(int(2 * video_fps)):
                writer.write(last_hud)
    except (KeyboardInterrupt, asyncio.CancelledError):        # Ctrl+C / cancelled: still write the report (a crash flight is data)
        if not ex.finished:
            ex._finish(time.monotonic() - t_mis if "t_mis" in locals() else 0.0, False, "interrupted")
    finally:
        if pending_look is not None:
            pending_look.cancel()
        await perception.stop()
        while n_written < len(ex.events):
            ev_f.write(json.dumps(ex.events[n_written], default=float) + "\n"); n_written += 1
        ev_f.close()
        link.close()
        if writer is not None:
            writer.release()
        try:
            await sim.hover(); await sim.land(lambda: gt.altitude)
        except Exception as exc:                                                 # noqa: BLE001
            log.error("landing failed: %s", exc)
        fin = {"n": gt.n, "e": gt.e}
        on, oe, _ = odo.pose()
        if own_vlm:
            vlm.stop()
        try:
            sim.disconnect()
        except Exception:                                                        # noqa: BLE001
            pass

    # ---------------------------------------------------------------- 3. report
    ev = {"final_gt_n": round(fin["n"], 2), "final_gt_e": round(fin["e"], 2), "odometry_n": round(on, 2), "odometry_e": round(oe, 2),
          "spawn_gt": [round(gt.spawn[0], 2), round(gt.spawn[1], 2)]}
    gt_path_m += math.hypot(fin["n"] - gt_prev[0], fin["e"] - gt_prev[1])
    ev["path_length_m"] = round(gt_path_m, 1)
    ev["gt_trace_t_n_e_route"] = gt_trace
    if not target_exists:
        ev["target_exists"] = False                              # negative-search scenario: scored as correct rejection, not as success
    if reference_path_m:
        ev["reference_path_m"] = float(reference_path_m)          # length of the instructed route, the SPL reference when the route is not a straight line
    if eval_goal:
        d = math.hypot(fin["n"] - eval_goal["n"], fin["e"] - eval_goal["e"])
        ev["closest_approach_m"] = round(min(gt_closest_m if gt_closest_m is not None else d, d), 1)
        ev.update(goal_n=eval_goal["n"], goal_e=eval_goal["e"], radius_m=eval_goal["radius_m"], distance_to_goal_m=round(d, 1),
                  reached_goal=bool(ex.success and d <= eval_goal["radius_m"]))
    result = {"instruction": instruction, "plan_source": plan.source, "parser_model": (parser_model if plan.source == "llm" and any("separate text model" in n for n in plan.notes) else "vlm-backbone" if plan.source == "llm" else None), "plan": plan.describe(),
              "mission_verified_by_evidence": ex.success, "failure": ex.failure, "evidence": ex.evidence,
              "vlm": {"mode": vlm_mode, "real": real_vlm, "backend": vlm.backend_name, "degraded_reason": vlm.degraded_reason,
                      "latency": vlm.latency_stats(), "answers": ex.all_answers},
              "perception": ({"mode": "enav-clip", "backend": getattr(enav["matcher"], "backend", "clip"), "latency_ms": {"total": _q(getattr(enav["matcher"], "latency_ms", []))},
                              "red_blob_ms": _q(perception.blob_ms), "enav": ex.summary()} if enav is not None else
                             {"mode": "onboard-ai" if onboard is not None else "redblob", **(onboard.stats() if onboard is not None else {}),
                             "red_blob_ms": _q(perception.blob_ms), "agreement_red_blob_vs_onboard": perception.agree if onboard is not None else None}),
              "ground_link": {**link.stats(mission_s), "withheld_by_gate": ex.n_gated, "mission_s": round(mission_s, 1), "log": "ground_link.jsonl"},
              "recovery": getattr(ex, "rec_stats", None), "avoidance": avoider.stats(), "constraints": constraints or {},
              "evaluation_ground_truth": ev, "frames_processed": perception.n_frames,
              "frame_rate_hz": round(perception.n_frames / max(time.monotonic() - t0, 1e-6), 2),
              "duration_s": round(time.monotonic() - t_wall0, 1), "road_cue": ({"mode": "shadow", "samples": sum(1 for x in ex.events if x["kind"] == "road_cue")} if road_cue_fn is not None else None),
              "camera_localisation": ({"mode": "applied" if loc_apply else "shadow", "final_dist_offset_m": round(dist_off, 2), "samples": sum(1 for x in ex.events if x["kind"] == "loc_cue"),
                                       "fixes": sum(1 for x in ex.events if x["kind"] == "loc_cue" and x.get("fix"))} if loc_fn is not None else None),
              "events": ex.events, "out_dir": out_dir}
    with open(os.path.join(out_dir, "mission_report.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    return result
