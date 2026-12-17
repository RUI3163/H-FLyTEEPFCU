"""Live demo:  python fly_mission.py --vlm qwen        (simulator running, Neighborhood scene, same start as the exploration flights)
  --vlm rule   no VLM at all: the parser uses the rules and the visual confirmation is NOT performed (clearly reported)
  --instruction "..."  overrides the scenario text.   Output: runs/mission_<ts>/ (mission.mp4, events.jsonl, mission_report.json,
                                                      ground_link.jsonl = every message between the UAV and the ground-side VLM)
  --perception yolo      (default) onboard lightweight AI: YOLO nano + HSV colour + tracker; only meaningful candidates are sent to the
                         ground-side VLM, asked the sub-goal's own wording on a crop around the detection
  --perception redblob   the previous method (red-blob recogniser; VLM asked a generic question on the left/right image half)
  --perception enav      the E-Nav-STYLE baseline (our re-implementation of the paper's core ideas, NOT the published system): CLIP zero-shot
                         matching of the left/right halves at several scales, step-and-look control, pilot rules, altitude-climb search.
                         Same parser and same turn/leg controller as our method; no YOLO and no ground-side VLM (--vlm is ignored)"""
import argparse, asyncio, json, logging, os, sys
from datetime import datetime

import yaml

from vlnav.config import Config
from vlnav.instruction import PlanError
from vlnav.mission_exec import ExecCfg, UnsupportedCondition
from vlnav.mission_flight import run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="scenario_routeA.yaml")
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--vlm", choices=["qwen", "rule"], default="qwen")
    ap.add_argument("--yaw-sign", type=float, default=1.0, help="-1 if a positive yaw rate turns the drone LEFT")
    ap.add_argument("--alt", type=float, default=None, help="cruise altitude, m (default: the scenario's altitude_m = 5; the instruction's \"Climb 5 metres.\" gives the 10 m search altitude)")
    ap.add_argument("--final-approach", type=float, default=None, help="metres flown after the stop cue (default 12)")
    ap.add_argument("--max-time", type=float, default=None, help="seconds; default = the scenario's max_time_s, else 240")
    ap.add_argument("--parser-model", default="Qwen/Qwen2.5-1.5B-Instruct", help="separate text LLM that parses the instruction (default Qwen/Qwen2.5-1.5B-Instruct; runs before the VLM, then is freed). 'none' = let the VLM backbone parse")
    ap.add_argument("--parser-runtime", choices=["hf", "llamacpp"], default="hf",
                    help="llamacpp = Qwen2.5-1.5B Q4_K_M GGUF through llama.cpp (about 5x faster on the CPU than hf); needs pip install llama-cpp-python huggingface_hub")
    ap.add_argument("--parser-device", choices=["cpu", "cuda", "auto"], default="cpu")
    ap.add_argument("--road-gate", default=None, help="road_gate.npz: log the DINOv2 road-centre cue during the follow phase (SHADOW mode: logs only, never steers)")
    ap.add_argument("--route-map", default=None, help="route_map.npz: camera-based localisation along the road, logged during follow/find (SHADOW mode: logs only, never changes the flight)")
    ap.add_argument("--route-map-mode", choices=["shadow", "apply"], default="shadow",
                    help="apply = the camera-corrected distance along the road replaces the odometry distance for the search window (frozen once the target car is approached)")
    ap.add_argument("--perception", choices=["yolo", "redblob", "enav"], default="yolo", help="onboard perception front-end (default yolo); enav = the E-Nav-style CLIP baseline")
    ap.add_argument("--yolo-model", default="yolo11n.pt", help="Ultralytics weights; a nano model. yolov8n.pt also works. Downloaded on first use")
    ap.add_argument("--yolo-device", default="cpu", help="cpu (default: the GPU is shared by the simulator and the VLM) | cuda | 0")
    ap.add_argument("--yolo-imgsz", type=int, default=640)
    ap.add_argument("--yolo-conf", type=float, default=0.25, help="detector confidence floor")
    ap.add_argument("--ground-prompt", choices=["semantic", "generic"], default=None, help="semantic = the sub-goal's wording + the onboard observation (default with yolo); generic = the old fixed question (default with redblob)")
    ap.add_argument("--ground-crop", choices=["box", "half"], default=None, help="box = crop around the detection (default with yolo); half = left/right image half (default with redblob)")
    ap.add_argument("--lost-m", type=float, default=None, help="metres flown without the target before it counts as passed (default 2.5 with yolo, 0 = frame count only with redblob)")
    ap.add_argument("--clip-device", default="cpu", help="E-Nav-style baseline: device of the CLIP model (cpu default: the GPU is shared by the simulator)")
    ap.add_argument("--enav-thr", type=float, default=None, help="E-Nav-style baseline: CLIP probability a look must reach (default 0.50, uncalibrated)")
    ap.add_argument("--enav-keep-thr", type=float, default=None, help="E-Nav-style baseline: below this the target counts as out of view (default 0.25)")
    ap.add_argument("--enav-step", type=float, default=None, help="E-Nav-style baseline: forward step between two looks, m (default 3)")
    ap.add_argument("--sim-wait-s", type=float, default=0.0,
                    help="after the VLM is warm, wait up to N seconds for the simulator to come up (start the flight command FIRST, launch the simulator when it says waiting; "
                         "on a small GPU the VLM warm-up times out while the simulator renders)")
    ap.add_argument("--avoid-memory-s", type=float, default=0.0,
                    help="keep obstacle points seen in the last N seconds after they leave the camera view (default 0 = off; 8 stopped the drone in foliage at 5 m)")
    ap.add_argument("--avoid", choices=["auto", "on", "off"], default="auto",
                    help="obstacle avoidance from the forward depth image, identical for both methods. auto = on when the instruction says to keep clear of obstacles (default); off = ablation")
    ap.add_argument("--no-open-last-leg", action="store_true", help="H-Fly: keep the closed search window [0.6, 1.3] x the last leg's distance (ablation)")
    ap.add_argument("--window", choices=["open", "closed"], default="open", help="last-leg search limit, IDENTICAL for both methods: open = [fast, 400 m]; closed = [0.6, 1.3] x the stated distance")
    ap.add_argument("--open-fast-m", type=float, default=None, help="open last leg: metres cruised blind before the search starts, IDENTICAL for both methods (default 50 = min(50, 0.6 x stated distance); 0 = the search starts right after the last turn). Used only by the second flight set (run_wave2.bat)")
    ap.add_argument("--seed", type=int, default=0, help="odometry noise seed of this flight (the batch passes the flight index; same index for both methods)")
    ap.add_argument("--odom-noise", type=float, default=0.0, help="multiplies the injected odometry noise. DEFAULT 0 = no injected noise (professor's feedback, Week 15); 1 = the Week 12-14 setting (1.5 %% speed scale, 1 deg heading bias, as sigma)")
    ap.add_argument("--search-climb", type=float, default=None, help="H-Fly: metres to climb on the open last leg (default 5; 0 = stay at cruise altitude)")
    ap.add_argument("--no-recovery", action="store_true", help="hierarchical method: give up at the end of the search window instead of the two recovery actions (ablation)")
    ap.add_argument("--recovery-creep", type=float, default=None, help="recovery creep distance, m (default 5)")
    ap.add_argument("--recovery-scan", type=float, default=None, help="recovery scan angle +/- degrees (default 35)")
    ap.add_argument("--recovery-actions", type=int, default=None, help="recovery actions per sub-goal, alternating creep and scan (default 4)")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation of the parsed plan before take-off")
    ap.add_argument("--allow-no-vlm", action="store_true", help="fly even if the model failed to load (NOT a visual check)")
    ap.add_argument("--sim-config-path", default=None)
    ap.add_argument("--model-id", default=None, help="e.g. HuggingFaceTB/SmolVLM-500M-Instruct (lighter; gate it with t_condition first)")
    ap.add_argument("--no-4bit", action="store_true", help="load the model in fp16 (use for the small models)")
    ap.add_argument("--vlm-warmup-s", type=float, default=None,
                    help="how long the FIRST VLM request (CUDA warm-up) may take before the run is refused (default 120; raise it on a small, busy GPU)")
    a = ap.parse_args()
    sc = yaml.safe_load(open(a.scenario, encoding="utf-8"))
    text = " ".join((a.instruction or sc["instruction"]).split())
    cfg = Config()
    cfg.seed = a.seed
    cfg.odom.scale_sigma *= a.odom_noise; cfg.odom.heading_bias_sigma_deg *= a.odom_noise
    if a.sim_config_path: cfg.sim.sim_config_path = a.sim_config_path
    if a.model_id: cfg.vlm.model_id = a.model_id
    if a.no_4bit: cfg.vlm.load_4bit = False
    if a.vlm_warmup_s: cfg.vlm.first_request_timeout_s = a.vlm_warmup_s
    ex = ExecCfg()
    if a.final_approach is not None: ex.final_approach_m = a.final_approach
    if a.no_recovery: ex.recovery = False
    if a.no_open_last_leg or a.window == "closed": ex.open_last_leg = False
    if a.search_climb is not None: ex.search_climb_m = a.search_climb
    if a.open_fast_m is not None: ex.open_leg_fast_m = a.open_fast_m
    if a.recovery_creep is not None: ex.recovery_creep_m = a.recovery_creep
    if a.recovery_scan is not None: ex.recovery_scan_deg = a.recovery_scan
    if a.recovery_actions is not None: ex.recovery_max_actions = a.recovery_actions
    ex.lost_m = a.lost_m if a.lost_m is not None else (2.5 if a.perception == "yolo" else 0.0)
    out = os.path.join(cfg.runs_dir, f"mission_{datetime.now():%Y%m%d_%H%M%S}"); os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.FileHandler(os.path.join(out, "mission.log")), logging.StreamHandler(sys.stdout)])
    road_fn = None
    if a.road_gate:
        try:
            from vlnav.features import Embedder
            from vlnav.road import RoadGate, patch_road_center
            _gate, _emb = RoadGate.load(a.road_gate), Embedder(cfg.features)

            def road_fn(rgb):
                grid = _emb.patch_grid([rgb])[0]
                r = patch_road_center(grid, _gate)
                return {"ok": r is not None, "cos": round(_gate.cos(grid), 3), "offset_near": None if r is None else r["offset_near"]}
        except Exception as exc:
            print(f"WARNING: the road cue could not be loaded ({type(exc).__name__}: {exc}); flying without it"); road_fn = None
    loc_fn = None
    if a.route_map:
        try:
            from vlnav.features import Embedder
            from vlnav.route_loc import RouteLocalizer, RouteMap
            _rmap, _lemb, _rl = RouteMap.load(a.route_map), Embedder(cfg.features), []

            def loc_fn(rgb, odo_rel, spawn):
                if not _rl:
                    _rl.append(RouteLocalizer(_rmap, spawn))              # start = the known P0 of the scenario; odometry is relative to it
                return _rl[0].step(_lemb.embed([rgb])[0], odo_rel)
        except Exception as exc:
            print(f"WARNING: camera localisation could not be loaded ({type(exc).__name__}: {exc}); flying without it"); loc_fn = None
    onboard = None
    if a.perception == "yolo":
        try:
            from vlnav.onboard import OnboardPerception, VEHICLE_LABELS, YoloBackend
            labels = sorted({l for v in VEHICLE_LABELS.values() for l in v})
            print(f"loading the onboard detector {a.yolo_model} on {a.yolo_device} (first run downloads the weights) ...")
            onboard = OnboardPerception(YoloBackend(a.yolo_model, a.yolo_imgsz, a.yolo_conf, a.yolo_device, labels), min_conf=a.yolo_conf)
        except Exception as exc:
            print(f"ERROR: the onboard detector could not be started ({type(exc).__name__}: {exc}).\n"
                  "       pip install ultralytics   (or fly the previous method with --perception redblob)"); return 1
    enav = None
    vlm_mode, max_time = a.vlm, a.max_time or float(sc.get("max_time_s", 240.0))
    if a.perception == "enav":
        try:
            from vlnav.enav_style import ClipMatcher, EnavCfg
            ncfg = EnavCfg()
            if a.enav_thr is not None: ncfg.thr = a.enav_thr
            if a.enav_keep_thr is not None: ncfg.keep_thr = a.enav_keep_thr
            if a.enav_step is not None: ncfg.step_m = a.enav_step
            print(f"loading the CLIP matcher on {a.clip_device} (first run downloads the weights) ...")
            enav = {"matcher": ClipMatcher(ncfg, a.clip_device), "cfg": ncfg}
        except Exception as exc:
            print(f"ERROR: the CLIP matcher could not be started ({type(exc).__name__}: {exc}).\n       pip install open_clip_torch"); return 1
        vlm_mode = "rule"                                     # no ground-side VLM in this baseline
        if not a.max_time:
            max_time *= 1.5                                   # step-and-look (hover + CLIP at every 3 m) is slower by design; success is not judged on time
    from vlnav.avoid import AvoidCfg
    from vlnav.instruction import parse_constraints
    constraints = parse_constraints(text)
    avoid_cfg = AvoidCfg(enabled=(a.avoid == "on") or (a.avoid == "auto" and constraints["avoid_obstacles"]), mem_ttl_s=a.avoid_memory_s)
    print(f"obstacle avoidance: {'ON' if avoid_cfg.enabled else 'off'} (constraint in the instruction: {constraints['avoid_obstacles']}, --avoid {a.avoid}) | recovery: {'ON' if ex.recovery else 'off'}")
    g_prompt = a.ground_prompt or ("semantic" if onboard else "generic")
    g_crop = a.ground_crop or ("box" if onboard else "half")
    print(f"perception: {a.perception} | ground check: prompt={g_prompt}, crop={g_crop}")
    try:
        res = asyncio.run(run(cfg, out, text, vlm_mode, a.yaw_sign, a.alt or sc.get("altitude_m", 5.0), sc.get("eval_goal"), ex,
                              max_time, a.allow_no_vlm, confirm=not a.yes, parser_model=None if a.parser_model.lower() == "none" else ("gguf:" if a.parser_runtime == "llamacpp" and a.parser_model.startswith("Qwen/Qwen2.5-1.5B-Instruct") else a.parser_model), parser_device=a.parser_device, road_cue_fn=road_fn, loc_fn=loc_fn, loc_apply=(a.route_map_mode == "apply"), onboard=onboard, ground_prompt=g_prompt, ground_crop=g_crop,
                              target_exists=sc.get("target_exists", True) is not False, reference_path_m=sc.get("reference_path_m"), enav=enav,
                              avoid=avoid_cfg, constraints=constraints, sim_wait_s=a.sim_wait_s))
    except (PlanError, UnsupportedCondition) as exc:
        print(f"INSTRUCTION NOT EXECUTABLE: {exc}")
        try:                                                  # a refusal is a RESULT of the unclear-prompt test: leave a record the batch can read
            with open(os.path.join(out, "refusal.json"), "w", encoding="utf-8") as f:
                json.dump({"refused": True, "perception": a.perception, "scenario": a.scenario, "instruction": text, "reason": str(exc)}, f, indent=2)
        except Exception:                                     # noqa: BLE001
            pass
        return 2
    except Exception as exc:
        logging.getLogger("mission").exception("MISSION FAILED: %s", exc); return 1
    print(json.dumps({k: res[k] for k in ("plan_source", "parser_model", "mission_verified_by_evidence", "failure", "evidence", "evaluation_ground_truth",
                                          "vlm", "perception", "ground_link", "frame_rate_hz", "duration_s")}, indent=2, default=float))
    print("video:", os.path.join(out, "mission.mp4")); return 0


if __name__ == "__main__":
    sys.exit(main())
