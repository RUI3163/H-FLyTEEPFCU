# H-Fly: Vision-Language Navigation for GPS-Denied UAVs

H-Fly flies a drone in Project AirSim from one natural-language instruction, without GPS and without a map, for example:

> Take off and turn right onto the road. Follow it for about 106 metres, then turn left. Follow it for about 88 metres. Climb 5 metres. You will pass a red car on your right. Further on, there is a red car parked beside the road on your left. Stop next to it.

- **Parser** (before take-off): Qwen2.5-1.5B-Instruct turns the instruction into JSON sub-goals; a validator checks every plan.
- **Onboard part**: YOLO11n detector + HSV colour check + IoU tracker + candidate gate, and an executor that flies the turns and road legs by dead reckoning.
- **Ground station**: Qwen3-VL-2B-Instruct answers YES/NO on crops of candidate landmarks and targets.
- **Avoider**: depth-based corridor search, shared by both methods.
- **Baseline (E-Nav-style)**: our re-implementation of CLIP landmark matching (zero-shot OpenCLIP ViT-B/32, fly 3 m then look). It replaces the detector and the verifier and shares everything else. It is not the published E-Nav system.

The full description, the results and their limits are in the project report, published separately.

## Repository layout

| Path | Content |
|---|---|
| `fly_mission.py` | Flies one mission (one method, one scenario). |
| `vlnav/` | All method code: parser (`instruction.py`, `parser.py`), onboard perception (`onboard.py`, `redcar.py`), verifier (`vlm_worker.py`, `ground_link.py`), executor (`mission_exec.py`), avoider (`avoid.py`), odometry (`odometry.py`), baseline (`enav_style.py`), simulator adapter (`sim_interface.py`). |
| `tools/` | Batch runner (`t_batch_compare.py`), wording check (`parse_check.py`), scoring and analysis tools, red-car map tools. |
| `tests/` | Unit tests (`pytest`), no simulator needed. |
| `sim_config/` | Drone and camera configuration loaded at start-up. |
| `scenario_<route>_W<1-3>.yaml` | The 27 instructions as flown (9 routes x 3 wordings). `scenario_<route>.yaml` are the 9 base routes; `scenario_M3R_W*.yaml` the corrected M3 wording (not flown). |
| `run_wave.bat`, `run_second.bat` | Run the flight batches of the report: the 540 flights, and the second set. |

The scenario files stay in the repository root because the tools and tests look for them there.

## Installation (Windows, tested on a laptop with a 4 GB GPU)

1. Install the Project AirSim Neighborhood binary (`AirSimNH.exe`).
2. Create the environment (Python 3.11):
   ```
   conda create -n uavloc python=3.11
   conda activate uavloc
   pip install -r requirements.txt
   ```
3. Install the Project AirSim client (not classic AirSim):
   ```
   git clone https://github.com/iamaisim/ProjectAirSim
   pip install -e ProjectAirSim/client/python/projectairsim
   ```
The YOLO11n weights, the Qwen models and the OpenCLIP model are downloaded on first use.

## Running

Start the simulator first and wait until the scene has loaded:
```
start AirSimNH.exe -windowed -ResX=640 -ResY=360 -NoVSync -nosound
```

**One flight** (H-Fly, then the baseline):
```
python fly_mission.py --scenario scenario_E1_W1.yaml --perception yolo --vlm-warmup-s 600 --yes --max-time 900 --odom-noise 0 --window open
python fly_mission.py --scenario scenario_E1_W1.yaml --perception enav --clip-device cuda --yes --max-time 900 --odom-noise 0 --window open
```
Each flight writes a folder `runs/mission_<date>_<time>/` with `mission_report.json` (result, scored with the simulator's true position) and `events.jsonl` (event log).

**Batches as in the report**:
```
run_wave.bat             all 540 flights (9 routes x 3 wordings x 2 methods x 10 flights)
run_wave.bat W2          one wording only (180 flights)
run_second.bat           the second set: E2 and H3, search starting at the last turn (120 flights)
```
Batches write `batch_comparison_<tag>.json/.md` to the repository root and are safe to restart.

**Check a new wording before flying it**:
```
python tools\parse_check.py scenario_M3R_W1.yaml scenario_M3R_W2.yaml scenario_M3R_W3.yaml
```

**Tests**: `python -m pytest -q --continue-on-collection-errors`
On the handover version, 301 tests pass. Eleven are out of date with the final code and fail: `tests/test_m4.py` and `tests/test_runtime_smoke.py` (import a removed `Heartbeat` class), four cases of `tests/test_scenarios.py` that look for the renamed routes `routeA` and `N1`, two other cases of `tests/test_scenarios.py`, one case of `tests/test_hover_vlm.py` and two cases of `tests/test_batch_safe.py`. They test earlier versions of the code and do not affect the flights.

## Results (Neighborhood scene)

| | H-Fly | E-Nav-style |
|---|---|---|
| First set, 540 flights: success (stop within 8 m) | 136 / 270 | 91 / 270 |
| Second set, E2 (search from the last turn) | 30 / 30 | 3 / 30 |
| Second set, H3 | 0 / 30 | 0 / 30 |

Per route, per wording and per outcome: see the report. Repeated flights of one method on one route are nearly identical, so the 95% intervals understate the uncertainty.

## Using another scene

The code does not depend on the Neighborhood map; only the scenario files do. For a new scene:
1. Start the other Project AirSim binary (`sim_config/` is the same for every map).
2. Write a scenario file like `scenario_E1_W1.yaml`: `name`, `instruction`, `altitude_m`, and `eval_goal` (n, e and radius of the goal, used only for scoring).
3. Check it with `tools\parse_check.py`, then fly it with `fly_mission.py` or a batch.

The executor only accepts red cars as landmark and target (`vlnav/redcar.py`); other object types or colours need changes there.

## Known limitations

See Section 6.5 of the project report. In short: one simulated scene, red cars only, no drone hardware, a self-implemented baseline, and nearly identical repeated flights. On the last leg the search starts at min(50 m, 0.6 x the stated distance) unless `--open-fast-m 0` is given, which made both methods miss the landmark on E2 in the first set.
