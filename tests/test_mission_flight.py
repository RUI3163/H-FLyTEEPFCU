"""End-to-end mission loop against a FAKE simulator (pinhole-rendered red cars, kinematic drone) and the fake 'test' VLM."""
import asyncio, json, math, os, sys, time
import cv2
import numpy as np
from vlnav.config import Config
from vlnav.mission_exec import ExecCfg
from vlnav.mission_flight import run
from vlnav.vlm_worker import VLMClient, VLMCfg

MAIN = ("Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard "
        "on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")
CARS = [(-3.0, -127.5), (3.5, -127.5)]            # (north, east) of the left car and the target car
CARS_OFFSET = [(-4.3, -127.5), (6.0, -127.5)]     # the real layout; the drone flies 5 m south of the road centre line


class FakeGT:
    def __init__(self, n0=1.5):
        self.n, self.e, self.z, self.yaw, self.ground_z0 = n0, 8.0, 0.0, 0.0, 0.0
        self.spawn = (n0, 8.0, 0.0)

    @property
    def altitude(self):
        return self.ground_z0 - self.z


class FakeSim:
    def __init__(self, gt, cars=None, on_frame=None):
        self.gt, self.gyro, self._t, self.cars, self.on_frame, self.n_frames = gt, None, None, cars or CARS, on_frame, 0

    async def takeoff(self):
        self.gt.z = -10.0

    async def hover(self):
        pass

    async def land(self, fn=None, handoff_m=3.0):
        pass

    def disconnect(self):
        pass

    def subscribe_gyro(self, cb):
        self.gyro = cb

    async def velocity_nowait(self, vn, ve, vd, duration, yaw_rate=0.0):
        now = time.monotonic(); dt = 0.0 if self._t is None else min(now - self._t, 0.2); self._t = now
        g = self.gt
        g.n += vn * dt; g.e += ve * dt; g.yaw += yaw_rate * dt
        if self.gyro:
            self.gyro(yaw_rate, now)

    def get_frame(self, want_depth=True):
        time.sleep(0.01)
        self.n_frames += 1
        if self.on_frame:
            self.on_frame(self.n_frames)
        g = self.gt
        img = np.full((480, 640, 3), (180, 160, 120), np.uint8)
        for cn, ce in self.cars:
            dn, de = cn - g.n, ce - g.e
            fwd = dn * math.cos(g.yaw) + de * math.sin(g.yaw)
            right = -dn * math.sin(g.yaw) + de * math.cos(g.yaw)
            if fwd < 3.0:
                continue
            u, v = 320 + 320 * right / fwd, 240 + 320 * g.altitude / fwd
            w, h = 320 * 1.8 / fwd, 320 * 1.4 / fwd
            x0, y0, x1, y1 = int(u - w / 2), int(v - h / 2), int(u + w / 2), int(v + h / 2)
            if y0 < 480 and y1 > 0:
                cv2.rectangle(img, (x0, y0), (x1, min(y1, 479)), (30, 30, 200), -1)       # BGR red
        return img, None


def test_whole_mission_on_fake_sim(tmp_path):
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    goal = {"n": 3.5, "e": -127.5, "radius_m": 8.0}
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, goal, ex_cfg, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm))
    finally:
        vlm.stop()
    assert res["mission_verified_by_evidence"], (res["failure"], res["events"][-4:])
    kinds = [e["kind"] for e in res["events"]]
    assert kinds.index("turn_done") < kinds.index("follow_done") < kinds.index("mission_end")
    assert [e["role"] for e in res["events"] if e["kind"] == "condition_confirmed"] == ["landmark", "target"]
    assert res["evaluation_ground_truth"]["reached_goal"], res["evaluation_ground_truth"]
    for f in ("plan.json", "events.jsonl", "mission.mp4", "mission_report.json"):
        assert os.path.getsize(os.path.join(str(tmp_path), f)) > 0


def test_mission_when_the_drone_flies_off_the_road_centre(tmp_path):
    """Regression for the first live flight: lateral offset made the left car look 'right' and the target leave the zone."""
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(n0=-1.4); sim = FakeSim(gt, CARS_OFFSET)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    goal = {"n": 6.0, "e": -127.5, "radius_m": 10.0}      # the fake drone drifts ~2 m sideways while turning
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, goal, ex_cfg, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm))
    finally:
        vlm.stop()
    assert res["mission_verified_by_evidence"], (res["failure"], [e for e in res["events"] if e["kind"] != "vlm_answer"][-6:])
    assert res["evaluation_ground_truth"]["reached_goal"], res["evaluation_ground_truth"]
    g = res["evaluation_ground_truth"]
    assert abs(g["final_gt_n"] - g["goal_n"]) < 4.5, g        # visual steering closes the sideways gap (without it: ~5.5 m in this layout)


def test_mission_stops_when_the_vlm_dies_in_flight(tmp_path):
    """The degraded VLM backend answers YES to everything: the flight must stop instead of accepting it."""
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    sim = FakeSim(gt, on_frame=lambda n: setattr(vlm, "degraded_reason", "request timed out") if n == 60 else None)
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, None, ex_cfg, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm))
    finally:
        vlm.stop()
    assert not res["mission_verified_by_evidence"] and res["failure"] == "vlm_lost"


def test_separate_parser_model_is_used_before_the_vlm(tmp_path):
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    good = json.dumps({"subgoals": [{"action": "takeoff"}, {"action": "turn", "direction": "left"}, {"action": "follow_road", "distance_m": 120},
                                    {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
                                    {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]})
    seen = []
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, None, ex_cfg, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                              parser_ask=lambda prompt: seen.append(prompt) or good))
    finally:
        vlm.stop()
    assert seen and res["plan_source"] == "llm" and res["mission_verified_by_evidence"]


GOOD_JSON = json.dumps({"subgoals": [{"action": "takeoff"}, {"action": "turn", "direction": "left"}, {"action": "follow_road", "distance_m": 120},
    {"action": "find", "role": "landmark", "color": "red", "object": "car", "side": "left"},
    {"action": "find", "role": "target", "color": "red", "object": "car", "side": "right"}, {"action": "stop"}]})


def test_llamacpp_parser_runtime_is_selected_by_gguf_prefix(tmp_path, monkeypatch):
    import types
    created = []

    class FakeLlama:
        def __init__(self, repo, fn=None, *a, **k):
            created.append((repo, fn))
        def ask(self, prompt):
            return GOOD_JSON
        def free(self):
            created.append("freed")
    fake = types.ModuleType("vlnav.llamacpp_llm"); fake.LlamaCppLLM = FakeLlama
    monkeypatch.setitem(sys.modules, "vlnav.llamacpp_llm", fake)
    cfg = Config(); cfg.seed = 1
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, None, ex_cfg, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                              parser_model="gguf:"))
    finally:
        vlm.stop()
    assert created[0] == ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf") and created[-1] == "freed"
    assert res["plan_source"] == "llm" and res["parser_model"] == "llama.cpp:qwen2.5-1.5b-instruct-q4_k_m.gguf"


def test_road_cue_shadow_mode_logs_but_never_changes_the_flight(tmp_path):
    cfg = Config(); cfg.seed = 1
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    goal = {"n": 3.5, "e": -127.5, "radius_m": 8.0}
    out = {}
    for name, fn in (("with", lambda rgb: {"ok": True, "cos": 0.9, "offset_near": 0.06}), ("without", None)):
        gt = FakeGT(); sim = FakeSim(gt)
        vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
        try:
            out[name] = asyncio.run(run(cfg, str(tmp_path / name), MAIN, "test", 1.0, 10.0, goal, ex_cfg, max_time_s=60.0, sim=sim, gt=gt,
                                        vlm=vlm, road_cue_fn=fn, road_period_s=0.05))
        finally:
            vlm.stop()
    cues = [e for e in out["with"]["events"] if e["kind"] == "road_cue"]
    assert len(cues) >= 3 and all(e["offset_near"] == 0.06 and e["gate_cos"] == 0.9 and "true_n" in e for e in cues)
    assert out["with"]["road_cue"]["mode"] == "shadow" and out["without"]["road_cue"] is None
    assert out["with"]["mission_verified_by_evidence"] and out["without"]["mission_verified_by_evidence"]
    d = [out[k]["evaluation_ground_truth"]["distance_to_goal_m"] for k in ("with", "without")]
    assert abs(d[0] - d[1]) < 1.0, d                                          # same flight within timing jitter: the cue does not steer


def test_camera_localisation_shadow_mode_logs_the_corrected_distance(tmp_path):
    cfg = Config(); cfg.seed = 1
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    goal = {"n": 3.5, "e": -127.5, "radius_m": 8.0}
    calls = []

    def loc(rgb, odo_rel, spawn):
        calls.append((odo_rel, spawn))
        return {"fix": True, "reason": "fix", "s_odo": 1.0, "s_est": 0.9, "s_fix": 0.9, "sigma_m": 2.0, "lost": False}
    gt = FakeGT(); sim = FakeSim(gt)
    vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
    try:
        res = asyncio.run(run(cfg, str(tmp_path), MAIN, "test", 1.0, 10.0, goal, ex_cfg, max_time_s=60.0, sim=sim, gt=gt, vlm=vlm,
                              loc_fn=loc, loc_period_s=0.05))
    finally:
        vlm.stop()
    cues = [e for e in res["events"] if e["kind"] == "loc_cue"]
    assert len(cues) >= 3 and all("s_true" in c and c["s_est"] == 0.9 for c in cues)
    assert res["camera_localisation"]["mode"] == "shadow" and res["camera_localisation"]["fixes"] == len(cues)
    assert res["mission_verified_by_evidence"] and calls


def test_camera_localisation_apply_mode_shifts_the_distance_used_by_the_executor(tmp_path):
    cfg = Config(); cfg.seed = 1
    ex_cfg = ExecCfg(cruise_mps=25.0, search_mps=8.0, approach_mps=6.0, final_mps=8.0, turn_rate_rps=1.5, vlm_period_s=0.05, open_last_leg=False)
    goal = {"n": 3.5, "e": -127.5, "radius_m": 8.0}

    def loc(rgb, odo_rel, spawn):                       # the camera says the UAV is 3 m behind what the odometry claims
        so = -odo_rel[1]
        return {"fix": True, "reason": "fix", "s_odo": so, "s_est": so - 3.0, "s_fix": so - 3.0, "sigma_m": 2.0, "lost": False}
    res = {}
    for name, apply in (("shadow", False), ("apply", True)):
        gt = FakeGT(); sim = FakeSim(gt)
        vlm = VLMClient(VLMCfg(mode="test")); vlm.start()
        try:
            res[name] = asyncio.run(run(cfg, str(tmp_path / name), MAIN, "test", 1.0, 10.0, goal, ex_cfg, max_time_s=60.0, sim=sim, gt=gt,
                                        vlm=vlm, loc_fn=loc, loc_period_s=0.05, loc_apply=apply))
        finally:
            vlm.stop()
    cue = [e for e in res["apply"]["events"] if e["kind"] == "loc_cue"]
    assert abs(cue[-1]["dist_off"] + 3.0) < 0.6 and res["apply"]["camera_localisation"]["mode"] == "applied"
    assert abs(res["apply"]["camera_localisation"]["final_dist_offset_m"] + 3.0) < 0.6
    assert all(e["dist_off"] == 0.0 for e in res["shadow"]["events"] if e["kind"] == "loc_cue") and res["shadow"]["camera_localisation"]["mode"] == "shadow"
    assert res["apply"]["mission_verified_by_evidence"] and res["shadow"]["mission_verified_by_evidence"]
