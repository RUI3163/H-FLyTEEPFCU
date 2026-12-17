import numpy as np
from vlnav.hud import draw
from vlnav.instruction import decompose_rules
from vlnav.mission_exec import MissionExecutor


def test_hud_renders_all_states():
    plan = decompose_rules("Take off, turn left, follow the road for 120 m. You will pass a red car on your left, then stop next to the red car on the right.")
    ex = MissionExecutor(plan); ex.start(0.0, 0.0, 0.0)
    img = np.zeros((480, 640, 3), np.uint8)
    out = draw(img, ex.status(), [{"x": 10, "y": 10, "w": 5, "h": 5, "area": 30}], plan.text, ex.events, plan.source, 3.2, "qwen-4bit")
    assert out.shape[0] >= 480 and out.shape[1] == 640 + 460 and out.dtype == np.uint8 and out.sum() > 0
    ex._finish(5.0, False, "search_exhausted")
    assert draw(img, ex.status(), [], plan.text, ex.events, plan.source, 6.0).shape == out.shape


def test_hud_long_multileg_plan_with_crop_does_not_crash():
    # H1 has 15+ sub-goals: the panel fills up and the ground-VLM thumbnail must be clipped, not broadcast-fail
    import yaml
    sc = yaml.safe_load(open("scenario_H1.yaml"))
    plan = decompose_rules(sc["instruction"])
    ex = MissionExecutor(plan); ex.start(0.0, 0.0, 0.0)
    img = np.zeros((480, 640, 3), np.uint8)
    extra = {"onboard": "yolo", "ground": {"query": "a red car parked beside the road", "verdict": True, "latency_s": 0.6, "n": 3,
                                            "crop": np.full((200, 200, 3), 120, np.uint8)}}
    for hgt in (480, 600, 720):
        out = draw(np.zeros((hgt, 640, 3), np.uint8), ex.status(), [], plan.text, ex.events, plan.source, 3.0, "qwen-4bit", extra)
        assert out.shape[1] == 640 + 460 and out.sum() > 0
