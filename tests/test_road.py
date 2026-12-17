import os, sys
import cv2, numpy as np
from vlnav.road import road_center, road_mask
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))


def _scene(shift=0):
    img = np.zeros((480, 640, 3), np.uint8); img[:] = (40, 140, 40)            # green grass
    img[:200] = (200, 150, 90)                                                    # sky
    poly = np.array([[300 + shift, 220], [340 + shift, 220], [520 + shift, 479], [120 + shift, 479]])
    cv2.fillPoly(img, [poly], (120, 120, 120))                                    # grey road narrowing toward the horizon
    return img


def test_centred_road_has_offset_near_zero_and_width_shrinks_with_distance():
    r = road_center(_scene(0))
    assert r is not None and abs(r["offset_near"]) < 0.03 and r["bands"]["far"][1] < r["bands"]["near"][1]


def test_road_to_the_right_gives_a_positive_offset_and_left_a_negative_one():
    assert road_center(_scene(+60))["offset_near"] > 0.05
    assert road_center(_scene(-60))["offset_near"] < -0.05


def test_no_road_below_the_uav_returns_none():
    g = np.zeros((480, 640, 3), np.uint8); g[:] = (40, 140, 40)
    assert road_center(g) is None and road_mask(g).sum() == 0


def test_sky_is_never_road():
    sky = np.zeros((480, 640, 3), np.uint8); sky[:] = (150, 150, 150)             # grey overcast sky and nothing else
    assert road_mask(sky)[: int(0.45 * 480)].sum() == 0


def test_patch_mask_follows_the_ground_below_the_uav_not_a_fixed_colour():
    from vlnav.road import patch_road_mask
    rng = np.random.default_rng(0)
    road, other = np.eye(16)[0], np.eye(16)[1]
    g = np.tile(other, (12, 16, 1)) + 0.05 * rng.standard_normal((12, 16, 16))
    g[6:, 5:11] = road + 0.05 * rng.standard_normal((6, 6, 16))                # a road-like block that reaches the bottom centre
    g[2:5, 12:15] = road + 0.05 * rng.standard_normal((3, 3, 16))              # a look-alike far away (a roof), not connected
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    m = patch_road_mask(g)
    assert m.shape == (480, 640) and m[470, 320] > 0 and m[100, 100] == 0
    r = road_center(np.zeros((480, 640, 3), np.uint8), mask=m)                 # the colour image is ignored when a mask is given
    assert r is not None and abs(r["offset_near"]) < 0.1
    assert r["area_frac"] < 0.4                                                  # the disconnected roof block is not part of the road


def test_gate_switches_the_road_cue_off_over_a_yard():
    from vlnav.road import RoadGate, patch_road_center, seed_token
    rng = np.random.default_rng(1)
    d = 16
    road, lawn, other = np.eye(d)[0], np.eye(d)[1], np.eye(d)[2]
    def grid(below):
        g = np.tile(other, (12, 16, 1)) + 0.05 * rng.standard_normal((12, 16, d))
        g[6:, 5:11] = below + 0.05 * rng.standard_normal((6, 6, d))
        return g / np.linalg.norm(g, axis=-1, keepdims=True)
    gate = RoadGate.build(np.stack([seed_token(grid(road)) for _ in range(6)]))
    assert gate.passes(grid(road)) and not gate.passes(grid(lawn))
    assert patch_road_center(grid(road), gate) is not None and patch_road_center(grid(lawn), gate) is None
    assert patch_road_center(grid(lawn), None) is not None                      # without the gate the cue paints the yard as road


def test_gate_roundtrip_and_too_few_frames(tmp_path):
    import pytest
    from vlnav.road import RoadGate
    s = np.tile(np.eye(8)[0], (5, 1))
    g = RoadGate.build(s); g.save(str(tmp_path / "g.npz")); h = RoadGate.load(str(tmp_path / "g.npz"))
    assert abs(g.thr - h.thr) < 1e-9
    with pytest.raises(ValueError):
        RoadGate.build(s[:2])
