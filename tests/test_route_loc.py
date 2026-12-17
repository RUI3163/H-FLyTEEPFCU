import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_route_loc as tr  # noqa: E402
from vlnav.route_loc import RouteLocalizer, RouteMap, along_route, select_reference


def _route(n=40, spacing=3.0, seed=0):
    rng = np.random.default_rng(seed)
    e = 8.0 - spacing * np.arange(n)
    xy = np.stack([np.full(n, -1.0), e], 1)
    emb = rng.standard_normal((n, 32)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)   # every place looks different
    return emb.astype(np.float32), xy


def test_select_reference_keeps_frames_flown_along_the_road():
    metas = [{"stem": "a", "yaw_deg": 270.0, "alt": 10}, {"stem": "b", "yaw_deg": 90.0, "alt": 10}, {"stem": None, "yaw_deg": 270, "alt": 10},
             {"stem": "d", "yaw_deg": 250.0, "alt": 1.0}, {"stem": "e", "yaw_deg": 300.0, "alt": 10}, {"stem": "f", "yaw_deg": 5.0, "alt": 10}]
    assert select_reference(metas) == [0, 4]


def test_along_route_is_distance_flown_westward():
    assert along_route((-1.0, -40.0), (-1.0, 8.0)) == 48.0 and along_route((-3.0, 8.0), (-1.0, 8.0)) == 0.0


def test_map_roundtrip_and_spacing(tmp_path):
    emb, xy = _route()
    m = RouteMap.build(emb[::-1], xy[::-1]); m.save(str(tmp_path / "m.npz")); r = RouteMap.load(str(tmp_path / "m.npz"))
    assert abs(r.spacing - 3.0) < 1e-6 and np.allclose(r.xy[:, 1], xy[:, 1]) and r.emb.shape == emb.shape


def test_camera_fix_removes_a_ten_percent_odometry_over_read():
    emb, xy = _route(n=40)
    rmap = RouteMap.build(emb, xy)
    r = tr.evaluate(rmap, emb, xy, over_read=0.10, seed=1)
    assert r["fixes"] >= 20
    assert r["est_err_last_m"] < 4.0 < r["odo_err_last_m"]               # odometry over-reads ~11 m by the end; the camera keeps it within 4 m
    assert r["est_err_median_m"] < r["odo_err_median_m"]


def test_route_localizer_reports_a_corrected_estimate_for_the_log():
    emb, xy = _route(n=30)
    rl = RouteLocalizer(RouteMap.build(emb, xy), xy[0])
    out = None
    for k in range(30):
        out = rl.step(emb[k], (xy[k] - xy[0]) * 1.1)
    assert out["fix"] and abs(out["s_est"] - along_route(xy[29], xy[0])) < 4.0 and out["s_odo"] > out["s_est"]
