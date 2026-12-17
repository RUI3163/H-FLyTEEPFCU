import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_junction_test as tj  # noqa: E402


def test_rel_yaws_wraps_clockwise_from_the_first_frame():
    assert tj.rel_yaws([350.0, 5.0, 20.0, 340.0]) == [0.0, 15.0, 30.0, 350.0]


def test_scan_outcome_stops_on_consecutive_yes_inside_the_range():
    yaws = [0, 15, 30, 45, 60, 75]
    ok = tj.scan_outcome(yaws, ["NO", "NO", "NO", "YES", "YES", "YES"], [(40, 80)])
    assert ok == {"stopped": True, "yaw_deg": 60, "correct": True}
    early = tj.scan_outcome(yaws, ["YES", "YES", "NO", "NO", "NO", "NO"], [(40, 80)])
    assert early["stopped"] and not early["correct"]                      # false confirmation
    none = tj.scan_outcome(yaws, ["YES", "NO", "YES", "NO", "YES", "NO"], [(40, 80)])
    assert not none["stopped"]


def test_end_to_end_with_the_test_backend(tmp_path):
    from vlnav.frameio import save_frame
    (tmp_path / "frames").mkdir()
    idx = []
    for i in range(24):
        save_frame(str(tmp_path / "frames"), f"f{i}", np.full((48, 64, 3), 90, np.uint8), None)
        idx.append({"stem": f"f{i}", "yaw_deg": (100 + 15 * i) % 360})
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(x) for x in idx))
    rc = tj.main(["--run-dir", str(tmp_path), "--junction-yaw", "45", "105", "--vlm-test-backend"])
    rep = json.load(open(tmp_path / "junction_test_report.json"))
    assert rc == 0 and rep["frames"] == 24 and set(rep["result"]["conditions"]) == set(tj.PROMPTS)


def test_dino_loo_separates_two_clusters_and_ignores_neighbours():
    rng = np.random.default_rng(0)
    a, b = np.zeros(8), np.zeros(8); a[0] = 1; b[1] = 1
    yaw = [15.0 * i for i in range(24)]
    lab = [1 if 45 <= y <= 105 else -1 for y in yaw]
    emb = np.stack([(a if l == 1 else b) + 0.05 * rng.standard_normal(8) for l in lab])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    r = tj.dino_loo(emb, yaw, lab)
    assert r["tpr"] == 1.0 and r["fpr"] == 0.0 and r["n_pos"] == 5 and r["n_neg"] == 19
    rnd = rng.standard_normal((24, 8)); rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    assert tj.dino_loo(rnd, yaw, lab)["tpr"] < 1.0                      # no signal -> no perfect score
