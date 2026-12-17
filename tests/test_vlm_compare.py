import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_vlm_compare as tc  # noqa: E402


def test_recommend_requires_pass_and_speed():
    base = {"model": "base", "ok": True, "all_pass": True, "latency": {"p50_s": 0.8}}
    fast = {"model": "fast", "ok": True, "all_pass": True, "latency": {"p50_s": 0.3}}
    slow = {"model": "slow", "ok": True, "all_pass": True, "latency": {"p50_s": 1.5}}
    bad = {"model": "bad", "ok": True, "all_pass": False, "latency": {"p50_s": 0.1}}
    assert "fast" in tc.recommend([base, fast, slow, bad], "base")
    assert "keep the baseline" in tc.recommend([base, slow, bad], "base")
    assert "no lighter model" in tc.recommend([base, bad], "base")


def test_compare_runs_end_to_end_with_the_test_backend(tmp_path):
    fdir = tmp_path / "frames"; fdir.mkdir()
    from vlnav.frameio import save_frame
    idx = []
    for i in range(6):
        save_frame(str(fdir), f"f{i}", np.full((48, 64, 3), 100, np.uint8), None)
        idx.append({"stem": f"f{i}", "path_m": 10.0 * i})
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(x) for x in idx))
    (tmp_path / "c.yaml").write_text("conditions:\n  c1:\n    prompt: 'Is there a red car? Answer YES or NO.'\n    positive: [[20, 40]]\n    margin_m: 1\n")
    rc = tc.main(["--run-dir", str(tmp_path), "--conditions", str(tmp_path / "c.yaml"), "--models", "a/m1", "a/m2", "--vlm-test-backend"])
    rep = json.load(open(tmp_path / "vlm_compare_report.json"))
    assert rc == 0 and len(rep["results"]) == 2 and all(r["ok"] for r in rep["results"])
    assert rep["results"][0]["latency"]["n"] == 6


def test_ollama_path_with_a_fake_server(tmp_path):
    frames = [np.full((48, 64, 3), 100, np.uint8) for _ in range(6)]
    pm = [10.0 * i for i in range(6)]
    conds = {"c1": {"prompt": "red car?", "positive": [[20, 40]], "margin_m": 1}}
    calls = []

    def post(url, payload):
        calls.append((url, payload["model"], len(payload["messages"][0]["images"])))
        return {"message": {"content": "Yes."}}
    r = tc.evaluate_ollama("moondream", frames, pm, conds, post=post)
    assert r["ok"] and r["latency"]["n"] == 6 and calls[0][1] == "moondream" and calls[0][2] == 1
    assert r["conditions"]["c1"]["tpr"] == 1.0
    def down(url, payload):
        raise ConnectionRefusedError("no server")
    assert "ollama serve" in tc.evaluate_ollama("moondream", frames, pm, conds, post=down)["error"]
