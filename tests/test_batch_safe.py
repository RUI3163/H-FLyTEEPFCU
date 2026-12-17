"""Week 12: the unattended batch discards machine failures, re-flies them, never counts them, and stops (resumable) when the machine is broken."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
import t_batch_compare as tb                                          # noqa: E402

GOOD = {"failure": None, "vlm": {"real": True, "degraded_reason": None}, "frames_processed": 700}


def test_classify():
    assert tb.classify(GOOD, "yolo") == ""
    assert tb.classify({**GOOD, "failure": "collision"}, "yolo") == ""                    # a failure of the METHOD is data
    assert tb.classify({**GOOD, "failure": "search_exhausted"}, "yolo") == ""
    assert "infrastructure" in tb.classify({**GOOD, "failure": "interrupted"}, "yolo")
    assert "infrastructure" in tb.classify({**GOOD, "failure": "vlm_lost"}, "yolo")
    assert "degraded" in tb.classify({**GOOD, "vlm": {"real": True, "degraded_reason": "timeout"}}, "yolo")
    assert "no real VLM" in tb.classify({**GOOD, "vlm": {"real": False, "degraded_reason": None}}, "yolo")
    assert tb.classify({**GOOD, "vlm": {"real": False, "degraded_reason": None}}, "enav") == ""
    assert "few frames" in tb.classify({**GOOD, "frames_processed": 3}, "yolo")


def _run(tmp_path, monkeypatch, script, n=2, extra_args=()):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir(exist_ok=True)
    calls = {"i": 0}

    def fake_fly(method, a, extra):
        res = script[min(calls["i"], len(script) - 1)]; calls["i"] += 1
        if res is None:
            return 1, None
        d = tmp_path / "runs" / f"mission_{calls['i']:03d}"; d.mkdir()
        (d / "mission_report.json").write_text(json.dumps(res))
        return 0, str(d)

    monkeypatch.setattr(tb, "fly", fake_fly)
    monkeypatch.setattr(tb, "gpu_state", lambda: None)
    monkeypatch.setattr(tb.time, "sleep", lambda s: None)
    monkeypatch.setattr(tb, "build", lambda reps: {"yolo": {"summary": {}, "flights": []}})
    monkeypatch.setattr(tb, "table", lambda res: "table")
    monkeypatch.setattr(sys, "argv", ["t", "--n", str(n), "--methods", "yolo", "--tag", "T", "--runs", str(tmp_path / "runs"), *extra_args])
    rc = tb.main()
    return rc, json.load(open(tmp_path / "batch_manifest_T.json")), calls["i"]


def test_machine_failures_are_reflown_and_not_counted(tmp_path, monkeypatch):
    rc, man, n_calls = _run(tmp_path, monkeypatch, [None, {**GOOD, "failure": "interrupted"}, GOOD, GOOD])
    assert rc == 0 and len(man["flights"]) == 2 and len(man["invalid"]) == 2 and not man["skipped"] and n_calls == 4


def test_a_broken_machine_stops_the_batch_with_exit_code_3_and_it_resumes(tmp_path, monkeypatch):
    rc, man, _ = _run(tmp_path, monkeypatch, [None], n=3, extra_args=("--max-bad", "4"))
    assert rc == 3 and len(man["flights"]) == 0
    rc2, man2, _ = _run(tmp_path, monkeypatch, [GOOD], n=3, extra_args=("--resume",))
    assert rc2 == 0 and len(man2["flights"]) == 3


def test_gpu_settle_waits_until_cool_then_flies(monkeypatch):
    import types
    seq = [{"temp_c": 84, "util": 100, "mem_used": 3500, "mem_total": 4096}, {"temp_c": 75, "util": 40, "mem_used": 3000, "mem_total": 4096},
           {"temp_c": 60, "util": 5, "mem_used": 1500, "mem_total": 4096}]
    calls = {"i": 0}
    def fake():
        g = seq[min(calls["i"], len(seq) - 1)]; calls["i"] += 1; return g
    monkeypatch.setattr(tb, "gpu_state", fake)
    slept = []
    monkeypatch.setattr(tb.time, "sleep", lambda s: slept.append(s))
    a = types.SimpleNamespace(settle_max_s=900.0, temp_max=68.0, util_max=25.0)
    tb.settle_gpu(a, "")
    assert calls["i"] == 3 and len(slept) == 2


def test_gpu_settle_gives_up_after_the_limit_and_is_off_without_nvidia_smi(monkeypatch):
    import types
    monkeypatch.setattr(tb, "gpu_state", lambda: {"temp_c": 90, "util": 100, "mem_used": 3900, "mem_total": 4096})
    clock = {"t": 0.0}
    monkeypatch.setattr(tb.time, "time", lambda: clock["t"])
    monkeypatch.setattr(tb.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + 400))
    tb.settle_gpu(types.SimpleNamespace(settle_max_s=900.0, temp_max=68.0, util_max=25.0), "")          # returns, does not hang
    monkeypatch.setattr(tb, "gpu_state", lambda: None)
    tb.settle_gpu(types.SimpleNamespace(settle_max_s=900.0, temp_max=68.0, util_max=25.0), "")
