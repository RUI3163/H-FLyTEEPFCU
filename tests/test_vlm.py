import asyncio
import time

import numpy as np
import pytest

from vlnav.vlm_worker import VLMCfg, VLMClient, VLMKind, VLMVerifier, parse_yes_no

IMG = np.zeros((48, 64, 3), np.uint8)


def P(**kw):
    return {"rgb": IMG, "node_id": 7, "plan_id": 1, **kw}


def wait(c, rid, t=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < t:
        r = c.result(rid)
        if r is not None:
            return r
        time.sleep(0.02)
    raise AssertionError("no result")


@pytest.fixture
def client():
    made = []

    def mk(**kw):
        c = VLMClient(VLMCfg(mode=kw.pop("mode", "test"), **kw)); c.start(); made.append(c); return c
    yield mk
    for c in made:
        c.stop()


def test_parse_yes_no():
    assert parse_yes_no(" Yes.") == "YES" and parse_yes_no("no") == "NO" and parse_yes_no("") == "NO"
    assert parse_yes_no("Maybe yes") == "NO"


def test_rule_mode_answers_yes_without_subprocess(client):
    c = client(mode="rule")
    r = wait(c, c.submit(VLMKind.ARRIVAL, P()))
    assert r.answer == "YES" and r.backend == "rule" and c._proc is None


def test_submit_never_blocks_even_while_model_is_busy(client):
    c = client()
    wait(c, c.submit(VLMKind.CAPTION, P(answer="x"), key="warm"))             # model loaded
    c.submit(VLMKind.CAPTION, P(sleep=0.8), key="busy")
    t0 = time.monotonic()
    for i in range(20):
        c.submit(VLMKind.CAPTION, P(), key=f"k{i}")
    assert time.monotonic() - t0 < 0.1


def test_priority_arrival_over_grounding_over_caption(client):
    c = client()
    wait(c, c.submit(VLMKind.CAPTION, P(), key="warm"))
    busy = c.submit(VLMKind.CAPTION, P(sleep=0.8), key="busy")
    time.sleep(0.2)                                                           # `busy` is now in flight
    cap = c.submit(VLMKind.CAPTION, P(), key="cap")
    gro = c.submit(VLMKind.GROUNDING, P(), key="gro")
    arr = c.submit(VLMKind.ARRIVAL, P(), key="arr")
    for r in (cap, gro, arr):
        wait(c, r)
    assert c.completed_order[-4:] == [busy, arr, gro, cap]


def test_superseded_request_is_dropped_and_newest_answers(client):
    c = client()
    wait(c, c.submit(VLMKind.CAPTION, P(), key="warm"))
    c.submit(VLMKind.CAPTION, P(sleep=0.6), key="busy")
    time.sleep(0.15)
    old = c.submit(VLMKind.ARRIVAL, P(answer="NO"), key="arrival")
    new = c.submit(VLMKind.ARRIVAL, P(answer="YES"), key="arrival")
    r_old, r_new = wait(c, old), wait(c, new)
    assert r_old.error == "stale" and r_old.answer is None
    assert r_new.answer == "YES" and c.n_dropped_stale >= 1


def test_ttl_expiry_drops_result(client):
    c = client()
    wait(c, c.submit(VLMKind.CAPTION, P(), key="warm"))
    c.submit(VLMKind.CAPTION, P(sleep=0.7), key="busy")
    time.sleep(0.1)
    r = wait(c, c.submit(VLMKind.ARRIVAL, P(), key="arr", ttl_s=0.3))
    assert r.error == "stale"


def test_result_carries_node_and_plan_ids(client):
    c = client()
    r = wait(c, c.submit(VLMKind.ARRIVAL, P(node_id=42, plan_id=9)))
    assert (r.node_id, r.plan_id, r.backend) == (42, 9, "test")


def test_subprocess_crash_degrades_to_rule_and_flight_never_blocks(client):
    c = client()
    wait(c, c.submit(VLMKind.CAPTION, P(), key="warm"))
    r = wait(c, c.submit(VLMKind.ARRIVAL, P(crash=True), key="a1"))
    assert r.backend == "rule-fallback" and c.degraded_reason and "died" in c.degraded_reason
    t0 = time.monotonic()
    r2 = wait(c, c.submit(VLMKind.ARRIVAL, P(answer="NO"), key="a2"))
    assert r2.backend == "rule-fallback" and time.monotonic() - t0 < 1.0


def test_request_timeout_degrades(client):
    c = client(request_timeout_s=0.5)
    wait(c, c.submit(VLMKind.CAPTION, P(), key="warm"))
    r = wait(c, c.submit(VLMKind.ARRIVAL, P(sleep=5.0), key="slow"))
    assert r.backend == "rule-fallback" and "timed out" in c.degraded_reason


def test_model_load_failure_falls_back_to_rule(client):
    c = client(mode="test_fatal")
    r = wait(c, c.submit(VLMKind.ARRIVAL, P()))
    assert r.backend == "rule-fallback" and r.answer == "YES"
    assert "model load failed" in c.degraded_reason and "simulated" in c.degraded_reason


def test_latency_stats(client):
    c = client()
    for i in range(5):
        wait(c, c.submit(VLMKind.ARRIVAL, P(sleep=0.05), key=f"l{i}"))
    s = c.latency_stats()
    assert s["n"] == 5 and s["p50_s"] >= 0.05 and s["p95_s"] >= s["p50_s"]


def test_verifier_real_yes(client):
    c = client()
    assert asyncio.run(VLMVerifier(c).verify(IMG, 3, 1)) is True       # test backend default answer = YES


def test_verifier_maps_answers_errors_and_plan_mismatch_to_bool():
    from vlnav.vlm_worker import VLMResult

    class Stub:
        def __init__(self, res): self.res, self.cancelled = res, False
        def submit(self, *a, **k): return 1
        def result(self, rid): return self.res
        def cancel(self, rid): self.cancelled = True

    def ask(res, plan=1):
        return asyncio.run(VLMVerifier(Stub(res), 0.001).verify(IMG, 3, plan))

    K = VLMKind.ARRIVAL
    assert ask(VLMResult(1, K, "YES", 0.1, "q", 3, 1)) is True
    assert ask(VLMResult(1, K, "NO", 0.1, "q", 3, 1)) is False
    assert ask(VLMResult(1, K, None, 0.1, "q", 3, 1, error="boom")) is False       # model error = veto
    assert ask(VLMResult(1, K, "YES", 0.1, "q", 3, 0), plan=1) is False             # answer belongs to an old plan


def test_verifier_cancel_discards_answer(client):
    c = client()
    wait(c, c.submit(VLMKind.CAPTION, P(), key="warm"))

    async def go():
        v = VLMVerifier(c)
        c.submit(VLMKind.CAPTION, P(sleep=0.5), key="busy")
        await asyncio.sleep(0.1)
        t = asyncio.ensure_future(v.verify(IMG, 3, 1))
        await asyncio.sleep(0.1)
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        await asyncio.sleep(1.0)

    asyncio.run(go())
    arrivals = [r for r in c._results.values() if r.kind is VLMKind.ARRIVAL]
    assert arrivals and all(r.error == "stale" for r in arrivals)


def test_raw_model_text_travels_back_from_subprocess(client):
    c = client()
    r = wait(c, c.submit(VLMKind.GROUNDING, P(answer="NO")))
    assert r.answer == "NO" and r.raw == "raw:NO"


def test_first_request_gets_longer_timeout_then_normal_one_applies(client):
    c = client(request_timeout_s=0.8, first_request_timeout_s=4.0)
    r1 = wait(c, c.submit(VLMKind.ARRIVAL, P(sleep=1.5), key="first"))        # slower than 0.8 s but within the first-request limit
    assert r1.backend == "test" and c.degraded_reason is None
    r2 = wait(c, c.submit(VLMKind.ARRIVAL, P(sleep=1.5), key="second"))      # later requests use the normal limit
    assert r2.backend == "rule-fallback" and "timed out" in c.degraded_reason
