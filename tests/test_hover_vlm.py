"""Week 12: the drone hovers while the ground-side VLM verdict is pending near a candidate."""
from tests.test_recovery_avoid import Stub, fly, make




def _setup(state, **kw):
    ex = make(**kw); ex.tracker = Stub()
    # fly until the executor is in the find phase for the landmark
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    for _ in range(3000):
        a = ex.command(yaw, dist, t)
        if a.kind == "forward": dist += a.speed * 0.1
        if a.kind in ("turn", "forward", "hover"): yaw += a.yaw_rate * 0.1
        t += 0.1
        ex.on_frame([], dist, t, yaw)
        if ex._phase == "find":
            break
    assert ex._phase == "find"
    ex.tracker.state = state
    return ex, yaw, dist, t


def test_hover_while_query_in_flight_and_near():
    ex, yaw, dist, t = _setup("approaching")
    ex._query_out_t = t
    a = ex.command(yaw, dist, t)
    assert a.kind == "hover" and "VLM" in a.note


def test_no_hover_when_far_or_no_query():
    ex, yaw, dist, t = _setup("seen")
    ex._query_out_t = t
    assert ex.command(yaw, dist, t).kind == "forward"
    ex.tracker.state = "approaching"; ex._query_out_t = None
    assert ex.command(yaw, dist, t).kind == "forward"


def test_hover_between_first_yes_and_second():
    ex, yaw, dist, t = _setup("approaching")
    ex.answers = [True]
    assert ex.command(yaw, dist, t).kind == "hover"
    ex.answers = [True, True]
    assert ex.command(yaw, dist, t).kind == "forward"


def test_hover_is_capped():
    ex, yaw, dist, t = _setup("approaching")
    ex._query_out_t = t
    assert ex.command(yaw, dist, t).kind == "hover"
    assert ex.command(yaw, dist, t + ex.cfg.hover_for_vlm_max_s + 1).kind == "forward"


def test_switch_off():
    ex, yaw, dist, t = _setup("approaching", hover_for_vlm=False)
    ex._query_out_t = t
    assert ex.command(yaw, dist, t).kind == "forward"


def _drive_to_find(ex):
    yaw, dist, t = 0.0, 0.0, 0.0
    ex.start(yaw, dist, t)
    speeds = []
    for _ in range(6000):
        a = ex.command(yaw, dist, t)
        if a.kind == "forward":
            dist += a.speed * 0.1; speeds.append((ex._phase, a.speed))
        if a.kind in ("turn", "forward", "hover"): yaw += a.yaw_rate * 0.1
        t += 0.1
        ex.on_frame([], dist, t, yaw)
        if ex._phase == "find":
            return yaw, dist, t, speeds
    raise AssertionError("never reached find")


MULTI = ("Take off and turn left onto the road. Follow it for about 30 metres, then turn right. Follow it for about 40 metres. "
         "You will pass a red car in a front yard on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")


def _multi(**kw):
    from vlnav.instruction import decompose_rules
    from vlnav.mission_exec import ExecCfg, MissionExecutor
    ex = MissionExecutor(decompose_rules(MULTI), ExecCfg(**kw), vlm_real=True); ex.tracker = Stub()
    return ex


def test_open_last_leg_cruises_then_searches_slowly_and_does_not_climb_by_itself():
    ex = _multi()
    _, dist, _, speeds = _drive_to_find(ex)
    assert ex.alt_delta == 0.0 and ex.hi == ex.cfg.no_distance_hi_m
    assert ex.lo == min(50.0, 0.6 * 40.0)                              # last leg 40 m: min(50, 0.6 x 40)
    assert all(v == ex.cfg.cruise_mps for ph, v in speeds if ph == "follow")


def test_single_leg_route_keeps_its_closed_window():
    ex = make(open_last_leg=True); ex.tracker = Stub()
    _drive_to_find(ex)
    assert ex.hi == 1.3 * 40.0


def test_open_last_leg_can_be_switched_off_and_baseline_is_unchanged():
    ex = make(open_last_leg=False)
    assert ex.alt_delta == 0.0
    from vlnav.enav_style import EnavExecutor
    assert EnavExecutor.OPEN_LAST_LEG is False


def test_climb_in_the_instruction_raises_the_height_hold_and_the_flight_goes_on():
    from vlnav.instruction import decompose_rules
    from vlnav.mission_exec import MissionExecutor, ExecCfg
    text = ("Take off and turn left onto the road. Follow it for about 40 metres, then turn right. Climb 5 metres. Follow it for about 40 metres. "
            "You will pass a red car in a front yard on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.")
    ex = MissionExecutor(decompose_rules(text), ExecCfg(), vlm_real=True); ex.tracker = Stub()
    _drive_to_find(ex)
    assert ex.alt_delta == 5.0 and any(e["kind"] == "climb" and e["metres"] == 5.0 for e in ex.events)


def test_no_hover_once_enough_yes_answers_are_in():
    ex, yaw, dist, t = _setup("approaching")
    ex.answers = [True, True]; ex._query_out_t = t                       # a refresh query is in flight, but the confirmation is already complete
    assert ex.command(yaw, dist, t).kind == "forward"
