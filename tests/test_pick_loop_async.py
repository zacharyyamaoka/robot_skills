"""PickLoop with a planning executor: every plan runs off the control thread, and a late plan never moves the arm.

WHY (Dec 1 2026, the pilot five-bar's planner): the rig's proven planner takes seconds per plan, while the loop ticks every
control period right after `controller.tick`. With `planning_executor` the tick only submits and polls; a splice is planned
from `predicted_state(t_s)`, `t_s = clock + measured plan latency + splice_lead_s`, and a plan that comes back after its
`t_s` is dropped and planned again from a later state (or the active plan's tail takes the arm to ready and the pick loads
from rest there).

Against test_pick_loop's fakes (C1 semantics: the fake controller refuses a splice in the past or one that jumps), with an
executor whose plans finish a set loop-time after they are submitted (`LoopClockExecutor`), and one test on a real thread.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from test_pick_loop import DT, READY, Cell, items
from test_pick_loop_cancel import _arm_messages, after, at_rest_at_ready, three
from test_pick_loop_drop_at_lift import _items, drop_cell

from robot_skills.pick_loop import PickLoop


class _LoopClockFuture:
    def __init__(self, executor, ready_s, value=None, error=None):
        self._executor, self._ready_s, self._value, self._error = executor, ready_s, value, error

    def done(self):
        return self._executor.now_s + 1e-9 >= self._ready_s

    def result(self):
        if self._error is not None:
            raise self._error
        return self._value

    def cancel(self):
        return False


class LoopClockExecutor:
    """Runs each job at once, but its result is only `done()` `latency_s` of loop time after the submit (the driver sets
    `now_s` before every tick). `latencies` (a list) gives the jobs' latencies in order, the last one repeating."""

    def __init__(self, latency_s=0.1, latencies=None):
        self.now_s = 0.0
        self.latencies = list(latencies) if latencies else [latency_s]
        self.submitted = 0
        self.threads: set[str] = set()

    def submit(self, fn):
        latency = self.latencies[min(self.submitted, len(self.latencies) - 1)]
        self.submitted += 1
        try:
            return _LoopClockFuture(self, self.now_s + latency, value=fn())
        except Exception as error:  # noqa: BLE001
            return _LoopClockFuture(self, self.now_s + latency, error=error)


def with_executor(cell: Cell, executor, **config) -> Cell:
    cell.loop = PickLoop(cell.controller, cell.planner, cell.detector, cell.camera, replace(cell.loop.config, **config),
                         sink=cell._sink, planning_executor=executor)
    cell.executor = executor
    return cell


def drive(cell: Cell, seconds: float, *, cancel_when=None, pace=False) -> Cell:
    """test_pick_loop.Cell.run with the executor's clock set before every tick (and a cancel, as test_pick_loop_cancel's)."""
    _arm_messages(cell.controller)
    executor = cell.executor
    now = 0.0
    state = cell.controller.predicted_state(0.0)
    cell.loop.start(now, state)
    cell.cancelled_at = None
    cell.tick_wall_s = []
    while now < seconds:
        signals = cell.signals()
        cell.controller.tick(state, DT, signals)
        now = round(now + DT, 9)
        state = cell.controller.predicted_state(cell.controller.clock_s)
        cell.tcp_log.append((now, tuple(state.position)))
        if hasattr(executor, "now_s"):
            executor.now_s = now
        started = time.perf_counter()
        cell.loop.tick(now, state, signals)
        cell.tick_wall_s.append(time.perf_counter() - started)
        if cancel_when is not None and cell.cancelled_at is None and cancel_when(cell):
            cell.cancelled_at = now
            cell.loop.cancel(now)
        if cell.loop.finished:
            break
        if pace:
            time.sleep(DT)
    cell.end_s = now
    return cell


def planner_events(cell, state):
    return [e for e in cell.events if e.lane == "planner" and e.state == state]


def max_step(cell) -> float:
    """The largest per-tick move of the commanded arm (the fake's Cartesian 'joints')."""
    steps = [max(abs(a - b) for a, b in zip(p1, p0, strict=True)) for (_, p0), (_, p1) in zip(cell.tcp_log, cell.tcp_log[1:])]
    return max(steps) if steps else 0.0


def two():
    return items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0), score=0.5))


# ------------------------------------------------------------------ on time: the same loop, the plans off the thread


# latency: the drop cell's return to ready is short (~0.2 s after its image is in), so its plans must be quicker to splice
@pytest.mark.parametrize("build, latency", [pytest.param(lambda: Cell(two()), 0.1, id="bin"),
                                            pytest.param(lambda: drop_cell(_items()), 0.02, id="drop_at_lift")])
def test_plans_that_come_back_in_time_are_spliced_from_the_predicted_state(build, latency):
    sync = build().run(12.0)
    cell = drive(with_executor(build(), LoopClockExecutor(latency), plan_latency_s=latency), 12.0)
    stats = cell.loop.stats
    assert stats["successes"] == sync.loop.stats["successes"] >= 2
    assert stats["empty_carries"] == 0
    assert stats["late_plans"] == 0 and stats["failed_plans"] == 0
    assert stats["splices"] >= 1, "the next pick was never spliced: the test exercises nothing"
    # every splice switched at the time it was planned for, from the state predicted there (the fake refuses a jump)
    assert not [e for e in cell.events if e.state == "splice_refused"]
    # the lead covers the measured latency: each splice was planned >= latency + splice_lead_s ahead of the clock
    for event in planner_events(cell, "submit"):
        if event.fields["at_s"] is not None:
            assert event.fields["lead_s"] >= latency + cell.loop.config.splice_lead_s - 1e-9


def test_planner_events_are_logged_on_the_control_thread_after_the_plan():
    cell = drive(with_executor(Cell(two()), LoopClockExecutor(0.1), plan_latency_s=0.1), 8.0)
    picks = planner_events(cell, "plan_pick")
    assert picks, "no plan_pick was logged"
    ready_in = [e.t_s for e in planner_events(cell, "plan_ready_in")]
    # a job's own events are replayed when its result is taken, never from the worker
    assert ready_in and all(any(abs(r - e.t_s) < 1.0 for r in ready_in) or e.t_s == 0.0 for e in picks)


# ------------------------------------------------------------------ late: a plan after its splice point never moves the arm


def test_a_plan_arriving_after_its_splice_point_is_dropped_and_planned_again_from_a_later_state():
    # The first plan (a load from rest at ready) takes 50 ms, so the next splice is planned 0.1 s ahead; that plan takes
    # 0.6 s and comes back after its t_s.
    executor = LoopClockExecutor(latencies=[0.05, 0.6, 0.6, 0.05])
    cell = drive(with_executor(Cell(three(), latency_s=0.2), executor, plan_latency_s=0.05), 14.0)
    late = planner_events(cell, "plan_late")
    assert late, "no plan came back late: the test exercises nothing"
    for event in late:
        assert event.fields["at_s"] < event.fields["clock_s"] + 1e-9, "dropped while its splice point was still ahead"
    late_at = {round(e.fields["at_s"], 9) for e in late}
    # a late plan is never handed to the controller...
    assert not [name for name, at_s, _ in cell.controller.splice_log if round(at_s, 9) in late_at]
    assert not [e for e in cell.events if e.state == "splice_refused"]
    # ...the next one is planned with the measured latency in its lead, so it lands
    submits = [e for e in planner_events(cell, "submit") if e.t_s > late[0].t_s and e.fields["at_s"] is not None]
    assert submits and submits[0].fields["lead_s"] >= 0.6 - 1e-9
    stats = cell.loop.stats
    assert stats["late_plans"] == len(late) and stats["successes"] >= 2 and stats["empty_carries"] == 0
    assert max_step(cell) < 0.05, "the arm's command jumped"


def test_a_plan_too_slow_for_any_splice_lets_the_tail_go_to_ready_and_loads_from_rest():
    # 2.5 s plans: no splice point is left on the active plan; the arm finishes at ready and each pick loads from rest.
    cell = drive(with_executor(Cell(two(), latency_s=0.2), LoopClockExecutor(2.5), plan_latency_s=2.5), 30.0)
    stats = cell.loop.stats
    assert stats["successes"] >= 2 and stats["empty_carries"] == 0
    picks_loaded = [e for e in cell.events if e.lane == "loop" and e.state == "load" and e.fields["segment"].startswith("pick-")]
    assert len(picks_loaded) >= 2, "the picks were not loaded from rest"
    for name, start in cell.controller.load_log:
        if name.startswith("pick-"):
            assert start == pytest.approx(READY, abs=1e-6), "a load from rest started off the held ready pose"
    assert not [e for e in cell.events if e.state == "splice_refused"]


def test_a_plan_whose_start_went_stale_is_dropped():
    # a cancel lands while the next pick's plan is in flight: that plan must never be applied
    executor = LoopClockExecutor(0.5)
    cell = with_executor(Cell(three(), latency_s=0.2), executor, plan_latency_s=0.5)
    drive(cell, 15.0, cancel_when=lambda c: c.loop._job is not None and c.loop._job.kind == "pick" and c.loop.stats["successes"] >= 1)
    assert cell.cancelled_at is not None
    stale = planner_events(cell, "plan_stale")
    assert stale and stale[0].fields["why"] == "stopped"
    assert not after(cell, "pick", "attempt", cell.cancelled_at)
    assert cell.loop.finished and cell.loop.outcome == "cancelled" and at_rest_at_ready(cell)


def test_a_planner_that_raises_is_a_refused_plan_not_a_dead_loop():
    cell = with_executor(Cell(two(), latency_s=0.2), LoopClockExecutor(0.1), plan_latency_s=0.1)
    calls = {"n": 0}
    plan_pick = cell.planner.plan_pick

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("IK did not converge")
        return plan_pick(*args, **kwargs)

    cell.planner.plan_pick = flaky
    drive(cell, 12.0)
    assert planner_events(cell, "plan_failed")
    assert cell.loop.stats["failed_plans"] == 1 and cell.loop.stats["successes"] >= 2


# ------------------------------------------------------------------ stopping with plans off the thread


@pytest.mark.parametrize("when, expect", [
    pytest.param(lambda c: c.arm_stage == "approach", ["cancelled"], id="mid-approach"),
    pytest.param(lambda c: c.arm_stage == "carry" and c.loop._pending_splice is not None, [("a", "success")], id="mid-carry"),
])
def test_cancel_with_plans_off_the_thread_ends_at_rest_at_ready(when, expect):
    cell = with_executor(Cell(three(), latency_s=0.2), LoopClockExecutor(0.15), plan_latency_s=0.15)
    drive(cell, 15.0, cancel_when=when)
    assert cell.cancelled_at is not None
    assert cell.loop.finished and cell.loop.outcome == "cancelled"
    assert at_rest_at_ready(cell)
    assert cell.empty_carry_ticks == 0
    assert not after(cell, "pick", "attempt", cell.cancelled_at)
    assert not after(cell, "camera", "trigger", cell.cancelled_at)
    rows = [row["outcome"] if isinstance(expect[0], str) else (row["object_id"], row["outcome"]) for row in cell.loop.picks]
    assert rows == expect
    assert not [e for e in cell.events if e.state == "splice_refused"]


def test_cancel_during_the_close_sends_an_empty_jaw_to_ready_with_plans_off_the_thread():
    cell = with_executor(Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.1, 0.25, 0.0), score=0.5))),
                         LoopClockExecutor(0.05), plan_latency_s=0.05)
    drive(cell, 10.0, cancel_when=lambda c: c.arm_stage == "close")
    assert cell.loop.finished and cell.loop.outcome == "cancelled" and at_rest_at_ready(cell)
    assert cell.empty_carry_ticks == 0 and cell.loop.stats["regrasps"] == 0


# ------------------------------------------------------------------ a real worker thread


def test_the_control_tick_never_waits_on_a_plan_on_a_real_worker_thread():
    cell = Cell(two(), latency_s=0.2)
    threads: list[str] = []
    plan_pick, plan_ready = cell.planner.plan_pick, cell.planner.plan_ready
    control = threading.current_thread().name

    def slow_pick(*args, **kwargs):
        threads.append(threading.current_thread().name)
        time.sleep(0.03)  # a plan 3 control periods long
        return plan_pick(*args, **kwargs)

    def slow_ready(*args, **kwargs):
        threads.append(threading.current_thread().name)
        time.sleep(0.03)
        return plan_ready(*args, **kwargs)

    cell.planner.plan_pick, cell.planner.plan_ready = slow_pick, slow_ready
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner") as pool:
        drive(with_executor(cell, pool, plan_latency_s=0.1), 6.0, pace=True)
    after_start = threads[1:]  # the first entry is start()'s ready plan: start() plans in the caller's thread (nothing moves yet)
    assert threads[0] == control
    assert after_start and all(name != control and name.startswith("planner") for name in after_start)
    assert cell.loop.stats["successes"] >= 1
    # every tick returned well inside one 30 ms plan: the tick submits and polls, it never plans
    assert max(cell.tick_wall_s) < 0.02, f"a tick took {max(cell.tick_wall_s) * 1e3:.1f} ms"
