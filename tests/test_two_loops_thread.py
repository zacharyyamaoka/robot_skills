"""ThreadPlanning: the planning loop on a thread named "planning" (lockstep and free-running), from fakes alone.

WHY (Zach, 2026-12-02, ruling R18): the planning tree ticks on its own thread at its own rate and never stretches a
control period; lockstep keeps a simulated-clock run deterministic. pick_loop_agent's tests/test_bt_planning_thread.py
runs the real trees; this pins the thread contract itself.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from robot_skills.pick_loop.bt_handoff import Handoff
from robot_skills.pick_loop.bt_loop import (
    FREE_RUNNING,
    LOCKSTEP,
    PLANNING_THREAD_NAME,
    SameThreadPlanning,
    ThreadPlanning,
)


class SlowTree:
    """A planning tree that answers RUNNING after `took_s` and remembers which thread ticked it."""

    def __init__(self, took_s: float = 0.0):
        self.blackboard: dict = {}
        self.took_s = took_s
        self.threads: list[str] = []

    def tick_once(self) -> str:
        self.threads.append(threading.current_thread().name)
        if self.took_s:
            time.sleep(self.took_s)
        return "RUNNING"

    def halt(self) -> None:
        pass


def up_record(period: int) -> SimpleNamespace:
    return SimpleNamespace(period=period, stamp_s=0.01 * period, stop_requested=False, stop_reason="", faults=(),
                           state=None, grasp_status=None, jtc=SimpleNamespace(status="done", pending=None),
                           executing=None, outcome=None, attempt=None, writes_refused=False, answers={})


WIRING = SimpleNamespace(events=SimpleNamespace(loop=lambda *a, **k: None))


def test_lockstep_ticks_on_the_planning_thread_and_answers_as_the_same_thread_one():
    same_tree, thread_tree = SlowTree(), SlowTree()
    same = SameThreadPlanning(WIRING, same_tree, every_n=5)
    threaded = ThreadPlanning(WIRING, thread_tree, every_n=5, mode=LOCKSTEP)
    try:
        for period in range(20):
            assert threaded.due(period) == same.due(period)
            if same.due(period):
                expected = same.run(up_record(period), Handoff(), 0.01)
                got = threaded.run(up_record(period), Handoff(), 0.01)
                assert (got.root_status, got.ticked, got.down.tick) == (expected.root_status, expected.ticked,
                                                                         expected.down.tick)
    finally:
        threaded.stop()
    assert thread_tree.threads == [PLANNING_THREAD_NAME] * 4
    assert same_tree.threads == [threading.current_thread().name] * 4
    assert threaded.thread is None


def test_free_running_ticks_at_its_own_rate_and_the_control_side_never_runs_or_waits_for_it():
    tree = SlowTree(took_s=0.03)  # a planning tick of 30 ms against a 10 ms control period
    handoff = Handoff()
    planning = ThreadPlanning(WIRING, tree, every_n=5, mode=FREE_RUNNING, rate_hz=20.0)
    longest = 0.0
    try:
        planning.start(handoff, 0.01)
        began = time.perf_counter()
        for period in range(50):  # 0.5 s of a 100 Hz control loop
            start = time.perf_counter()
            handoff.publish_up(up_record(period))
            assert planning.due(period) is False
            handoff.take_down()
            longest = max(longest, time.perf_counter() - start)
            time.sleep(max(0.0, began + 0.01 * (period + 1) - time.perf_counter()))
    finally:
        planning.stop()
    assert longest < 0.005, f"a control period waited {longest * 1e3:.1f} ms on the planning thread"
    assert set(tree.threads) == {PLANNING_THREAD_NAME}
    assert 7 <= planning.memory.ticks <= 12, planning.memory.ticks  # ~0.5 s x 20 Hz
    assert len(planning.tick_walls_s) == planning.memory.ticks


def test_an_error_on_the_planning_thread_is_raised_on_the_control_side():
    class Broken(SlowTree):
        @property
        def blackboard(self):
            raise OSError("the board is gone")

        @blackboard.setter
        def blackboard(self, value):
            pass

    handoff = Handoff()
    handoff.publish_up(up_record(0))
    planning = ThreadPlanning(WIRING, Broken(), every_n=1, mode=FREE_RUNNING, rate_hz=200.0)
    planning.start(handoff, 0.01)
    planning.thread.join(2.0)
    with pytest.raises(RuntimeError, match="the planning thread died"):
        planning.due(1)
    planning.stop()


def test_a_free_running_thread_needs_a_rate():
    with pytest.raises(ValueError):
        ThreadPlanning(WIRING, SlowTree(), mode=FREE_RUNNING)
