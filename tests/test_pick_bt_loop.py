"""The one control period every pick cell runs (pick_loop/bt_loop.py): ACCEPTANCE TESTS, written and committed before
the code (pick stack redo, dispatcher ruling R15, 2026-12-02).

WHY one function for every cell (Zach, 2026-12-02: one generic behaviour-tree controller, "wiring out in the clear
air"): pick_loop_agent's sim cells, bam_pick_worlds' rung worlds and the five-bar rig all tick the same trees. Three
copies of the tick order would drift, and a drifted tick order is a sim-to-real gap nobody can see. So the order is
pinned here once, on recording fakes for every part, and again on the real robot_controllers
`JointTrajectoryController` under the real robot_bt `Simulator` ticking a three-node tree of two real pick leaves.

What `robot_skills.pick_loop.bt_loop` must offer (its whole surface, as these tests use it):

    memory = hold_until_first_period(wiring, state, dt_s)       # or LoopMemory() for a controller that is done
    result = run_period(wiring, tree, dt_s=..., memory=memory, state=None, signals=None,
                        stop_requested=False, stop_reason="")
    result.root_status, .tree_ticked, .state, .command, .stop_reason, .finished, .error, .write_refusal
    WriteRefusal(reason, detail="")                              # what a cell's hw.write returns to refuse as data

The numbered tests are the ruling's ten; the rest pin what the ruling left to the builder (each says so).

How this file was checked before it was committed (so a red test is the code's, not the ruler's): every test passed
on a throwaway module kept outside the repository, except the one that imports the module in a fresh interpreter;
and each of the defects listed in the commit message, planted in that module, turned at least one test red.
"""

from __future__ import annotations

import collections
import gc
import os
import subprocess
import sys
import tracemalloc
from collections.abc import MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory
from robot_skills.pick_loop.bt_parts import CellWiring, jtc_status
from robot_skills.pick_loop.bt_types import Executing, JtcStatus, MotionSegment, ReadyMotion, StartState

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "robot_skills"
JOINTS = ("j1", "j2")
DT = 0.002  # the control period of every cell here
LOOP_KEYS = ("state", "grasp_status", "jtc", "executing", "stop_requested", "stop_reason")
# One period on a cell that wires every part (the six blackboard writes read as one "publish").
PERIOD_ORDER = ["hw.read", "camera.service", "grasp_monitor.update", "publish", "tree.tick_once", "jtc.tick",
                "hw.write", "jtc.drain_events", "events.observe"]


def bt_loop():
    """The module under test, imported when a test runs: until it lands every test fails here, in its own body."""
    from robot_skills.pick_loop import bt_loop as module

    return module


def joint_state(position, velocity=(0.0, 0.0), names=JOINTS) -> JointState:
    return JointState(name=names, position=np.array(position, dtype=float), velocity=np.array(velocity, dtype=float))


def wiring_of(**parts) -> CellWiring:
    """A wiring table with the given loop and device parts; the seven planning functions are not used here."""
    return CellWiring(detect=None, rank=None, build_waypoints=None, generate_trajectory=None, view_clear_time=None,
                      plan_contingencies=None, plan_ready=None, **parts)


# ------------------------------------------------------------------------------------------------ recording fakes


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def now_s(self) -> float:
        return self.now


@dataclass(frozen=True)
class Command:
    """What the fake controller commands: which trajectory, and which of its samples."""

    name: str
    sample: int

    @property
    def position(self) -> tuple[float, float]:
        return (float(self.sample), 0.0)


@dataclass(frozen=True)
class Answer:
    """A controller's answer to a submit: the five attributes of robot_controllers' `Submission`."""

    accepted: bool
    reason: str = ""
    detail: str = ""
    at_s: float | None = None
    replaced: str = ""


@dataclass(frozen=True)
class ControllerEvent:
    kind: str
    name: str


@dataclass(frozen=True)
class Verdict:
    """What the fake grasp monitor answers: which of its updates it is."""

    update: int


class FakeHw:
    """The cell's read and write. `steps_clock`: the world steps itself, so its clock moves on inside `write`."""

    def __init__(self, log: list, clock: Clock, *, steps_clock: bool = True) -> None:
        self.log, self.clock, self.steps_clock = log, clock, steps_clock
        self.position = (0.0, 0.0)
        self.reads = self.writes = 0
        self.last_read: JointState | None = None
        self.read_raises: dict[int, BaseException] = {}  # by read number
        self.write_raises: dict[int, BaseException] = {}  # by write number
        self.write_answers: dict[int, object] = {}  # by write number: what write returns (None otherwise)
        self.answer: object = None  # what every other write returns

    def read(self) -> JointState:
        self.log.append(("hw.read",))
        number, self.reads = self.reads, self.reads + 1
        if number in self.read_raises:
            raise self.read_raises[number]
        self.last_read = joint_state(self.position)
        return self.last_read

    def write(self, command):
        self.log.append(("hw.write", command))
        number, self.writes = self.writes, self.writes + 1
        if number in self.write_raises:
            raise self.write_raises[number]
        self.position = tuple(command.position)
        if self.steps_clock:
            self.clock.now += DT
        return self.write_answers.get(number, self.answer)


class FakeController:
    """A scripted `jtc` part. `run(name, ticks)` is a leaf's submit: the trajectory waits, the next controller tick
    starts it (or the tick `after_ticks` later), it is commanded for `ticks` ticks and then held. Events are queued
    where the real controller queues them: a refusal or a replacement inside the submit, an activation or an end
    inside its own tick."""

    def __init__(self, log: list) -> None:
        self.log = log
        self.trajectory = SimpleNamespace(joint_names=JOINTS)
        self.status = "done"
        self.active_name = "hold"
        self.clock_s = 0.0
        self.pending: tuple[str, float | None] | None = None
        self.ticks = self.drains = 0
        self.refuse_next = ""  # the reason the next submit is refused with
        self.queued: list[ControllerEvent] = []  # not drained yet
        self.emitted: list[ControllerEvent] = []  # every event it ever queued
        self._waiting: tuple[str, int, int] | None = None  # (name, ticks to run, controller ticks until it starts)
        self._sample = self._length = 0

    @property
    def time_remaining_s(self) -> float:
        return (self._length - 1 - self._sample) * DT if self.status == "running" else 0.0

    def _emit(self, kind: str, name: str) -> None:
        event = ControllerEvent(kind, name)
        self.queued.append(event)
        self.emitted.append(event)

    def run(self, name: str, ticks: int, after_ticks: int = 0) -> Answer:
        if self.refuse_next:
            reason, self.refuse_next = self.refuse_next, ""
            self._emit("refused", name)
            return Answer(False, reason)
        replaced = ""
        if self._waiting is not None:
            replaced = self._waiting[0]
            self._emit("replaced", replaced)
        self._waiting = (name, ticks, after_ticks)
        self.pending = (name, self.clock_s + after_ticks * DT if after_ticks else None)
        return Answer(True, replaced=replaced)

    def cancel_pending(self) -> bool:
        dropped, self._waiting, self.pending = self._waiting, None, None
        return dropped is not None

    def tick(self, state, dt):
        self.log.append(("jtc.tick", state, dt))
        self.ticks += 1
        starts = self._waiting is not None and self._waiting[2] <= 0
        if self._waiting is not None and not starts:
            self._waiting = (*self._waiting[:2], self._waiting[2] - 1)
            starts = self._waiting[2] <= 0
        if starts:
            self.active_name, self._length, _ = self._waiting
            self._waiting, self.pending = None, None
            self.status, self.clock_s, self._sample = "running", 0.0, 0
            self._emit("activated", self.active_name)
        elif self.status == "running":
            self.clock_s += dt
            self._sample += 1
        if self.status == "running" and self._sample >= self._length - 1:
            self.status = "done"
            self._emit("done", self.active_name)
        return Command(self.active_name, self._sample), {}

    def drain_events(self) -> list[ControllerEvent]:
        self.log.append(("jtc.drain_events",))
        self.drains += 1
        events, self.queued = self.queued, []
        return events


class FakeCamera:
    def __init__(self, log: list) -> None:
        self.log = log

    def service(self, now_s: float) -> None:
        self.log.append(("camera.service", now_s))


class FakeGraspMonitor:
    def __init__(self, log: list) -> None:
        self.log, self.updates = log, 0

    def update(self, state, command, signals, now_s) -> Verdict:
        self.updates += 1
        verdict = Verdict(self.updates)
        self.log.append(("grasp_monitor.update", state, command, signals, now_s, verdict))
        return verdict


class FakeEvents:
    """The `events` part. It records what the loop hands it, and anything else the loop reaches for on it fails the
    test: the records are written to, never read."""

    def __init__(self, log: list) -> None:
        self.log = log

    def observe(self, now_s, jtc, events, executing):
        self.log.append(("events.observe", now_s, jtc, list(events), executing))

    def loop(self, state, fields, now_s) -> None:
        self.log.append(("events.loop", state, dict(fields), now_s))

    def __getattr__(self, name: str):
        raise AssertionError(f"run_period reached for events.{name}: the records are written to, never read")


class LoudEvents(FakeEvents):
    """Records that answer back and say the run is over: nothing of it may reach the tree or the result."""

    finished = stopping = True
    stop_reason = outcome = "the records say stop"
    picks = [{"outcome": "fail"}]
    stats = {"successes": 99}

    def observe(self, now_s, jtc, events, executing):
        super().observe(now_s, jtc, events, executing)
        return SimpleNamespace(stop_requested=True, stop_reason="the records say stop", finished=True)

    def loop(self, state, fields, now_s):
        super().loop(state, fields, now_s)
        return "stop"


class RecordingBoard(MutableMapping):
    """The tree's root blackboard: every write is logged, as the loop's ("publish") or as a leaf's ("leaf.write")."""

    def __init__(self, log: list, values: dict) -> None:
        self.log, self.values, self.in_tick = log, dict(values), False

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value) -> None:
        self.log.append(("leaf.write" if self.in_tick else "publish", key, value))
        self.values[key] = value

    def __delitem__(self, key) -> None:
        del self.values[key]

    def __iter__(self):
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


class FakeTree:
    """A tree controller as run_period takes one: `tick_once()`, a `blackboard`, and `halt()`. `leaf(tree)` is the
    whole tree: it reads and writes the blackboard, may submit to the controller, and answers the root's status."""

    def __init__(self, log: list, leaf=None, board: dict | None = None) -> None:
        self.log = log
        self.blackboard = RecordingBoard(log, {"executing": Executing(), **(board or {})})
        self.leaf = leaf or (lambda tree: "RUNNING")
        self.ticks = self.halts = 0

    @property
    def tick(self) -> int:
        """The number of the tick that is running (0 = the first)."""
        return self.ticks - 1

    def tick_once(self) -> str:
        self.log.append(("tree.tick_once",))
        self.ticks += 1
        self.blackboard.in_tick = True
        try:
            return self.leaf(self)
        finally:
            self.blackboard.in_tick = False

    def halt(self) -> None:
        self.log.append(("tree.halt",))
        self.halts += 1


class FakeCell:
    """One cell on recording fakes: every call any part gets is in `log`, in the order it happened."""

    def __init__(self, *, leaf=None, camera: bool = True, monitor: bool = True, steps_clock: bool = True,
                 events=FakeEvents, board: dict | None = None) -> None:
        self.log: list[tuple] = []
        self.clock = Clock()
        self.hw = FakeHw(self.log, self.clock, steps_clock=steps_clock)
        self.jtc = FakeController(self.log)
        self.camera = FakeCamera(self.log) if camera else None
        self.monitor = FakeGraspMonitor(self.log) if monitor else None
        self.events = events(self.log)
        self.wiring = wiring_of(hw=self.hw, jtc=self.jtc, camera=self.camera, events=self.events,
                                grasp_monitor=self.monitor, clock=self.clock)
        self.tree = FakeTree(self.log, leaf, board)
        self.memory = bt_loop().LoopMemory()
        self.results: list = []
        self.periods = 0

    def period(self, **inputs):
        self.log.append(("period", self.periods))
        self.periods += 1
        result = bt_loop().run_period(self.wiring, self.tree, dt_s=DT, memory=self.memory, **inputs)
        if not self.hw.steps_clock:
            self.clock.now += DT  # this cell's harness moves its clock after the call
        self.results.append(result)
        return result

    def run(self, periods: int, **inputs) -> list:
        return [self.period(**inputs) for _ in range(periods)]

    def calls(self, period: int) -> list[tuple]:
        """Every call of one period, in order."""
        start = self.log.index(("period", period)) + 1
        end = self.log.index(("period", period + 1)) if ("period", period + 1) in self.log else len(self.log)
        return self.log[start:end]

    def names(self, period: int) -> list[str]:
        """The calls of one period by name; the loop's blackboard writes read as one "publish"."""
        names: list[str] = []
        for call in self.calls(period):
            if call[0] == "publish" and names and names[-1] == "publish":
                continue
            names.append(call[0])
        return names

    def entries(self, what: str) -> list[tuple]:
        return [call for call in self.log if call[0] == what]

    def published(self, period: int) -> dict:
        """What the loop wrote to the blackboard in one period: key -> value. A key written twice fails here."""
        written: dict = {}
        for call in self.calls(period):
            if call[0] == "publish":
                assert call[1] not in written, f"period {period}: {call[1]!r} was written twice"
                written[call[1]] = call[2]
        return written


def segment(name: str) -> MotionSegment:
    """A segment a leaf hands the controller, as `SubmitTrajectory` names it on the executing port."""
    trajectory = JointTrajectory(t=np.array([0.0, DT]), joint_names=JOINTS, positions=np.zeros((2, 2)),
                                 velocities=np.zeros((2, 2)))
    return MotionSegment(name=name, kind="ready", trajectory=trajectory, stages=(("return", 0.0, DT),),
                         ends_at="ready")


# ------------------------------------------------------------------------------------------------ 1: the order


def test_1_every_period_calls_each_part_once_in_the_fixed_order():
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 2:
            cell.jtc.run("move", ticks=3)  # a period with a submit in it has the same order
        return "RUNNING"

    cell.tree.leaf = leaf
    cell.run(6)
    for period in range(6):
        assert cell.names(period) == PERIOD_ORDER, f"period {period}"


def test_a_cell_without_a_camera_or_a_grasp_monitor_runs_the_same_period_without_them():
    """Left to the builder: bam_pick_worlds' kinematic world wires neither. No monitor publishes no status, which
    the trees read as held."""
    cell = FakeCell(camera=False, monitor=False)
    cell.run(3)
    for period in range(3):
        assert cell.names(period) == [name for name in PERIOD_ORDER
                                      if name not in ("camera.service", "grasp_monitor.update")]
        assert cell.published(period)["grasp_status"] is None


# ------------------------------------------------------------------------------------------------ 2: state=


def test_2_a_state_the_cell_has_already_read_is_used_and_hw_is_not_read():
    cell = FakeCell()
    given = [joint_state((0.1 * period, 0.0)) for period in range(4)]
    for state in given:
        cell.period(state=state)
    assert cell.hw.reads == 0 and cell.entries("hw.read") == []
    for period, state in enumerate(given):
        assert cell.names(period) == PERIOD_ORDER[1:], f"period {period}"
        assert cell.published(period)["state"] is state
        assert cell.entries("grasp_monitor.update")[period][1] is state
        assert cell.entries("jtc.tick")[period][1] is state
        assert cell.results[period].state is state


# ------------------------------------------------------------------------------------------------ 3: the blackboard


def test_3_the_six_loop_keys_are_written_once_before_the_tick_and_hold_this_periods_values():
    cell = FakeCell()
    read_by_the_leaf: list[dict] = []

    def leaf(tree):
        read_by_the_leaf.append({key: tree.blackboard[key] for key in LOOP_KEYS})
        if tree.tick == 2:
            cell.jtc.run("move", ticks=4)
        return "RUNNING"

    cell.tree.leaf = leaf
    snapshot_differs_after_the_tick = 0
    for period in range(8):
        start_s = cell.clock.now
        before = jtc_status(cell.jtc, dt_s=DT, now_s=start_s)  # the controller before this period's tick
        cell.period()
        names = [call[0] for call in cell.calls(period)]
        ticked_at = names.index("tree.tick_once")
        assert names[:ticked_at].count("publish") == 6 and "publish" not in names[ticked_at:], f"period {period}"
        published = cell.published(period)
        assert sorted(published) == sorted(LOOP_KEYS)
        assert published["state"] is cell.hw.last_read
        assert published["grasp_status"] == Verdict(period + 1)
        assert isinstance(published["jtc"], JtcStatus) and published["jtc"] == before
        assert published["jtc"].stamp_s == start_s and published["jtc"].dt_s == DT
        assert isinstance(published["executing"], Executing)
        assert published["stop_requested"] is False and published["stop_reason"] == ""
        # a leaf that reads {jtc} in this tick reads that snapshot, taken before the controller's tick
        assert all(read_by_the_leaf[period][key] is published[key] for key in LOOP_KEYS)
        after = jtc_status(cell.jtc, dt_s=DT, now_s=start_s)
        snapshot_differs_after_the_tick += published["jtc"] != after
    assert snapshot_differs_after_the_tick >= 4, "the controller never moved on: the snapshot was not put to the test"


def test_executing_is_rebuilt_each_period_from_the_names_the_controller_gives():
    """Left to the builder (DESIGN 5.1: "active / pending as the controller names them"): the port is what the
    leaves left on it (a submit or a cancel inside the last tick), looked up by the names the controller itself
    gives now. A pending trajectory the controller dropped is gone from it."""
    cell = FakeCell()
    first, second = segment("first"), segment("second")

    def leaf(tree):
        board = tree.blackboard
        if tree.tick == 0:
            assert cell.jtc.run("first", ticks=9).accepted
            board["executing"] = Executing(active=board["executing"].active, pending=first)  # SubmitTrajectory's write
        if tree.tick == 2:
            assert cell.jtc.run("second", ticks=3, after_ticks=50).accepted
            board["executing"] = Executing(active=board["executing"].active, pending=second)
        return "RUNNING"

    cell.tree.leaf = leaf
    cell.run(4)
    cell.jtc.cancel_pending()  # somebody else dropped the pending trajectory
    cell.run(1)
    seen = [cell.published(period)["executing"] for period in range(5)]
    assert seen[0] == Executing(None, None)
    assert seen[1].active is first and seen[1].pending is None  # the controller started it in period 0
    assert seen[2].active is first and seen[2].pending is None
    assert seen[3].active is first and seen[3].pending is second
    assert seen[4].active is first and seen[4].pending is None


# ------------------------------------------------------------------------------------------------ 4: same period


def test_4_a_trajectory_submitted_in_the_tree_tick_is_commanded_in_the_same_period():
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 3:
            cell.jtc.run("move", ticks=4)
        return "RUNNING"

    cell.tree.leaf = leaf
    results = cell.run(6)
    written = [call[1] for call in cell.entries("hw.write")]
    assert written[2] == Command("hold", 0)
    assert written[3] == Command("move", 0), "the move's first sample is written in the period it was submitted in"
    assert written[4] == Command("move", 1)
    assert all(result.command is command for result, command in zip(results, written, strict=True))


# ------------------------------------------------------------------------------------------------ 5: R2


def test_5_a_tree_tick_that_raises_ends_the_tree_and_the_controller_runs_to_rest():
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 1:
            cell.jtc.run("move", ticks=8)
        if tree.tick == 3:
            raise ValueError("scripted: a leaf fell over")
        return "RUNNING"

    cell.tree.leaf = leaf
    results = cell.run(14)  # the exception does not leave run_period
    # the tree: ticked in periods 0..3, halted once, never ticked or written to again
    assert cell.tree.ticks == 4 and cell.tree.halts == 1
    assert [result.tree_ticked for result in results] == [True] * 4 + [False] * 10
    failing = [call[0] for call in cell.calls(3)]
    assert "publish" not in failing[failing.index("tree.tick_once"):]
    for period in range(4, 14):
        names = [name for name in cell.names(period) if name != "events.loop"]
        assert "tree.tick_once" not in names and "publish" not in names, f"period {period}"
        # ... while the controller is still ticked and written, and the records still told, every period
        assert names == [name for name in PERIOD_ORDER if name not in ("publish", "tree.tick_once")]
    # the arm finishes the move it was given: its 8 samples in periods 1..8, undisturbed, then the hold
    written = [call[1] for call in cell.entries("hw.write")]
    assert written[1:9] == [Command("move", sample) for sample in range(8)]
    assert written[9:] == [Command("move", 7)] * 5
    # the error is on the result from the period it happened in; the run is over once the controller rests
    assert [result.error for result in results[:3]] == ["", "", ""]
    assert all("ValueError" in result.error and "a leaf fell over" in result.error for result in results[3:])
    assert [result.finished for result in results] == [False] * 8 + [True] * 6
    assert all(result.stop_reason == "leaf_error" and result.root_status == "FAILURE" for result in results[3:])
    # the records are told once why the run stopped, and once that it ended
    told = [(cell.log.index(call), call[1], call[2]["reason"]) for call in cell.entries("events.loop")]
    assert [(state, reason) for _, state, reason in told] == [("stop", "leaf_error"), ("finished", "leaf_error")]
    assert cell.log.index(("period", 3)) < told[0][0] < cell.log.index(("period", 4))
    assert cell.log.index(("period", 8)) < told[1][0] < cell.log.index(("period", 9))


def test_a_tree_that_raises_with_the_controller_at_rest_ends_the_run_in_that_period():
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 2:
            raise RuntimeError("scripted")
        return "RUNNING"

    cell.tree.leaf = leaf
    results = cell.run(4)
    assert [result.finished for result in results] == [False, False, True, True]
    assert "scripted" in results[2].error and cell.tree.ticks == 3


def test_a_leaf_error_the_engine_left_on_the_blackboard_ends_the_tree_like_an_exception():
    """Left to the builder (DESIGN 5.1 names it; ruling R2: "an exception never rides out of a tick silently"):
    robot_bt's engine, ticking with a wiring table, does not raise when a leaf does. It fails that leaf and writes
    `last_error` on the root blackboard, and a root that absorbs the failure answers RUNNING. A `last_error` written
    during the tick is therefore the exception; one that was there before the run is not."""
    cell = FakeCell(board={"last_error": "left over from an earlier run"})

    def leaf(tree):
        if tree.tick == 1:
            cell.jtc.run("move", ticks=5)
        if tree.tick == 2:
            tree.blackboard["last_error"] = "RecordDecision: KeyError: 'plan'"
        return "RUNNING"  # a ForceSuccess swallowed the failed leaf

    cell.tree.leaf = leaf
    results = cell.run(8)
    assert cell.tree.ticks == 3 and cell.tree.halts == 1
    assert [result.error for result in results[:2]] == ["", ""]
    assert all(result.error == "RecordDecision: KeyError: 'plan'" for result in results[2:])
    assert [result.finished for result in results] == [False] * 5 + [True] * 3
    assert results[-1].stop_reason == "leaf_error" and results[-1].root_status == "FAILURE"


class Interrupt(BaseException):
    """Stands for Ctrl-C: not an Exception."""


def test_a_base_exception_out_of_the_tree_tick_is_never_caught():
    cell = FakeCell()
    interrupt = Interrupt()

    def leaf(tree):
        if tree.tick == 2:
            raise interrupt
        return "RUNNING"

    cell.tree.leaf = leaf
    with pytest.raises(Interrupt) as caught:
        cell.run(5)
    assert caught.value is interrupt and cell.periods == 3


def test_a_halt_that_raises_does_not_keep_the_controller_from_being_ticked():
    """Left to the builder: the tree that will not be ticked again is halted (a leaf left RUNNING is a planner call
    nobody watches). If that halt raises, the error is kept and the period goes on."""
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 0:
            cell.jtc.run("move", ticks=4)
        if tree.tick == 1:
            raise ValueError("scripted: a leaf fell over")
        return "RUNNING"

    def halt():
        raise RuntimeError("scripted: the halt fell over too")

    cell.tree.leaf, cell.tree.halt = leaf, halt
    results = cell.run(5)  # neither exception leaves run_period
    assert "a leaf fell over" in results[1].error and "the halt fell over too" in results[1].error
    assert cell.tree.ticks == 2 and cell.jtc.ticks == 5 and cell.hw.writes == 5
    assert [result.finished for result in results] == [False, False, False, True, True]


def test_a_run_that_ends_on_an_aborted_controller_says_aborted():
    """Left to the builder (DESIGN 5.1: the loop "records stop_reason aborted"): the tree answers FAILURE on an
    aborted controller (its own guard); the run is over at once, since an aborted controller holds, and the result
    names the abort before any stop that was asked for. The records see the abort themselves, in observe."""
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 0:
            cell.jtc.run("move", ticks=20)
        return "FAILURE" if tree.blackboard["jtc"].status == "aborted" else "RUNNING"

    cell.tree.leaf = leaf
    cell.run(2)
    cell.period(stop_requested=True, stop_reason="stop_file")
    cell.jtc.status = "aborted"  # the path tolerance tripped in the last controller tick
    last = cell.period()
    assert [result.stop_reason for result in cell.results] == ["", "", "stop_file", "aborted"]
    assert last.finished and last.root_status == "FAILURE" and last.error == "" and last.write_refusal is None
    assert cell.entries("events.observe")[3][2].status == "aborted"
    assert cell.entries("events.loop") == [] and cell.tree.halts == 0


# ------------------------------------------------------------------------------------------------ 6: the cell's faults


class WorldFault(Exception):
    """A cell's own exception: its world's tolerance fault, a bus trip."""


def test_6_an_exception_from_hw_read_passes_through_before_anything_else_runs():
    cell = FakeCell()
    fault = WorldFault("j1 left its tolerance")
    cell.hw.read_raises[3] = fault
    cell.run(3)
    with pytest.raises(WorldFault) as caught:
        cell.period()
    assert caught.value is fault
    assert cell.names(3) == ["hw.read"], "after a read that raises nothing else runs in that period"
    assert cell.tree.ticks == 3 and cell.jtc.ticks == 3 and cell.monitor.updates == 3


def test_6_an_exception_from_hw_write_passes_through_and_the_events_stay_in_the_controller():
    cell = FakeCell()
    fault = WorldFault("the bus tripped")
    cell.hw.write_raises[2] = fault

    def leaf(tree):
        if tree.tick == 2:
            cell.jtc.refuse_next = "in_the_past"
            cell.jtc.run("late", ticks=3)  # refused: an event of this period
        return "RUNNING"

    cell.tree.leaf = leaf
    cell.run(2)
    with pytest.raises(WorldFault) as caught:
        cell.period()
    assert caught.value is fault
    assert cell.names(2) == PERIOD_ORDER[:PERIOD_ORDER.index("hw.write") + 1]
    assert cell.jtc.queued == [ControllerEvent("refused", "late")], "an event was drained and then lost"


# ------------------------------------------------------------------------------------------------ 7: a refused write


def refusal_of(kind: str):
    """A refused write as data: the module's own type, or any answer whose `accepted` is False."""
    words = {"reason": "pose_guard", "detail": "j2 would end 40 mm over the belt"}
    return bt_loop().WriteRefusal(**words) if kind == "WriteRefusal" else SimpleNamespace(accepted=False, **words)


@pytest.mark.parametrize("kind", ["WriteRefusal", "any answer with accepted False"])
def test_7_a_write_refused_as_data_ends_the_run_with_its_reason(kind):
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 1:
            cell.jtc.run("move", ticks=10)
        return "RUNNING"

    cell.tree.leaf = leaf
    refusal = refusal_of(kind)
    cell.hw.write_answers[4] = refusal
    results = cell.run(5)  # no exception
    assert [result.finished for result in results] == [False] * 4 + [True]
    assert [result.stop_reason for result in results] == [""] * 4 + ["pose_guard"]
    last = results[4]
    assert last.write_refusal is refusal and last.error == "" and all(r.write_refusal is None for r in results[:4])
    assert last.command is cell.entries("hw.write")[4][1]
    # the period of the refusal still ran in order, and its records were told
    assert cell.names(4)[:len(PERIOD_ORDER)] == PERIOD_ORDER
    told = [(call[1], call[2]["reason"]) for call in cell.entries("events.loop")]
    assert told == [("stop", "pose_guard"), ("finished", "pose_guard")]
    assert cell.tree.halts == 1, "a tree that is RUNNING when the run ends is halted"
    # called again, it does not tick the tree any more
    again = cell.period()
    assert again.finished and cell.tree.ticks == 5 and "tree.tick_once" not in cell.names(5)
    assert len(cell.entries("events.loop")) == 2


def test_7_a_refusal_that_names_no_reason_still_ends_the_run_with_one():
    cell = FakeCell()
    cell.hw.write_answers[1] = SimpleNamespace(accepted=False)
    results = cell.run(2)
    assert results[1].finished and results[1].stop_reason == "write_refused"


def test_7_the_records_are_told_what_the_refusal_said():
    cell = FakeCell()
    cell.hw.write_answers[2] = refusal_of("WriteRefusal")
    cell.run(3)
    stop, finished = cell.entries("events.loop")
    assert (stop[1], stop[2]["reason"], stop[2]["detail"]) == ("stop", "pose_guard", "j2 would end 40 mm over the belt")
    assert (finished[1], finished[2]["reason"]) == ("finished", "pose_guard")
    assert stop[3] == finished[3] == cell.entries("events.observe")[2][1], "stamped with the end of that period"


@pytest.mark.parametrize("answer", [None, True, 0, {"ok": True}, SimpleNamespace(accepted=True, reason="")],
                         ids=["None", "True", "0", "a dict", "accepted True"])
def test_7_any_other_answer_from_hw_write_is_a_write_that_was_taken(answer):
    cell = FakeCell()
    cell.hw.answer = answer
    results = cell.run(4)
    assert all(not result.finished and result.write_refusal is None and result.stop_reason == "" for result in results)
    assert cell.tree.ticks == 4 and cell.entries("events.loop") == []


# ------------------------------------------------------------------------------------------------ the real parts


def accumulated_move(start, goal, samples: int) -> JointTrajectory:
    """A rest-to-rest move sampled every control period, its time axis summed the way the controller's clock sums
    (`t[k] = t[k-1] + DT`), so every tick lands exactly on a sample."""
    times = [0.0]
    for _ in range(samples - 1):
        times.append(times[-1] + DT)
    start, goal = np.array(start, dtype=float), np.array(goal, dtype=float)
    fraction = np.arange(samples) / (samples - 1)
    positions = start + (goal - start) * (3 * fraction**2 - 2 * fraction**3)[:, None]
    velocities = (goal - start) * (6 * fraction - 6 * fraction**2)[:, None] / times[-1]
    velocities[0] = velocities[-1] = 0.0
    return JointTrajectory(t=np.array(times), joint_names=JOINTS, positions=positions, velocities=velocities)


def ready_motion(trajectory: JointTrajectory, name: str) -> ReadyMotion:
    """A motion from rest, as the planning subtree would publish it for `SubmitTrajectory`."""
    duration = float(trajectory.t[-1])
    start = StartState(state=joint_state(trajectory.positions[0]), accel=np.zeros(2), owner="hold", at_s=None,
                       start_s=0.0, bottleneck="arm", stamp_s=0.0)
    move = MotionSegment(name=name, kind="ready", trajectory=trajectory, stages=(("return", 0.0, duration),),
                         ends_at="ready")
    return ReadyMotion(segment=move, valid_for=start)


def real_controller(position=(0.0, 0.0)):
    """robot_controllers' JointTrajectoryController with every cell's settings (ruling R3), built the way a cell
    builds one: on a hold of two samples, so it is `running` until something ticks it through. It counts its ticks."""
    from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

    class Counted(JointTrajectoryController):
        ticks = 0

        def tick(self, state, dt):
            self.ticks += 1
            return super().tick(state, dt)

    hold = JointTrajectory(t=np.array([0.0, 0.02]), joint_names=JOINTS, positions=np.array([position, position]),
                           velocities=np.zeros((2, 2)))
    return Counted(hold, JointTrajectoryConfig(continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2,
                                               start_tolerance_rad=0.05, blend_s=0.0))


class KinematicWorld:
    """A world that steps itself, wrapped as `hw` the way a cell wraps one: read = the measured joints, write = one
    step (the arm is where it was commanded) and one period on the clock."""

    def __init__(self, clock: Clock, position=(0.0, 0.0)) -> None:
        self.clock = clock
        self.position = np.array(position, dtype=float)
        self.reads = self.writes = 0

    def read(self) -> JointState:
        self.reads += 1
        return joint_state(self.position)

    def write(self, command) -> None:
        self.writes += 1
        self.position = np.array(command.position, dtype=float)
        self.clock.now += DT


MOVE_ONCE = """<root BTCPP_format="4">
  <BehaviorTree ID="MoveOnce">
    <Sequence name="MoveOnce">
      <SubmitTrajectory motion="{motion}" jtc="{jtc}" state="{state}" executing="{executing}"
                        submission="{submission}"/>
      <StillMoving jtc="{jtc}" executing="{executing}"/>
    </Sequence>
  </BehaviorTree>
</root>
"""
# The same, with a stock node whose port is read on every tick: a value there that is no number makes the engine
# itself raise out of `tick_once` (it halts the tree first).
MOVE_WATCHED = """<root BTCPP_format="4">
  <BehaviorTree ID="MoveWatched">
    <Sequence name="MoveWatched">
      <SubmitTrajectory motion="{motion}" jtc="{jtc}" state="{state}" executing="{executing}"
                        submission="{submission}"/>
      <RetryUntilSuccessful name="UntilAtRest" num_attempts="{attempts}">
        <StillMoving jtc="{jtc}" executing="{executing}"/>
      </RetryUntilSuccessful>
    </Sequence>
  </BehaviorTree>
</root>
"""


@pytest.fixture(scope="module")
def tree_folder(tmp_path_factory) -> Path:
    """A tree folder with two of the package's own pick leaves (links: the files ticked are the package's) under
    the two trees above."""
    folder = tmp_path_factory.mktemp("move_trees")
    leaves = folder / "skills" / "leaves"
    leaves.mkdir(parents=True)
    for name in ("submit_trajectory.py", "still_moving.py"):
        os.symlink(PACKAGE / "skills" / "leaves" / name, leaves / name)
    trees = folder / "tasks" / "trees"
    trees.mkdir(parents=True)
    (trees / "MoveOnce.xml").write_text(MOVE_ONCE)
    (trees / "MoveWatched.xml").write_text(MOVE_WATCHED)
    return folder


class Wrapped:
    """A leaf's module, wrapped: `before(tick, params)` runs first and may raise; the real leaf then does the work."""

    def __init__(self, leaf, before) -> None:
        self._leaf, self._before, self.ticks = leaf, before, 0

    def tick(self, blackboard, params):
        self.ticks += 1
        self._before(self.ticks - 1, params)
        return self._leaf.module.tick(blackboard, params)


class RealCell:
    """The real controller under the real engine: robot_bt's `Simulator` on one of the trees above, a kinematic
    world as `hw`, and (unless told not to) the hold helper before period 0."""

    def __init__(self, folder: Path, move: JointTrajectory, *, tree_id: str = "MoveOnce", hold_first: bool = True,
                 board: dict | None = None) -> None:
        from robot_behaviour_tree.engine import Simulator
        from robot_behaviour_tree.repo import Repo

        loop = bt_loop()
        self.clock = Clock()
        self.world = KinematicWorld(self.clock, move.positions[0])
        self.jtc = real_controller(move.positions[0])
        self.log: list[tuple] = []
        self.events = FakeEvents(self.log)
        self.wiring = wiring_of(hw=self.world, jtc=self.jtc, camera=None, events=self.events, grasp_monitor=None,
                                clock=self.clock)
        self.motion = ready_motion(move, "move-0")
        self.memory = (loop.hold_until_first_period(self.wiring, self.world.read(), DT) if hold_first
                       else loop.LoopMemory())
        self.sim = Simulator(Repo.load(folder), tree_id, {"motion": self.motion, "executing": Executing(),
                                                          **(board or {})},
                             robot=self.wiring, keep_rows=32, snapshots=False)
        self.results: list = []

    def wrap(self, leaf_id: str, before) -> None:
        def walk(node) -> None:
            if node.leaf is not None and node.leaf.id == leaf_id:
                node.leaf = replace(node.leaf, module=Wrapped(node.leaf, before))
            for child in node.children:
                walk(child)

        walk(self.sim.root)

    def period(self, **inputs):
        result = bt_loop().run_period(self.wiring, self.sim, dt_s=DT, memory=self.memory, **inputs)
        self.results.append(result)
        return result

    def commanded(self) -> tuple[np.ndarray, np.ndarray]:
        """(positions, velocities) of every command so far, one row per period."""
        return (np.array([result.command.position for result in self.results]),
                np.array([result.command.velocity for result in self.results]))


def test_the_real_controller_under_the_real_engine_runs_one_move_through_run_period(tree_folder):
    """Tests 3, 4 and 10 again, on the real parts: a three-node tree (a Sequence over the package's own
    SubmitTrajectory and StillMoving), robot_bt's Simulator, robot_controllers' JointTrajectoryController."""
    move = accumulated_move((0.0, 0.0), (0.3, -0.2), samples=61)
    cell = RealCell(tree_folder, move)
    read_by_the_leaf: list[JtcStatus] = []
    cell.wrap("StillMoving", lambda tick, params: read_by_the_leaf.append(params["jtc"]))
    before, starts = [], []
    while not (cell.results and cell.results[-1].finished):
        before.append((cell.jtc.status, cell.jtc.clock_s, cell.jtc.active_name))
        starts.append(cell.clock.now)
        cell.period()
        assert len(cell.results) < 200, "the run never ended"
    results = cell.results
    assert cell.sim.blackboard["submission"].accepted
    # 4: the move submitted in period 0's tree tick is commanded from its first sample in period 0, sample for sample
    positions, velocities = cell.commanded()
    assert np.array_equal(positions[:61], move.positions) and np.array_equal(velocities[:61], move.velocities)
    assert np.array_equal(positions[61:], move.positions[-1:]) and not velocities[61:].any()
    # the root is RUNNING while the arm moves and SUCCESS in the period after the controller reports done; the run
    # is over in that period, the controller at rest
    assert [result.root_status for result in results] == ["RUNNING"] * 61 + ["SUCCESS"]
    assert [result.finished for result in results] == [False] * 61 + [True]
    assert results[-1].error == "" and results[-1].stop_reason == ""
    assert cell.sim.tick_no == 62 and cell.jtc.ticks == 62 + 1  # one controller tick outside: the hold helper's
    assert cell.world.reads == 62 + 1 and cell.world.writes == 62
    # 3: StillMoving read, in every tick, the controller as it was BEFORE that period's controller tick
    assert [(seen.status, seen.clock_s, seen.active) for seen in read_by_the_leaf] == before
    assert [seen.stamp_s for seen in read_by_the_leaf] == starts and {seen.dt_s for seen in read_by_the_leaf} == {DT}
    assert read_by_the_leaf[0].status == "done" and read_by_the_leaf[1].status == "running"
    # executing: SubmitTrajectory named the move as pending inside period 0; from period 1 the loop names it active
    executing = cell.sim.blackboard["executing"]
    assert executing.active is cell.motion.segment and executing.pending is None
    # 10: the controller's events reached the records once each, in the period they happened in
    observed = [[(event.kind, event.name) for event in call[3]] for call in cell.log if call[0] == "events.observe"]
    assert len(observed) == 62
    assert observed[0] == [("activated", "move-0")] and observed[60] == [("done", "move-0")]
    assert sum(observed, []) == [("activated", "move-0"), ("done", "move-0")]
    assert cell.jtc.drain_events() == []


@pytest.mark.parametrize("fault", ["a leaf raises", "the engine raises"])
def test_5_a_leaf_error_under_the_real_engine_lets_the_real_controller_finish_at_rest(tree_folder, fault):
    move = accumulated_move((0.0, 0.0), (0.3, -0.2), samples=61)
    if fault == "a leaf raises":
        # with a wiring table the engine fails the leaf and writes last_error; tick_once answers FAILURE
        cell = RealCell(tree_folder, move)

        def before(tick, params):
            if tick == 10:
                raise RuntimeError("scripted: a leaf bug")

        cell.wrap("StillMoving", before)
        word = "scripted: a leaf bug"
    else:
        # a stock node's port that is no number: the engine halts the tree and raises out of tick_once
        cell = RealCell(tree_folder, move, tree_id="MoveWatched", board={"attempts": -1})
        word = "num_attempts"
    writes = []
    for period in range(70):
        if fault == "the engine raises" and period == 10:
            cell.sim.blackboard["attempts"] = "many"  # the cell's own write, before the period
        cell.period()
        writes.append(cell.sim.blackboard.sequence)  # how many writes the tree's blackboard has had
    results = cell.results
    assert cell.sim.tick_no == 11, "the tree was ticked after the period its leaf failed in"
    assert [result.tree_ticked for result in results] == [True] * 11 + [False] * 59
    assert len(set(writes[10:])) == 1, "the tree's blackboard was written to after the failing period"
    # the arm finished the move it had been given, sample for sample, and holds its end at rest
    positions, velocities = cell.commanded()
    assert np.array_equal(positions[:61], move.positions) and np.array_equal(velocities[:61], move.velocities)
    assert np.array_equal(positions[61:], np.repeat(move.positions[-1:], 9, axis=0)) and not velocities[61:].any()
    assert cell.jtc.ticks == 70 + 1 and cell.world.writes == 70
    # the error is carried from period 10; the run is over from the period the controller is done in
    assert [result.error for result in results[:10]] == [""] * 10
    assert all(word in result.error for result in results[10:]), results[10].error
    assert [result.finished for result in results] == [False] * 60 + [True] * 10
    assert results[-1].stop_reason == "leaf_error" and results[-1].root_status == "FAILURE"
    told = [(call[1], call[2]["reason"]) for call in cell.log if call[0] == "events.loop"]
    assert told == [("stop", "leaf_error"), ("finished", "leaf_error")]


# ------------------------------------------------------------------------------------------------ 8: the hold helper


def test_8_the_hold_helper_leaves_the_controller_done_at_the_measured_joints(tree_folder):
    loop = bt_loop()
    clock = Clock()
    world = KinematicWorld(clock, (0.2, -0.1))
    jtc = real_controller((0.0, 0.0))  # built somewhere the arm is not
    events_log: list[tuple] = []
    wiring = wiring_of(hw=world, jtc=jtc, camera=None, events=FakeEvents(events_log), grasp_monitor=None, clock=clock)
    assert jtc.status == "running"
    # the measured state may carry more joints, in another order
    state = joint_state((-0.1, 9.0, 0.2), velocity=(0.0, 0.0, 0.0), names=("j2", "other", "j1"))
    memory = loop.hold_until_first_period(wiring, state, DT)
    assert isinstance(memory, loop.LoopMemory) and memory.last_command is None
    assert jtc.status == "done" and jtc.pending is None and jtc.time_remaining_s == 0.0
    assert jtc.ticks == 1, "the helper ticks the controller exactly once"
    assert len(jtc.trajectory) == 1 and tuple(jtc.trajectory.joint_names) == JOINTS  # a ONE-sample hold
    position, velocity, _ = jtc.predicted_state(jtc.clock_s)
    assert np.array_equal(position, (0.2, -0.1)) and not np.any(velocity)
    # nothing else was touched: the world was neither read nor stepped, no event is left, no record was written
    assert (world.reads, world.writes, clock.now) == (0, 0, 0.0)
    assert jtc.drain_events() == [] and events_log == []
    with pytest.raises(LookupError):
        loop.hold_until_first_period(wiring, joint_state((0.2,), velocity=(0.0,), names=("j1",)), DT)


def test_8_after_the_hold_helper_a_start_from_rest_on_period_0_is_accepted_and_not_shifted(tree_folder):
    move = accumulated_move((0.0, 0.0), (0.3, -0.2), samples=61)
    # the control: without the helper the controller is still `running` on the hold it was built on, and the same
    # tree's submit in period 0 is refused
    without = RealCell(tree_folder, move, hold_first=False)
    without.period()
    refused = without.sim.blackboard["submission"]
    assert not refused.accepted and refused.reason == "not_at_rest"
    # with it: accepted in period 0, and tick k commands sample k (no command is shifted by a tick)
    cell = RealCell(tree_folder, move)
    first = cell.period()
    assert cell.sim.blackboard["submission"].accepted
    assert np.array_equal(first.command.position, move.positions[0])
    assert np.array_equal(first.command.velocity, move.velocities[0])
    for sample in range(1, 61):
        result = cell.period()
        assert np.array_equal(result.command.position, move.positions[sample]), f"period {sample}"
    assert cell.jtc.status == "done"


class StubbornController:
    """A controller that will not take the start-up hold (`refuses`), or takes it and is not done after one tick."""

    status, pending = "running", None
    trajectory = SimpleNamespace(joint_names=JOINTS)

    def __init__(self, refuses: bool) -> None:
        self.refuses, self.ticks = refuses, 0

    def submit(self, trajectory, *, at_s=None, name="", measured=None) -> Answer:
        return Answer(False, "bad_trajectory", "scripted") if self.refuses else Answer(True)

    def tick(self, state, dt):
        self.ticks += 1
        return Command("hold", 0), {}

    def drain_events(self) -> list:
        return []


@pytest.mark.parametrize("refuses", [True, False], ids=["the hold is refused", "not done after one tick"])
def test_8_the_hold_helper_raises_when_the_controller_will_not_be_done(refuses):
    """Left to the builder: a start-up that cannot leave the controller done is a wiring mistake, said before
    period 0 instead of as a first pick refused `not_at_rest`."""
    jtc = StubbornController(refuses)
    wiring = wiring_of(hw=None, jtc=jtc, camera=None, events=FakeEvents([]), grasp_monitor=None, clock=Clock())
    with pytest.raises(RuntimeError) as caught:
        bt_loop().hold_until_first_period(wiring, joint_state((0.0, 0.0)), DT)
    assert ("bad_trajectory" in str(caught.value)) is refuses
    assert jtc.ticks == (0 if refuses else 1)


# ------------------------------------------------------------------------------------------------ 9: same bytes; memory


class Shuttle:
    """A scripted tree for the real controller: whenever the controller rests it submits the next move from rest
    (there, back, there, ...), reading nothing but the blackboard the loop wrote."""

    def __init__(self, wiring: CellWiring, moves: list[JointTrajectory]) -> None:
        self.wiring, self.moves, self.sent = wiring, moves, 0
        self.blackboard: dict = {"executing": Executing()}

    def tick_once(self) -> str:
        status = self.blackboard["jtc"]
        if status.status == "done" and status.pending is None:
            move = self.moves[self.sent % len(self.moves)]
            answer = self.wiring.jtc.submit(move, at_s=None, name=f"move-{self.sent}",
                                            measured=self.blackboard["state"])
            assert answer.accepted, answer
            self.sent += 1
        return "RUNNING"


def shuttle_run(periods: int):
    loop = bt_loop()
    clock = Clock()
    world = KinematicWorld(clock)
    wiring = wiring_of(hw=world, jtc=real_controller(), camera=None, events=FakeEvents([]), grasp_monitor=None,
                       clock=clock)
    there, back = accumulated_move((0.0, 0.0), (0.4, -0.3), 126), accumulated_move((0.4, -0.3), (0.0, 0.0), 91)
    tree = Shuttle(wiring, [there, back])
    memory = loop.hold_until_first_period(wiring, world.read(), DT)
    commands, answers = [], []
    for _ in range(periods):
        result = loop.run_period(wiring, tree, dt_s=DT, memory=memory)
        commands.append(np.concatenate([result.command.position, result.command.velocity]))
        answers.append((result.root_status, result.tree_ticked, result.stop_reason, result.finished, result.error))
    return np.array(commands), answers, tree.sent


def test_9_two_runs_of_2000_periods_on_the_same_inputs_command_the_same_bytes():
    first_commands, first_answers, first_sent = shuttle_run(2000)
    second_commands, second_answers, second_sent = shuttle_run(2000)
    assert first_commands.shape == (2000, 4) and first_sent == second_sent >= 15, "the arm barely moved"
    assert np.ptp(first_commands[:, 0]) > 0.39
    assert first_commands.tobytes() == second_commands.tobytes()
    assert first_answers == second_answers


class QuietController:
    """A controller at rest that keeps nothing: the same command object every tick."""

    status, clock_s, time_remaining_s, active_name, pending = "done", 0.0, 0.0, "hold", None
    trajectory = SimpleNamespace(joint_names=JOINTS)
    command = Command("hold", 0)
    no_events: tuple = ()

    def tick(self, state, dt):
        return self.command, {}

    def drain_events(self):
        return self.no_events


class QuietCell:
    """Every part a no-op that keeps nothing, so whatever stays allocated after a period is run_period's own."""

    def __init__(self) -> None:
        clock = self.clock = Clock()
        state = joint_state((0.0, 0.0))

        def write(command) -> None:
            clock.now += DT

        quiet = lambda *args: None  # noqa: E731
        self.wiring = wiring_of(hw=SimpleNamespace(read=lambda: state, write=write), jtc=QuietController(),
                                camera=SimpleNamespace(service=quiet),
                                events=SimpleNamespace(observe=quiet, loop=quiet),
                                grasp_monitor=SimpleNamespace(update=quiet), clock=clock)
        self.tree = SimpleNamespace(blackboard={"executing": Executing()}, tick_once=lambda: "RUNNING")
        self.memory = bt_loop().LoopMemory()

    def period(self):
        return bt_loop().run_period(self.wiring, self.tree, dt_s=DT, memory=self.memory)


# Measured on the throwaway module, 2026-12-02: 1,184 bytes kept and a peak of 1,816 (one period's own values).
# One leaked pointer a period would be 160,000 bytes.
KEPT_BYTES = 4 * 1024  # what may still be allocated after 20,000 periods, over what was before them
PEAK_BYTES = 8 * 1024  # the most that may be allocated at any one moment in them


def test_9_twenty_thousand_periods_keep_no_memory():
    cell = QuietCell()
    for _ in range(500):
        cell.period()  # whatever is allocated once (caches, the first results) is allocated here
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        for _ in range(20_000):
            cell.period()
        after, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert after - before < KEPT_BYTES, f"{after - before} bytes stayed allocated after 20,000 periods"
    assert peak - before < PEAK_BYTES, f"the allocation peak grew by {peak - before} bytes over 20,000 periods"


# ------------------------------------------------------------------------------------------------ 10: the records


def scripted_events_cell(events=FakeEvents) -> FakeCell:
    cell = FakeCell(events=events)

    def leaf(tree):
        if tree.tick == 1:
            cell.jtc.refuse_next = "in_the_past"
            cell.jtc.run("late", ticks=3)  # refused inside the tree tick
        if tree.tick == 2:
            cell.jtc.run("first", ticks=3)  # activated by this period's controller tick, done two periods later
        if tree.tick == 5:
            cell.jtc.run("second", ticks=4, after_ticks=40)
        if tree.tick == 6:
            cell.jtc.run("third", ticks=2)  # replaces the waiting one; activated in the same period
        return "RUNNING"

    cell.tree.leaf = leaf
    return cell


def test_10_the_records_get_each_controller_event_once_in_the_period_it_happened_in():
    cell = scripted_events_cell()
    for period in range(10):
        cell.period()
        assert cell.jtc.queued == [], f"period {period} left events in the controller"
    observed = [call[3] for call in cell.entries("events.observe")]
    assert [[(event.kind, event.name) for event in events] for events in observed] == [
        [], [("refused", "late")], [("activated", "first")], [], [("done", "first")], [],
        [("replaced", "second"), ("activated", "third")], [("done", "third")], [], []]
    # once each, in order: the very objects the controller queued, none lost and none twice
    delivered = [event for events in observed for event in events]
    assert len(delivered) == len(cell.jtc.emitted) == 6
    assert all(got is queued for got, queued in zip(delivered, cell.jtc.emitted, strict=True))
    assert cell.jtc.drains == 10 and len(observed) == 10


def describe(value):
    """A published value as something two cells can be compared on."""
    if isinstance(value, JointState):
        return tuple(value.position)
    if isinstance(value, Executing):
        return tuple(part.name if part is not None else None for part in (value.active, value.pending))
    return value


def test_10_nothing_the_tree_is_given_and_nothing_in_the_result_comes_from_the_records():
    def run(events):
        cell = scripted_events_cell(events)
        results = [cell.period(stop_requested=period >= 7, stop_reason="stop_file") for period in range(10)]
        published = [(call[1], describe(call[2])) for call in cell.entries("publish")]
        answers = [(result.root_status, result.tree_ticked, result.command, result.stop_reason, result.finished,
                    result.error, result.write_refusal) for result in results]
        return published, answers, cell.tree.ticks

    silent, loud = run(FakeEvents), run(LoudEvents)
    assert silent == loud and silent[2] == 10
    assert all(not answer[4] for answer in silent[1]), "the records ended a run"


@pytest.mark.parametrize("steps_clock", [True, False], ids=["the world steps the clock in write",
                                                            "the harness moves the clock after the call"])
def test_the_records_are_given_the_end_of_the_period(steps_clock):
    """Left to the builder (DESIGN 5.1: the fold runs after the write, on the time after it): the records get the
    loop time at the END of the period, the controller's status AFTER its tick, and the executing port as the tree
    tick left it. The time is the cell's clock after the write; a clock the harness moves only after the call reads
    as one period on."""
    cell = FakeCell(steps_clock=steps_clock)
    moving = segment("move")

    def leaf(tree):
        if tree.tick == 1:
            cell.jtc.run("move", ticks=4)
            tree.blackboard["executing"] = Executing(active=None, pending=moving)
        return "RUNNING"

    cell.tree.leaf = leaf
    for period in range(6):
        start_s = cell.clock.now
        cell.period()
        _, now_s, status, _, executing = cell.entries("events.observe")[period]
        assert now_s == start_s + DT == cell.clock.now, f"period {period}"
        assert status == jtc_status(cell.jtc, dt_s=DT, now_s=now_s)
        assert executing is cell.tree.blackboard["executing"]
    # period 1: the tree saw the hold; the records see the move the controller started in that period
    assert cell.published(1)["jtc"].active == "hold"
    assert cell.entries("events.observe")[1][2].active == "move"
    assert cell.entries("events.observe")[1][4].pending is moving


def test_the_grasp_monitor_is_given_the_state_the_last_command_and_the_cells_signals():
    """Left to the builder (bt_parts.GraspMonitor.update(state, command, signals, now_s)): `command` is what was
    handed to hw.write in the period before (None before the first write); `signals` is what the cell passes
    (the rig's claw stall), an empty mapping when it passes none."""
    cell = FakeCell()
    signals = {"claw_stall_rad": 0.03}
    starts = []
    for inputs in ({}, {"signals": signals}, {}):
        starts.append(cell.clock.now)
        cell.period(**inputs)
    updates, written = cell.entries("grasp_monitor.update"), [call[1] for call in cell.entries("hw.write")]
    assert [update[2] for update in updates][0] is None
    assert updates[1][2] is written[0] and updates[2][2] is written[1]
    assert updates[1][3] is signals and dict(updates[0][3]) == {} and dict(updates[2][3]) == {}
    assert [update[4] for update in updates] == starts
    assert [update[5] for update in updates] == [cell.published(period)["grasp_status"] for period in range(3)]
    assert [call[1] for call in cell.entries("camera.service")] == starts


# ------------------------------------------------------------------------------------------------ what ends a run


def test_a_stop_request_is_latched_with_its_first_reason():
    """Left to the builder (the IsStopRequested leaf: "latched (once true it stays true)")."""
    cell = FakeCell()
    asked = [(False, ""), (False, "ignored"), (True, "stop_file"), (False, ""), (True, "time_cap"), (False, "")]
    results = [cell.period(stop_requested=stop, stop_reason=reason) for stop, reason in asked]
    assert [cell.published(period)["stop_requested"] for period in range(6)] == [False, False, True, True, True, True]
    assert [cell.published(period)["stop_reason"] for period in range(6)] == ["", ""] + ["stop_file"] * 4
    assert [result.stop_reason for result in results] == ["", ""] + ["stop_file"] * 4
    assert not any(result.finished for result in results), "a stop request ends nothing by itself: the tree winds down"


def test_a_root_that_answers_ends_the_tree_and_the_run_is_over_once_the_controller_rests_with_nothing_waiting():
    """Left to the builder: a root that answers SUCCESS or FAILURE is not ticked again (the engine would start it
    afresh), the controller is, and `finished` waits for it to be done with nothing pending."""
    cell = FakeCell()

    def leaf(tree):
        if tree.tick == 0:
            cell.jtc.run("first", ticks=2)
        if tree.tick == 1:
            cell.jtc.run("second", ticks=2, after_ticks=4)  # accepted, waiting for its start time
        return "SUCCESS" if tree.tick == 2 else "RUNNING"

    cell.tree.leaf = leaf
    results = cell.run(8)
    assert cell.tree.ticks == 3 and cell.tree.halts == 0
    assert [result.root_status for result in results] == ["RUNNING", "RUNNING"] + ["SUCCESS"] * 6
    assert [result.tree_ticked for result in results] == [True] * 3 + [False] * 5
    # period 1: "first" is done but "second" waits; it starts in period 4 and is done in period 5
    assert [result.finished for result in results] == [False] * 5 + [True] * 3
    assert [call[1] for call in cell.entries("hw.write")][4:6] == [Command("second", 0), Command("second", 1)]
    assert all(result.error == "" and result.stop_reason == "" for result in results)
    assert cell.entries("events.loop") == [], "a tree's own end is recorded by the tree, not by the loop"


def test_two_cells_in_one_process_share_nothing():
    def raises_on_2(tree):
        if tree.tick == 2:
            raise RuntimeError("scripted")
        return "RUNNING"

    broken, healthy = FakeCell(leaf=raises_on_2), FakeCell()
    for _ in range(6):
        broken.period(stop_requested=True, stop_reason="only the broken cell was asked to stop")
        healthy.period()
    assert broken.tree.ticks == 3 and healthy.tree.ticks == 6
    last = healthy.results[-1]
    assert last.error == "" and last.stop_reason == "" and not last.finished
    assert healthy.published(5)["stop_requested"] is False
    # and the module itself holds nothing that could carry from one period, or one cell, to the next
    kept = {name: type(value).__name__ for name, value in vars(bt_loop()).items()
            if not name.startswith("__") and isinstance(value, (list, dict, set, bytearray, collections.deque))}
    assert kept == {}


def test_the_module_names_the_blackboard_keys_it_owns():
    """So a cell's builder, or a view of the tree, can tell the loop's entries from the cell's own."""
    assert tuple(bt_loop().LOOP_KEYS) == LOOP_KEYS


# ------------------------------------------------------------------------------------------------ layering


def test_importing_the_loop_leaves_the_tree_engine_and_robot_controllers_out():
    code = ("import sys; import robot_skills.pick_loop.bt_loop; "
            "bad = [module for module in sys.modules if module.split('.')[0] in ('robot_controllers', 'robot_bt')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    # the check can fail: the same probe sees a module once it is imported
    done = subprocess.run([sys.executable, "-c", "import robot_bt; " + code], capture_output=True, text=True)
    assert done.returncode == 1 and "robot_bt" in done.stdout


# ------------------------------------------------------------------------------------------------ handoff=None stays as it is
# Stage 2 (TWO_LOOPS.md 4.1, 7.3): `run_period` gains the two-loop path behind `handoff=`. Without a hand-off it is
# the period above, whatever else is passed: R2's "an exception ends the run" and R15's "a refused write ends the run"
# hold, `planning` is never touched, and `stop_on_error` changes nothing.


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError(f"run_period(handoff=None) reached for planning.{name}")


@pytest.mark.parametrize("stop_on_error", [False, True])
def test_without_a_hand_off_an_exception_still_ends_the_run_and_planning_is_never_touched(stop_on_error):
    def leaf(tree):
        if tree.tick == 1:
            raise ValueError("a leaf fell over")
        return "RUNNING"

    cell = FakeCell(leaf=leaf)
    results = [bt_loop().run_period(cell.wiring, cell.tree, dt_s=DT, memory=cell.memory, handoff=None,
                                    planning=Untouchable(), stop_on_error=stop_on_error) for _ in range(3)]
    assert results[1].finished and results[1].stop_reason == bt_loop().LEAF_ERROR
    assert cell.tree.ticks == 2


@pytest.mark.parametrize("stop_on_error", [False, True])
def test_without_a_hand_off_a_refused_write_still_ends_the_run(stop_on_error):
    cell = FakeCell()
    cell.hw.write_answers[1] = bt_loop().WriteRefusal("tripped")
    results = [bt_loop().run_period(cell.wiring, cell.tree, dt_s=DT, memory=cell.memory, handoff=None,
                                    planning=Untouchable(), stop_on_error=stop_on_error) for _ in range(3)]
    assert results[1].finished and results[1].stop_reason == "tripped"
    assert type(cell.memory).__name__ == "LoopMemory"
