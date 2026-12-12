"""The two periods of the two loops: thread control's `run_period(..., handoff=...)` and thread planning's
`run_planning_period`, with the hand-off between them (contract TWO_LOOPS.md 3.3, 4.1-4.3; stage 2, tests P1-P7,
P9-P11).

WHY (Zach, 2026-12-02, ruling R18): "we do have like this very small behavior tree that we are running within the
control loop ... But actually ... the higher level behavior trees are ticking at a slower rate". The control loop
ticks ControlTree every period and is the only writer of the controller; the planning loop ticks the pick tree every
N periods; down and up are two latest-value records, each with one writing thread.

The cells here are the committed loop tests' recording fakes (tests/test_pick_bt_loop.py), with two trees: a fake
ControlTree whose one "leaf" plays the rows, and a fake planning tree whose leaf stages requests on the hand-off as
the hand-down leaves do. Every call any part gets is in one log, in order. R20 through the real trees (P8) and the
N = 1 parity oracle (N1) are in tests/test_two_loops_parity.py.
"""

from __future__ import annotations

import time
from collections.abc import MutableMapping
from types import SimpleNamespace

import numpy as np
import pytest
from robot_skills.pick_loop.bt_handoff import ADDRESSED, Handoff, down_key
from robot_skills.pick_loop.bt_types import Answer, LoopFault, PhotoRequest, Request, StartState
from test_pick_bt_loop import (
    DT,
    JOINTS,
    Answer as SubmitAnswerLike,
    Clock,
    FakeController,
    FakeGraspMonitor,
    FakeHw,
    FakeTree,
    joint_state,
    wiring_of,
)

EXECUTE = ADDRESSED[0]
UP_KEYS = ("state", "grasp_status", "jtc", "executing", "outcome", "attempt", "writes_refused", "stop_requested",
           "stop_reason", "recover_fault", "planning_lead_s")


def bt_loop():
    from robot_skills.pick_loop import bt_loop as module

    return module


# ------------------------------------------------------------------------------------------------ the split cell


class LoggingCamera:
    """The camera, on thread control only: service, poll (frames queued by the test), trigger."""

    def __init__(self, log: list) -> None:
        self.log, self.frames, self.triggers = log, [], []

    def service(self, now_s: float) -> None:
        self.log.append(("camera.service", now_s))

    def poll(self):
        self.log.append(("camera.poll",))
        frames, self.frames = self.frames, []
        return frames

    def trigger(self, stamp_s: float, tag: str) -> None:
        self.log.append(("camera.trigger", stamp_s, tag))
        self.triggers.append((stamp_s, tag))


class Events:
    """The records: observe, loop and error calls are logged; nothing is ever read back."""

    def __init__(self, log: list) -> None:
        self.log = log
        self.errors: list[tuple] = []

    def observe(self, now_s, jtc, events, executing):
        self.log.append(("events.observe", now_s))

    def loop(self, state, fields, now_s) -> None:
        self.log.append(("events.loop", state, dict(fields)))

    def error(self, side, error, message, now_s) -> None:
        self.log.append(("events.error", side, message))
        self.errors.append((side, message))


class LoggingHandoff(Handoff):
    def __init__(self, log: list) -> None:
        super().__init__()
        self.log = log

    def begin(self, up) -> None:
        self.log.append(("handoff.begin", None if up is None else up.period))
        super().begin(up)

    def publish_down(self, **kwargs):
        down = super().publish_down(**kwargs)
        self.log.append(("handoff.publish_down", down.tick))
        return down

    def publish_up(self, up) -> None:
        self.log.append(("handoff.publish_up", up.period))
        super().publish_up(up)

    def take_down(self):
        self.log.append(("handoff.take_down",))
        return super().take_down()


class PlanningBoard(MutableMapping):
    """The planning tree's blackboard: the planning period's writes are logged as "planning.publish"."""

    def __init__(self, log: list) -> None:
        self.log, self.values, self.in_tick = log, {}, False

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value) -> None:
        self.log.append(("planning.write" if self.in_tick else "planning.publish", key, value))
        self.values[key] = value

    def __delitem__(self, key) -> None:
        del self.values[key]

    def __iter__(self):
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


class PlanningTree:
    """The pick tree as `run_planning_period` takes it: `leaf(tree)` is the whole tree; it stages requests on the
    hand-off as the hand-down leaves do and answers the root's status."""

    def __init__(self, log: list, handoff: Handoff, leaf=None) -> None:
        self.log, self.handoff = log, handoff
        self.blackboard = PlanningBoard(log)
        self.leaf = leaf or (lambda tree: "RUNNING")
        self.ticks = self.halts = 0
        self.snapshots: list = []  # the up record each tick read (handoff.snapshot)

    def tick_once(self) -> str:
        self.log.append(("planning.tick_once",))
        self.ticks += 1
        self.snapshots.append(self.handoff.snapshot)
        self.blackboard.in_tick = True
        try:
            return self.leaf(self)
        finally:
            self.blackboard.in_tick = False

    def halt(self) -> None:
        self.log.append(("planning.halt",))
        self.halts += 1


class SplitCell:
    """One cell with two loops on one thread: the control period calls the planning period every `every_n`-th period.
    `planning=False` is the rig's shape: the test calls `run_planning_period` itself."""

    def __init__(self, *, control=None, plan=None, every_n: int = 1, planning: bool = True, steps_clock=True,
                 down_max_age_s: float = float("inf"), stop_on_error: bool = False) -> None:
        self.log: list[tuple] = []
        self.clock = Clock()
        self.hw = FakeHw(self.log, self.clock, steps_clock=steps_clock)
        self.jtc = FakeController(self.log)
        self.camera = LoggingCamera(self.log)
        self.monitor = FakeGraspMonitor(self.log)
        self.events = Events(self.log)
        self.handoff = LoggingHandoff(self.log)
        self.wiring = wiring_of(hw=self.hw, jtc=self.jtc, camera=self.camera, events=self.events,
                                grasp_monitor=self.monitor, clock=self.clock, handoff=self.handoff,
                                down_max_age_s=down_max_age_s)
        self.planning_wiring = SimpleNamespace(events=self.events)
        self.tree = FakeTree(self.log, control)
        self.planning_tree = PlanningTree(self.log, self.handoff, plan)
        self.memory = bt_loop().ControlMemory()
        self.planning = (bt_loop().SameThreadPlanning(self.planning_wiring, self.planning_tree, every_n=every_n,
                                                      stop_on_error=stop_on_error) if planning else None)
        self.stop_on_error = stop_on_error
        self.results: list = []
        self.periods = 0

    @property
    def board(self):
        return self.tree.blackboard

    def period(self, **inputs):
        self.log.append(("period", self.periods))
        self.periods += 1
        result = bt_loop().run_period(self.wiring, self.tree, dt_s=DT, memory=self.memory, handoff=self.handoff,
                                      planning=self.planning, stop_on_error=self.stop_on_error, **inputs)
        if not self.hw.steps_clock:
            self.clock.now += DT
        self.results.append(result)
        return result

    def run(self, periods: int, **inputs) -> list:
        return [self.period(**inputs) for _ in range(periods)]

    def calls(self, period: int) -> list[tuple]:
        start = self.log.index(("period", period)) + 1
        end = self.log.index(("period", period + 1)) if ("period", period + 1) in self.log else len(self.log)
        return self.log[start:end]

    def names(self, period: int) -> list[str]:
        names: list[str] = []
        for call in self.calls(period):
            if call[0] in ("publish", "planning.publish") and names and names[-1] == call[0]:
                continue
            names.append(call[0])
        return names


def one_shot(subtree: str, request_id: str, **inputs) -> Request:
    return Request(subtree, request_id, inputs)


def execute(plan_id: str, stopping="false") -> Request:
    return Request(EXECUTE, plan_id, {"plan": SimpleNamespace(id=plan_id), "stopping": stopping,
                                      "decision_lead_ticks": 1})


def answering(log: dict | None = None, *, execute_answers=None, raises_when_due: str = ""):
    """A fake ControlTree: every due row answers SUCCESS (ExecuteGraspMotion: what `execute_answers(period)` says).
    `log[period]` = the rows that were due."""

    def leaf(tree):
        board, period = tree.blackboard, tree.tick
        due = [name for name in ADDRESSED if board.get(down_key(name, "due"))]
        if log is not None:
            log[period] = due
        if raises_when_due and raises_when_due in due:
            raise RuntimeError(f"{raises_when_due} raised after it submitted")
        for name in due:
            status = "SUCCESS" if name != EXECUTE or execute_answers is None else execute_answers(period)
            board[down_key(name, "answer")] = status
        return "RUNNING"

    return leaf


def staging(*requests_by_tick):
    """A fake planning tree that stages, on its k-th tick, the requests `requests_by_tick[k]` (a Request or a tuple);
    after the list it stages nothing."""

    def leaf(tree):
        index = tree.ticks - 1
        if index < len(requests_by_tick):
            requests = requests_by_tick[index]
            for request in requests if isinstance(requests, tuple) else (requests,):
                if request is not None:
                    tree.handoff.stage(request)
        return "RUNNING"

    return leaf


# ------------------------------------------------------------------------------------------------ P1: the order


def test_p1_one_control_period_runs_the_contract_s_one_line_in_order():
    """TWO_LOOPS.md 4.1: read -> camera service + poll -> grasp monitor -> loop keys -> publish up -> [one thread,
    when due: the planning period] -> take down -> tick ControlTree -> jtc.tick -> hw.write -> observe."""
    cell = SplitCell(control=answering(), plan=staging(one_shot("SubmitMotion", "SubmitMotion-1-1")))
    cell.planning_tree.leaf = lambda tree: (tree.handoff.stage(one_shot("SubmitMotion", "SubmitMotion-1-1")),
                                            tree.handoff.stage_trigger(PhotoRequest("photo-1", 0.0)), "RUNNING")[-1]
    cell.run(2)
    assert cell.names(0) == [
        "hw.read", "camera.service", "camera.poll", "grasp_monitor.update", "publish", "handoff.publish_up",
        "planning.publish", "handoff.begin", "planning.tick_once", "handoff.publish_down", "handoff.take_down",
        "publish", "camera.trigger", "publish", "tree.tick_once", "leaf.write", "jtc.tick", "hw.write",
        "jtc.drain_events", "events.observe"]
    # the camera is armed once per tag, and the one-shot is not taken twice
    assert cell.camera.triggers == [(0.0, "photo-1")]
    assert "camera.trigger" not in cell.names(1)


def test_p1_the_rig_s_control_period_runs_no_planning_tick():
    cell = SplitCell(control=answering(), planning=False)
    cell.run(3)
    assert "planning.tick_once" not in [call[0] for call in cell.log]
    assert cell.names(2) == ["hw.read", "camera.service", "camera.poll", "grasp_monitor.update", "publish",
                             "handoff.publish_up", "handoff.take_down", "publish", "tree.tick_once", "jtc.tick",
                             "hw.write", "jtc.drain_events", "events.observe"]


# ------------------------------------------------------------------------------------------------ P2: what goes up


def test_p2_the_up_record_holds_this_period_s_state_and_the_controller_before_this_period_s_tick():
    def control(tree):
        if tree.tick == 0:
            cell.jtc.run("a", 5)
        return "RUNNING"

    cell = SplitCell(control=control)
    cell.run(3)
    first, second, _ = cell.planning_tree.snapshots
    assert first.period == 0 and second.period == 1
    assert first.state is cell.log[[index for index, call in enumerate(cell.log) if call[0] == "jtc.tick"][0]][1]
    # period 0: the planning tick saw the controller holding, before the submit and the tick that started "a"
    assert (first.jtc.active, first.jtc.status, first.jtc.pending) == ("hold", "done", None)
    assert (second.jtc.active, second.jtc.status) == ("a", "running")
    assert first.stamp_s == 0.0 and second.stamp_s == pytest.approx(DT)


# ------------------------------------------------------------------------------------------------ P3: one-shots


def test_p3_a_one_shot_runs_exactly_once_however_long_it_stays_in_down():
    due: dict = {}
    request = one_shot("SubmitMotion", "SubmitMotion-1-1", motion="m")
    cell = SplitCell(control=answering(due), plan=lambda tree: (tree.handoff.stage(request), "RUNNING")[1])
    cell.run(20)
    assert [period for period, rows in due.items() if "SubmitMotion" in rows] == [0]
    assert cell.board[down_key("SubmitMotion", "motion")] == "m"


def test_p3_a_one_shot_is_marked_run_before_the_tick_so_a_row_that_submits_and_raises_is_not_run_again():
    due: dict = {}
    request = one_shot("SubmitMotion", "SubmitMotion-1-1")
    cell = SplitCell(control=answering(due, raises_when_due="SubmitMotion"),
                     plan=lambda tree: (tree.handoff.stage(request), "RUNNING")[1])
    results = cell.run(10)
    assert [period for period, rows in due.items() if "SubmitMotion" in rows] == [0]
    assert cell.memory.run_ids["SubmitMotion"] == "SubmitMotion-1-1"
    assert not any(result.finished for result in results)  # R20: an exception is never an end
    assert [side for side, _ in cell.events.errors] == ["control"]


def test_p3_a_one_shot_row_that_raised_answers_failure_so_its_hand_down_never_waits_for_ever():
    """R20 and TWO_LOOPS 3.3 (checker 2 of stage 2 r3, D1): a one-shot runs once per id, so a row whose tick raised
    is answered FAILURE (it did not do what it was asked); without an answer the planning tree's hand-down would wait
    RUNNING for ever and a stop in WindDown, or Recover, could never finish."""
    request = one_shot("SubmitMotion", "SubmitMotion-1-1")
    cell = SplitCell(control=answering(raises_when_due="SubmitMotion"),
                     plan=lambda tree: (tree.handoff.stage(request), "RUNNING")[1])
    cell.run(4)
    answer = cell.handoff.up.answers.get("SubmitMotion")
    assert answer is not None and (answer.id, answer.status) == ("SubmitMotion-1-1", "FAILURE"), answer


@pytest.mark.parametrize("every_n", [1, 5, 25])
@pytest.mark.parametrize("skipped", [False, True], ids=["every up record", "a rig reading every third"])
def test_p3b_a_one_shot_staged_at_any_phase_is_seen_answered_on_the_first_planning_tick_after_its_run(every_n,
                                                                                                     skipped):
    """Answers persist (TWO_LOOPS.md 3.3, critiques 1 and 16): whatever phase of the planning period the request is
    staged in, and whatever up records a rig's planning thread skips, the first planning tick after the control run
    sees the answer."""
    for phase in range(every_n):
        runs: dict = {}
        cell = SplitCell(control=answering(runs), planning=False)
        request = one_shot("TurnBack", f"TurnBack-{phase}")
        cell.run(phase)  # the phase of the planning period the request is staged in
        reads = 0
        seen_on = None
        read_periods = []  # the period of the up record each planning tick read
        for period in range(phase, phase + 4 * every_n + 6):
            planning_due = (period - phase) % every_n == 0
            if planning_due and (not skipped or reads % 3 == 0 or period == phase):
                up = cell.handoff.up
                read_periods.append(up.period if up is not None else -1)
                cell.handoff.begin(up)
                if period == phase:
                    cell.handoff.stage(request)
                elif seen_on is None and cell.handoff.answer("TurnBack", request.id) is not None:
                    seen_on = read_periods[-1]
                cell.handoff.publish_down(stopping=False)
            if planning_due:
                reads += 1
            cell.period()
        ran_on = next(period for period, rows in runs.items() if "TurnBack" in rows)
        # an answer given in period p is in the up record published from period p + 1 on
        first_after = next(period for period in read_periods if period > ran_on)
        assert seen_on == first_after, (every_n, phase, skipped, ran_on, read_periods)


# ------------------------------------------------------------------------------------------------ P4: the open attempt


@pytest.mark.parametrize("how", ["planning halted", "planning raised", "down empty"])
def test_p4_the_control_loop_keeps_the_open_attempt_until_its_subtree_answers_over(how):
    due: dict = {}

    def plan(tree):
        if tree.ticks == 1:
            tree.handoff.stage(execute("pick-1"))
        elif how == "planning raised":
            raise RuntimeError("the planning tree fell over")
        elif how == "planning halted":
            tree.halt()
        return "RUNNING"

    cell = SplitCell(control=answering(due, execute_answers=lambda period: "FAILURE" if period >= 12 else "SUCCESS"),
                     plan=plan)
    cell.run(20)
    assert [period for period, rows in due.items() if EXECUTE in rows] == list(range(13))
    assert cell.memory.answers[EXECUTE].status == "FAILURE" and cell.memory.answers[EXECUTE].id == "pick-1"


def test_p4_a_new_plan_id_replaces_the_open_attempt():
    plans: list = []

    def control(tree):
        if tree.blackboard.get(down_key(EXECUTE, "due")):
            plans.append(tree.blackboard[down_key(EXECUTE, "plan")].id)
            tree.blackboard[down_key(EXECUTE, "answer")] = "SUCCESS"
        return "RUNNING"

    cell = SplitCell(control=control, plan=staging(execute("pick-1"), execute("pick-1"), execute("pick-2")))
    cell.run(5)
    assert plans == ["pick-1", "pick-1", "pick-2", "pick-2", "pick-2"]


@pytest.mark.parametrize("every_n", [1, 5])
@pytest.mark.parametrize("point,at", [("bottom", 20), ("top", 40), ("release", 60)])
def test_p4b_a_stop_before_a_decision_reaches_the_reaction_table_as_stopping_and_the_decision_keeps_its_period(
        every_n, point, at):
    """The decision is made by the control loop's row at control rate (here: on period `at`), whatever the planning
    loop does; `stopping` is true at the reaction table from the period the planning tick saw the stop (N = 1: that
    period; N > 1: the down record is taken one period after the tick that saw it)."""
    decided: dict = {}
    stopping_by_period: dict = {}

    def control(tree):
        board = tree.blackboard
        if board.get(down_key(EXECUTE, "due")):
            stopping_by_period[tree.tick] = board[down_key(EXECUTE, "stopping")]
            if tree.tick == at:
                decided[point] = (tree.tick, board[down_key(EXECUTE, "stopping")])
            board[down_key(EXECUTE, "answer")] = "SUCCESS"
        return "RUNNING"

    def plan(tree):
        if tree.ticks == 1:
            tree.handoff.stage(execute("pick-1"))
        if tree.blackboard.get("stop_requested"):
            tree.blackboard["winding_down"] = True  # WindDown's first node
        return "RUNNING"

    cell = SplitCell(control=control, plan=plan, every_n=every_n)
    stop_period = at - 1
    for period in range(at + 5):
        cell.period(stop_requested=period >= stop_period, stop_reason="cancelled")
    seen = next(period for period in range(stop_period, at + 5) if period % every_n == 0)
    reaches = seen + (0 if every_n == 1 else 1)
    assert decided[point][0] == at
    assert decided[point][1] == (reaches <= at)
    assert [period for period, stopping in stopping_by_period.items() if stopping] == list(range(reaches, at + 5))


# ------------------------------------------------------------------------------------------------ P5: one up record


def test_p5_a_planning_tick_reads_one_up_record_and_every_key_comes_from_it():
    module = bt_loop()
    seen: list = []

    def plan(tree):
        first = tree.handoff.snapshot
        # the control thread replaces up while this tick runs: nothing of this tick may change
        tree.handoff.publish_up(module.ReportedUp(**{**first.__dict__, "period": 999, "stamp_s": 9.9,
                                                     "writes_refused": True, "stop_requested": True}))
        seen.append((first, tree.handoff.snapshot, {key: tree.blackboard.get(key) for key in UP_KEYS}))
        return "RUNNING"

    cell = SplitCell(control=answering(), planning=False)
    cell.run(2)
    tree = PlanningTree(cell.log, cell.handoff, plan)
    up = cell.handoff.up
    module.run_planning_period(cell.planning_wiring, tree, memory=module.PlanningMemory(), up=up,
                               handoff=cell.handoff, lead_s=0.25)
    ((first, during, keys),) = seen
    assert first is up and during is up
    assert keys == {"state": up.state, "grasp_status": up.grasp_status, "jtc": up.jtc, "executing": up.executing,
                    "outcome": up.outcome, "attempt": up.attempt, "writes_refused": up.writes_refused,
                    "stop_requested": up.stop_requested, "stop_reason": up.stop_reason, "recover_fault": None,
                    "planning_lead_s": 0.25}


def test_p5_no_up_record_means_no_planning_tick():
    module = bt_loop()
    cell = SplitCell(planning=False)
    tree = PlanningTree(cell.log, cell.handoff)
    result = module.run_planning_period(cell.planning_wiring, tree, memory=module.PlanningMemory(), up=None,
                                        handoff=cell.handoff, lead_s=0.0)
    assert result.ticked is False and tree.ticks == 0 and cell.handoff.down is None
    assert "planning.publish" not in [call[0] for call in cell.log]


def test_p5_recover_fault_is_the_oldest_open_fault_not_cleared():
    module = bt_loop()
    cell = SplitCell(planning=False)
    cell.run(1)
    faults = (LoopFault("write_refused", "trip", "", 0.0, "control-1"),
              LoopFault("control_tree_error", "x", "", 0.0, "control-2"))
    up = module.ReportedUp(**{**cell.handoff.up.__dict__, "faults": faults})
    tree = PlanningTree(cell.log, cell.handoff)
    memory = module.PlanningMemory()
    module.run_planning_period(cell.planning_wiring, tree, memory=memory, up=up, handoff=cell.handoff, lead_s=0.0)
    assert tree.blackboard["recover_fault"] == faults[0]
    assert cell.handoff.down.stopping is True  # a fault is open
    tree.blackboard["cleared_fault"] = faults[0]  # ClearFault's output
    module.run_planning_period(cell.planning_wiring, tree, memory=memory, up=up, handoff=cell.handoff, lead_s=0.0)
    assert tree.blackboard["recover_fault"] == faults[1]
    assert cell.handoff.down.cleared_faults == ("control-1",)


# ------------------------------------------------------------------------------------------------ P6: late ticks


def test_p6_a_late_planning_tick_works_on_the_newest_up_record():
    cell = SplitCell(control=answering(), every_n=5)
    cell.run(11)
    assert [snapshot.period for snapshot in cell.planning_tree.snapshots] == [0, 5, 10]


def test_p6_a_timed_submit_made_too_late_is_refused_in_the_past_and_counted_never_a_stop():
    def control(tree):
        board = tree.blackboard
        if board.get(down_key("TurnBack", "due")):
            board["submission"] = SubmitAnswerLike(False, "in_the_past")
            board[down_key("TurnBack", "answer")] = "FAILURE"
        return "RUNNING"

    cell = SplitCell(control=control, plan=staging(one_shot("TurnBack", "TurnBack-1-1")))
    results = cell.run(5)
    assert cell.memory.refused_handovers == 1
    assert cell.memory.answers["TurnBack"].submission.reason == "in_the_past"
    assert not any(result.finished for result in results) and results[-1].stop_reason == ""


# ------------------------------------------------------------------------------------------------ P7: same thread


def test_p7_same_thread_planning_ticks_every_nth_period_and_takes_down_one_period_later_at_n_above_1():
    for every_n, due_on in ((1, 0), (5, 1)):
        due: dict = {}
        cell = SplitCell(control=answering(due), plan=staging(one_shot("SubmitMotion", "SubmitMotion-1-1")),
                         every_n=every_n)
        cell.run(12)
        ticked = [period for period in range(12) if "planning.tick_once" in cell.names(period)]
        assert ticked == list(range(0, 12, every_n))
        assert [period for period, rows in due.items() if "SubmitMotion" in rows] == [due_on]
        assert cell.planning.down_delay_periods == (0 if every_n == 1 else 1)


def test_p7_the_planning_lead_is_zero_on_one_thread_at_n_1_and_one_planning_plus_one_control_period_above():
    module = bt_loop()
    assert module.SameThreadPlanning(None, None, every_n=1).planning_lead_s(DT) == 0.0
    assert module.SameThreadPlanning(None, None, every_n=5).planning_lead_s(DT) == pytest.approx(6 * DT)


# ------------------------------------------------------------------------------------------------ P9: liveness


def test_p9_a_down_record_older_than_its_max_age_takes_nothing_new_forces_stopping_and_goes_up_stalled():
    module = bt_loop()
    due: dict = {}
    cell = SplitCell(control=answering(due), planning=False, down_max_age_s=5 * DT)
    planning_tree = PlanningTree(cell.log, cell.handoff, staging(execute("pick-1")))
    memory = module.PlanningMemory()
    cell.period()
    module.run_planning_period(cell.planning_wiring, planning_tree, memory=memory, up=cell.handoff.up,
                               handoff=cell.handoff, lead_s=0.0)
    cell.run(4)  # the down record ages
    assert all(EXECUTE in due[period] for period in range(1, 5))
    assert cell.board[down_key(EXECUTE, "stopping")] is False
    # a stale down record now carries a new bundle and a one-shot: neither is taken
    cell.handoff.begin(cell.handoff.up)
    cell.handoff.stage(execute("pick-2"))
    cell.handoff.stage(one_shot("SubmitMotion", "SubmitMotion-9-1"))
    stale = cell.handoff.publish_down(stopping=False)
    object.__setattr__(stale, "stamp_s", -1.0)
    cell.run(4)
    assert cell.memory.execute.id == "pick-1" and "SubmitMotion" not in cell.memory.run_ids
    assert cell.board[down_key(EXECUTE, "stopping")] is True
    assert cell.handoff.up.planning_stalled is True
    stalled = [fault for fault in cell.handoff.up.faults if fault.kind == "planning_stalled"]
    assert len(stalled) == 1


# ------------------------------------------------------------------------------------------------ P10: owner check


def test_p10_a_turn_back_planned_on_one_segment_and_submitted_after_another_activated_is_refused_owner_changed(
        tmp_path):
    """TWO_LOOPS.md 3.3 (critique 8): the bottom reaction activates between the hand-down and the submit of a
    turn-back planned on the pick's primary; through the real ControlTree, the submit is refused `owner_changed`."""
    pytest.importorskip("robot_bt")
    from robot_behaviour_tree.cpp_controller import tree_controller
    from robot_skills.pick_loop import bt_functions as rules
    from test_pick_bt_functions import rest_to_rest
    from test_two_loops_split import control_folder

    cell = SplitCell(planning=False)
    cell.jtc.run("pick-1", 400)
    cell.tree = tree_controller(control_folder(tmp_path), "ControlTree", engine="python", robot=cell.wiring,
                                blackboard={"outcome": None, "attempt": None})
    cell.run(3)  # the primary is active
    ready, _ = rest_to_rest((("return", 0.6, (0.0, 0.0)),), start=(0.5, 0.2))
    state = joint_state((0.5, 0.2))
    start = StartState(state=state, accel=np.zeros(2), owner="pick-1", at_s=0.5, start_s=0.0, bottleneck="arm",
                       stamp_s=0.0)
    motion = rules.ready_motion(ready, start)
    cell.jtc.run("bottom-1", 400)  # the bottom reaction takes over
    cell.run(2)
    assert cell.jtc.active_name == "bottom-1"
    cell.handoff.begin(cell.handoff.up)
    cell.handoff.stage(one_shot("TurnBack", "TurnBack-1-1", motion=motion))
    cell.handoff.publish_down(stopping=True)
    cell.run(2)
    answer = cell.memory.answers["TurnBack"]
    assert answer.status == "FAILURE" and answer.submission.reason == "owner_changed"
    assert cell.jtc.pending is None


# ------------------------------------------------------------------------------------------------ P11: tick time


def test_p11_a_planning_tick_s_wall_and_cpu_time_are_on_its_result_and_never_in_the_records():
    def plan(tree):
        until = time.perf_counter() + 0.003
        while time.perf_counter() < until:
            pass
        return "RUNNING"

    cell = SplitCell(control=answering(), plan=plan)
    cell.run(3)
    results = [result.planning for result in cell.results]
    assert all(result.ticked and result.tick_wall_s >= 0.003 and result.tick_cpu_s > 0.0 for result in results)
    timings = {result.tick_wall_s for result in results} | {result.tick_cpu_s for result in results}
    recorded = [call for call in cell.log if call[0].startswith("events.")]
    assert not [call for call in recorded if any(value in timings for value in call[1:] if isinstance(value, float))]


# ------------------------------------------------------------------------------------------------ R20 on fakes


def test_a_refused_write_raises_writes_refused_from_the_next_period_and_one_fault_per_trip():
    module = bt_loop()
    cell = SplitCell(control=answering())
    for number in (2, 3, 4):
        cell.hw.write_answers[number] = module.WriteRefusal("tripped", "bus")
    results = cell.run(8)
    assert [result.writes_refused for result in results] == [False, False, True, True, True, False, False, False]
    assert not any(result.finished for result in results)
    trips = [fault for fault in cell.memory.faults if fault.kind == "write_refused"]
    assert len(trips) == 1 and trips[0].reason == "tripped"


def test_an_up_record_carries_at_most_eight_faults_and_drops_the_oldest():
    """TWO_LOOPS 3.1 (`ReportedUp.faults`: oldest first, at most 8): nine trips nobody clears leave the newest eight."""
    module = bt_loop()
    cell = SplitCell(control=answering())
    for number in range(1, 19, 2):  # nine trips of one period each
        cell.hw.write_answers[number] = module.WriteRefusal("tripped", "bus")
    cell.run(20)
    assert [fault.id for fault in cell.handoff.up.faults] == [f"control-{number}" for number in range(2, 10)]


def test_the_planning_period_is_finished_only_once_the_controller_rests_after_the_root_answered():
    """TWO_LOOPS 4.2: the run is finished when the root answered AND the controller rests (done, nothing pending);
    a root that answers while the arm still moves keeps the run going until the arm is at rest."""
    cell = SplitCell(control=answering(), plan=lambda tree: "SUCCESS")
    cell.jtc.run("a", 10)
    statuses, finished = [], []
    for _ in range(20):
        result = cell.period()
        statuses.append(cell.handoff.up.jtc.status)
        finished.append(result.planning.finished)
    moving = [index for index, status in enumerate(statuses) if status == "running"]
    assert moving, "the controller moved while the root had answered"
    assert not any(finished[index] for index in moving), list(zip(statuses, finished))
    assert finished[-1] and cell.results[-1].finished


def test_a_control_tree_exception_is_recorded_halted_and_ticked_again_next_period():
    calls = []

    def control(tree):
        calls.append(tree.tick)
        if tree.tick in (1, 2):
            raise ValueError("a row fell over")
        return "RUNNING"

    cell = SplitCell(control=control)
    results = cell.run(5)
    assert calls == [0, 1, 2, 3, 4] and cell.tree.halts == 2
    assert not any(result.finished for result in results)
    assert cell.memory.control_tree_errors == 2
    assert [fault.kind for fault in cell.memory.faults] == ["control_tree_error", "control_tree_error"]


def test_with_stop_on_error_a_control_tree_exception_ends_the_run_and_the_controller_rests():
    def control(tree):
        if tree.tick == 1:
            raise ValueError("a row fell over")
        return "RUNNING"

    cell = SplitCell(control=control, stop_on_error=True)
    results = cell.run(4)
    assert results[1].finished and results[1].stop_reason == "leaf_error"
    assert cell.tree.ticks == 2
