"""The two loops against the one tree (stage 2: test N1, the parity oracle of TWO_LOOPS.md 7.1; test P8, R20 through
the two periods; and the R20 scenarios of step 1b, which only the two periods can run).

`SplitRun` is the committed scenario `Run` (tests/test_bt_subtree_scenarios.py) with its one tree split in two: the
pick root over `two_loops.planning_repo(...)` (the five control subtrees swapped for their hand-down bodies) and
ControlTree over `two_loops.control_repo(...)`, ticked through `bt_loop.run_period(handoff=..., planning=
SameThreadPlanning(every_n=1))`. It uses the committed fakes as they are (the scripted controller, camera, world and
ledger) and never edits them: the controller is the control wiring's `jtc`, the world is read by the cell's `hw` and
grasp monitor, the ledger is both wirings' `events`.

WHY (Zach, 2026-12-02, ruling R18): "N = 1 must reproduce the single-loop behaviour exactly (the v1 parity targets)";
the claim is per attempt, and every difference is one of TWO_LOOPS.md 7.1's E1-E5, named and counted.
WHY the R20 scenarios run only here (dispatcher addendum A3, 2026-12-02): only the control loop closes an open
attempt after a fault, so Recover's WaitHeld can never pass on one tree.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the trees (robot_skills[bt])")
from robot_behaviour_tree.call import InlineCall
from robot_behaviour_tree.engine import Simulator
from robot_msgs.manipulation import PlanResult
from robot_msgs.sensor import JointState
from test_bt_subtree_scenarios import (
    BIN,
    DEFAULT_BLACKBOARD,
    PACKAGE,
    PICK_LOOPS,
    READY,
    SCENARIOS,
    Run,
    check_always,
    check_expected,
    make_tree_folder,
    repo_of,
)
from test_pick_bt_functions import JOINTS, rest_to_rest

from robot_skills.pick_loop import bt_loop
from robot_skills.pick_loop.bt_handoff import (
    ONE_SHOTS,
    CameraProxy,
    Handoff,
    UpClock,
)
from robot_skills.pick_loop.bt_parts import CellWiring
from robot_skills.pick_loop.bt_types import (
    ClearVerdict,
    Executing,
    MotionSegment,
    PickHistory,
    PlanTiming,
    ReadyMotion,
)
from robot_skills.tasks import two_loops

#: The R20 scenarios (step 1b.2 and 1b.3): run only through the two periods (addendum A3). Not under pick_trees/,
#: whose every file the one-tree harness and the two-engine run load.
SPLIT_SCENARIO_DIR = PACKAGE / "tasks" / "scenarios" / "pick_trees_two_loops"


def load_split_scenarios() -> dict[str, dict]:
    scenarios = {}
    for path in sorted(SPLIT_SCENARIO_DIR.glob("*.json")):
        for name, scenario in json.loads(path.read_text()).items():
            assert name not in scenarios and name not in SCENARIOS, f"{path.name}: scenario {name!r} is defined twice"
            scenarios[name] = {**scenario, "file": path.name}
    return scenarios


SPLIT_SCENARIOS = load_split_scenarios()


#: What a two-loop cell seeds beside the one tree's DEFAULT_BLACKBOARD: Recover lowers {recovering} by copying
#: {always_false} and ends the run with {object_in_hand} (dispatcher ruling C2, 2026-12-02: a pick tree copies an entry
#: the cell seeds, never a literal).
SPLIT_SEEDS = {"always_false": False, "object_in_hand": "object_in_hand"}


@pytest.fixture(scope="session")
def tree_folder(tmp_path_factory) -> Path:
    return make_tree_folder(tmp_path_factory.mktemp("pick_trees_split"))


# ------------------------------------------------------------------------------------------------ the split cell


class Recorder:
    """A leaf's module, wrapped: every tick and halt is logged against the control period (both trees)."""

    def __init__(self, run: SplitRun, path: str, leaf) -> None:
        self._run, self._path, self._leaf = run, path, leaf
        if leaf.kind == "action":
            self.halt = self._halt

    def tick(self, blackboard, params):
        run = self._run
        if run.raise_at is not None and run.raised_on is None:
            side, leaf_id, period = run.raise_at
            if (self._path.startswith("control:") == (side == "control") and self._leaf.id == leaf_id
                    and run.period >= period):
                run.raised_on = run.period
                raise RuntimeError(f"scripted: {leaf_id} fell over")
        answer = self._leaf.module.tick(blackboard, params)
        status, outputs = answer if isinstance(answer, tuple) else (answer, {})
        self._run.leaf_log.append((self._run.period, self._path, "tick", status, dict(outputs)))
        return answer

    def _halt(self, blackboard, params) -> None:
        self._run.leaf_log.append((self._run.period, self._path, "halt", "IDLE", {}))
        halt = getattr(self._leaf.module, "halt", None)
        if callable(halt):
            halt(blackboard, params)


@dataclass(frozen=True)
class Refused:
    """What the cell's `hw.write` answers while the plant refuses writes (a trip)."""

    accepted: bool = False
    reason: str = "tripped"
    detail: str = "scripted: the plant refuses writes"


class ScriptedHw:
    """The cell's `hw`: `read` is what the scripted controller commands now (the committed Run publishes the same);
    `write` moves the scenario clock by one period and lets the world see what the controller did. A scripted trip
    refuses the write."""

    def __init__(self, run: SplitRun) -> None:
        self.run = run

    def read(self):
        controller = self.run.controller
        position, velocity, _ = controller.predicted_state(controller.clock_s)
        return JointState(name=JOINTS, position=position, velocity=velocity)

    def write(self, command):
        run = self.run
        run.hw_commands.append((run.period, command))
        run.clock.now += run.dt
        run.world.observe(run.controller, run.control.blackboard.get("executing"))
        return Refused() if run._events_at(run.period, "trip") else None


class ScriptedMonitor:
    """The cell's grasp monitor: the world's verdict."""

    def __init__(self, world) -> None:
        self.world = world

    def update(self, state, command, signals, now_s):
        return self.world.grasp_status()


def place_from(world, start, plan):
    """The sim cell's `plan_place`: from the hold to the attempt's bin, open there, back to ready."""
    legs = (("carry", 1.0, BIN), ("release", 0.2, BIN), ("return", 0.8, READY))
    trajectory, stages = rest_to_rest(legs, start=tuple(np.asarray(start.state.position, dtype=float)))
    spans = {name: (begin, end) for name, begin, end in stages}
    segment = MotionSegment(name=f"settle-{plan.grasp.object_id}", kind="place", trajectory=trajectory,
                            stages=tuple(stages), ends_at="ready", release_s=spans["release"][0],
                            release_end_s=spans["release"][1], object_id=plan.grasp.object_id,
                            class_id=plan.grasp.class_id)
    return ReadyMotion(segment=segment, valid_for=start), PlanResult()


@dataclass
class SplitRun(Run):
    """One scenario on the scripted cell, through the two periods at `every_n`."""

    every_n: int = 1
    stop_on_error: bool = False
    #: (side, leaf ID, period): that leaf raises once, on its first tick in that period or after (P8)
    raise_at: tuple | None = None

    def __post_init__(self) -> None:
        scenario = self.scenario
        unsupported = {event["do"] for event in self.events or scenario.get("events", ())} & {"late", "halt", "skip_tree"}
        assert not unsupported, f"SplitRun does not script {unsupported}"
        assert scenario["tree"] in PICK_LOOPS, "SplitRun runs pick roots only"
        self.dt = float(scenario.get("dt", 0.01))
        from test_bt_subtree_scenarios import (
            Clock,
            ScriptedCamera,
            ScriptedController,
            World,
        )
        self.clock = Clock()
        self.world = World(scenario.get("world", {}), self.clock)
        ledger = self.world.ledger
        ledger.abort_ends_run = False  # a two-loop cell: an abort is recovered from (R20)
        cell = scenario.get("cell", {})
        self.controller = ScriptedController(
            cell.get("arm_at", READY), refuse=cell.get("refuse_submit"),
            on_submit=lambda name, at_s, answer: ledger.submitted(name, at_s, answer, self.clock.now))
        self.world.controller = self.controller
        self.camera = ScriptedCamera(self.world, self.clock, frame_delay_s=cell.get("frame_delay_s", 0.02),
                                     dead=cell.get("dead_triggers", 0))
        latency = cell.get("latency_s", {})
        parts = {part: InlineCall(getattr(self.world, part), latency_s=float(latency.get(part, 0.0)),
                                  clock=self.clock.now_s)
                 for part in self.world.calls}
        self.handoff = Handoff()
        clear_reason = cell.get("clear_refuses")
        clear = InlineCall(lambda fault, jtc: ClearVerdict(clear_reason is None, clear_reason or ""),
                           clock=self.clock.now_s)
        plan_place = None if cell.get("plan_place") == "unbound" else InlineCall(
            lambda start, plan: place_from(self.world, start, plan), latency_s=float(latency.get("plan_place", 0.0)),
            clock=self.clock.now_s)
        self.wiring = CellWiring(hw=None, jtc=None, camera=CameraProxy(self.handoff), events=ledger,
                                 grasp_monitor=None, clock=UpClock(self.handoff), handoff=self.handoff, clear=clear,
                                 plan_place=plan_place, **parts)
        nothing = {part: None for part in self.world.calls}
        self.control_wiring = CellWiring(hw=ScriptedHw(self), jtc=self.controller, camera=self.camera, events=ledger,
                                         grasp_monitor=ScriptedMonitor(self.world), clock=self.clock,
                                         handoff=self.handoff, **nothing)
        board = {**DEFAULT_BLACKBOARD, "plan_timing": PlanTiming(assumed_s=float(cell.get("assumed_plan_s", 0.0))),
                 "history": PickHistory(), "executing": Executing()}
        board.update(SPLIT_SEEDS)
        board.update(scenario.get("blackboard", {}))
        board = {key: (math.inf if value == "inf" else value) for key, value in board.items()}
        assert not scenario.get("given"), "SplitRun starts every root at ready"
        repo = repo_of(self.folder)
        self.sim = Simulator(two_loops.planning_repo(repo, scenario["tree"]), scenario["tree"], board,
                             robot=self.wiring, keep_rows=32, snapshots=False)
        self.control = Simulator(two_loops.control_repo(repo), two_loops.CONTROL_TREE, {"executing": Executing()},
                                 robot=self.control_wiring, keep_rows=32, snapshots=False)
        self.board = self.sim.blackboard
        self.initial_board = dict(self.board)
        self.leaf_log: list[tuple] = []
        self.leaf_ids: dict[str, str] = {}
        self._bind(self.sim.root, "")
        self._bind(self.control.root, "control:")
        self.memory = bt_loop.ControlMemory()
        self.planning = bt_loop.SameThreadPlanning(self.wiring, self.sim, every_n=self.every_n,
                                                   stop_on_error=self.stop_on_error)
        self.raised_on: int | None = None
        self.hw_commands: list[tuple[int, object]] = []
        self.statuses: list[str | None] = []
        self.owner_writes: list[dict] = []
        self.completions: list[tuple[int, str]] = []
        self.halted_on: list[int] = []
        self.plan_first_seen: dict[str, int] = {}
        self.tree_wall_s: list[float] = []
        self.stopped = False
        self.stop_reason = "cancelled"
        self.status = "RUNNING"
        self.period = 0
        self.plans_seen: dict[str, object] = {}
        self.results: list = []
        self.late_answers: list[int] = []
        self.ups: list = []  # each period's up record, in period order
        if self.events is None:
            self.events = list(scenario.get("events", ()))

    def _bind(self, node, prefix: str = "") -> None:
        if node.leaf is not None:
            self.leaf_ids[prefix + node.path] = node.leaf.id
            node.leaf = replace(node.leaf, module=Recorder(self, prefix + node.path, node.leaf))
        for child in node.children:
            self._bind(child, prefix)

    def step(self) -> None:
        """One control period: the scenario's events, then `run_period` with the planning period on this thread."""
        self.period += 1
        period, controller = self.period, self.controller
        if self._events_at(period, "abort"):
            controller.aborted = True
            # WHY drop the pending switch (robot_controllers joint_trajectory.py:622-629, "the controller aborted
            # before its switch time"): the real controller drops it on an abort; the committed fake keeps it, and
            # Recover's start from the abort hold waits for nothing pending (TWO_LOOPS.md 4.4)
            controller.cancel_pending()
        if self._events_at(period, "drop_pending"):
            controller.cancel_pending()
        for event in self._events_at(period, "stop"):
            self.stopped, self.stop_reason = True, event.get("reason", "cancelled")
        for event in self._events_at(period, "set"):
            self.board[event["key"]] = event["value"]
        result = bt_loop.run_period(self.control_wiring, self.control, dt_s=self.dt, memory=self.memory,
                                    handoff=self.handoff, planning=self.planning, stop_requested=self.stopped,
                                    stop_reason=self.stop_reason, stop_on_error=self.stop_on_error)
        self.results.append(result)
        self.ups.append(self.handoff.up)
        self.late_answers.append(self.planning.memory.late_answers)  # counted to the end of this period
        if self.raise_at is None:
            for board, side in ((self.board, "planning"), (self.control.blackboard, "control")):
                assert "last_error" not in board, f"period {period}: a {side} leaf raised: {board['last_error']}"
        ticked = result.planning is not None and result.planning.ticked
        if ticked:
            self.tree_wall_s.append(result.planning.tick_wall_s)
            for key in ("plan", "next_plan"):
                plan = self.board.get(key)
                if plan is not None:
                    self.plans_seen.setdefault(plan.id, plan)
                    self.plan_first_seen.setdefault(key, period)
        status = self.planning.memory.root_status if ticked else None
        self.statuses.append(status)
        if self.status == "RUNNING" and self.planning.memory.root_finished:
            self.status = self.planning.memory.root_status
            self.completions.append((period, self.status))

    def go(self) -> SplitRun:
        """Until `run_period` says the run is over (the root answered and the arm rests), or the scenario's ticks."""
        for _ in range(int(self.scenario["ticks"])):
            self.step()
            if self.results[-1].finished:
                break
        return self

    @property
    def outcome(self):
        """The latch as the control loop holds it (the planning board's copy is one period old)."""
        return self.control.blackboard.get("outcome")


def run_split(folder: Path, scenario: dict, every_n: int = 1, **options) -> SplitRun:
    """`run_scenario` for the split: each symbolic event is found on a split pass that already has the events before it
    (in file order), so an event can name a move only an earlier event causes (Recover's ready move after an abort)."""
    resolved = [event for event in scenario.get("events", ()) if "at_decision" not in event and "after" not in event]
    for event in scenario.get("events", ()):
        if event in resolved:
            continue
        first = SplitRun(folder, scenario, events=list(resolved), every_n=every_n, **options).go()
        if "at_decision" in event:
            tick = first.decision_tick(event["at_decision"]) + int(event.get("offset", 0))
        else:
            tick = first.activation_tick(event["after"], int(event.get("nth", 1))) + int(event.get("plus_ticks", 0))
        moment = {"from_tick": tick, "to_tick": tick + int(event["periods"]) - 1} if "periods" in event else {
            "at_tick": tick}
        resolved.append({key: value for key, value in event.items()
                         if key not in ("at_decision", "after", "nth", "plus_ticks", "offset", "periods")} | moment)
    return SplitRun(folder, scenario, events=resolved, every_n=every_n, **options).go()


ROOT_SCENARIOS = sorted(name for name, scenario in SCENARIOS.items() if scenario["tree"] in PICK_LOOPS)


# ------------------------------------------------------------------------------------------------ what a run did


def role(name: str) -> str:
    """A segment's role: its name up to the first dash (pick, regrasp, place, ready, hold, settle, ...)."""
    return name.split("-")[0]


def submitted(run) -> list[tuple[int, str, float | None, str]]:
    """Every submit: (control period, name, at_s, the controller's answer)."""
    controller = run.controller
    return [(tick, name, at_s, answer) for (name, at_s, answer), tick in zip(controller.submits, controller.submit_ticks)]


def scored(run) -> list[list]:
    """The ledger's closed rows: [object, outcome, stage_failed]."""
    return [[row["object_id"], row["outcome"], row["stage_failed"]] for row in run.world.ledger.picks]


def first_fault_tick(run) -> int | None:
    """The first period an abort or a trip was scripted for (the split run's events, resolved)."""
    ticks = [event.get("at_tick", event.get("from_tick")) for event in run.events if event["do"] in ("abort", "trip")]
    return min(ticks) if ticks else None


def check_split(run: SplitRun, expect: dict) -> None:
    """`check_expected`, plus what only a two-loop run shows: `scored` (every closed ledger row, in order),
    `scored_prefix`, `recover_refused`, `submits_after_fault` and `submitted_names` (fnmatch patterns, in order)."""
    import fnmatch

    plain = dict(expect)
    if "scored" in plain:
        assert scored(run) == plain.pop("scored")
    if "scored_prefix" in plain:
        wanted = plain.pop("scored_prefix")
        assert scored(run)[:len(wanted)] == wanted, scored(run)
    if "recover_refused" in plain:
        assert run.board.get("recover_refused") == plain.pop("recover_refused")
    if "submits_after_fault" in plain:
        fault = first_fault_tick(run)
        after = [name for tick, name, _, _ in submitted(run) if tick >= fault]
        assert len(after) == plain.pop("submits_after_fault"), after
    if "submitted_names" in plain:
        names = [name for _, name, _, _ in submitted(run)]
        patterns = plain.pop("submitted_names")
        assert len(names) == len(patterns) and all(fnmatch.fnmatch(name, pattern)
                                                   for name, pattern in zip(names, patterns)), names
    check_expected(run, plain)


# ------------------------------------------------------------------------------------------------ step 1b: R20 scenarios


def test_the_rewritten_scenarios_moved_off_the_one_tree_list():
    """Dispatcher addendum A3: every rewritten scenario is moved, none is kept twice; 67 = kept on one tree + moved."""
    moved = json.loads((SPLIT_SCENARIO_DIR / "pick_loops.json").read_text())
    assert len(moved) == 4 and not set(moved) & set(SCENARIOS)
    assert len(SCENARIOS) + len(moved) == 67
    assert {scenario["tree"] for scenario in SPLIT_SCENARIOS.values()} <= set(PICK_LOOPS)


@pytest.mark.parametrize("name", sorted(SPLIT_SCENARIOS))
def test_r20_scenario(tree_folder, name):
    """Step 1b.2 and 1b.3 through the two periods (A3): the fault is dealt with and the tree keeps ticking."""
    scenario = SPLIT_SCENARIOS[name]
    run = run_split(tree_folder, scenario)
    check_always(run)
    check_split(run, scenario["expect"])


# ------------------------------------------------------------------------------------------------ P8: R20 on two loops

TWO_OBJECTS = {"tree": "PickLoopSequential", "ticks": 3000, "world": {"tray": ["a", "b"]},
               "cell": {"latency_s": {"detect": 0.35}}}


def errors_recorded(run) -> list:
    """The ledger's error records. A leaf's exception reaches the loop as the engine's `last_error` text (robot_bt
    fails the leaf and names it; the exception object, and so its traceback, stays in the engine): it is recorded once
    by that text. An exception out of the tick itself carries its traceback (test_two_loops_periods.py)."""
    return [event for event in run.world.ledger.events if event.state == "error"]


def test_p8_a_control_tree_exception_is_recorded_once_goes_up_as_a_fault_and_the_run_picks_on(tree_folder):
    """A ControlTree leaf raises once mid-approach: recorded with its traceback, the tree halted and reset and ticked
    the next period, a `control_tree_error` fault up, Recover clears it, and the run is not over: it picks a and b."""
    run = run_split(tree_folder, {**TWO_OBJECTS, "events": []}, raise_at=("control", "PlanActive", 1))
    assert run.raised_on is not None
    (error,) = errors_recorded(run)
    assert error.fields["side"] == "control" and "PlanActive: RuntimeError: scripted" in error.fields["error"]
    assert run.memory.control_tree_errors == 1
    assert [result.root_status for result in run.results[run.raised_on:run.raised_on + 1]] == ["RUNNING"]
    ticked_after = [period for period, path, what, _, _ in run.leaf_log
                    if path.startswith("control:") and what == "tick" and period == run.raised_on + 1]
    assert ticked_after, "the control tree was not ticked the period after its exception"
    assert [result.finished for result in run.results[run.raised_on - 1:run.raised_on + 1]] == [False, False]
    cleared = [outputs.get("cleared") for _, path, what, status, outputs in run.leaf_log
               if what == "tick" and run.leaf_ids[path] == "ClearFault" and status == "SUCCESS"]
    assert [fault.reason for fault in cleared] == [bt_loop.CONTROL_TREE_ERROR]
    check_split(run, {"root": "SUCCESS", "placed_set": ["a", "b"], "stop_reason": "tray_empty", "arm_at": "ready"})


def test_p8_a_control_tree_exception_in_wind_down_s_turn_back_still_lets_the_stop_end_the_run(tree_folder):
    """R20 (checker 2 of stage 2 r3, D1): a stop at period 150 and ControlTree's SubmitTrajectory raising once in the
    same period (TurnBack's row). The row is answered FAILURE, so WindDown is not left waiting on it: the stop still
    ends the run, at rest, well before the scenario's 3000 periods (without the raise it ends at period 216)."""
    scenario = {**TWO_OBJECTS, "events": [{"do": "stop", "at_tick": 150}]}
    run = run_split(tree_folder, scenario, raise_at=("control", "SubmitTrajectory", 150))
    assert run.raised_on is not None
    assert run.results[-1].finished and len(run.results) < 600, (len(run.results), run.status)
    assert run.results[-1].stop_reason == "cancelled"


def test_p8_a_control_tree_exception_in_recover_s_own_move_is_recovered_from_and_the_run_picks_on(tree_folder):
    """R20 (checker 2 of stage 2 r3, D1): Recover's ready move (SubmitMotion's SubmitTrajectory) raises once; its row
    is answered FAILURE, the new control_tree_error fault goes through Recover again, and the run picks a and b."""
    scenario = SPLIT_SCENARIOS["sequential__a_trip_at_rest_holds_the_arm_then_the_run_picks_on"]
    run = run_split(tree_folder, scenario, raise_at=("control", "SubmitTrajectory", 45))
    assert run.raised_on is not None and run.memory.control_tree_errors == 1
    check_split(run, {"root": "SUCCESS", "placed": ["a", "b"], "stop_reason": "tray_empty", "arm_at": "ready"})


@pytest.mark.parametrize("trip_to", [145, 160])
def test_p8_a_stop_during_a_trip_still_ends_the_run(tree_folder, trip_to):
    """R20, "a stop request ends the run" (checker 3 of stage 2 r3, D1): a stop at period 141 inside a trip (periods
    140 to `trip_to`). WindDown's one-shot is handed down while the plant refuses writes, so ControlTree's trip guard
    keeps every row from ticking; the request must still run once writes are taken, never be spent unrun. Without the
    trip the run ends at period 207."""
    events = [{"do": "stop", "at_tick": 141}, {"do": "trip", "from_tick": 140, "to_tick": trip_to}]
    run = SplitRun(tree_folder, {**TWO_OBJECTS, "events": events}, events=events).go()
    assert run.results[-1].finished and len(run.results) < 600, len(run.results)


def test_p8_a_row_that_answered_keeps_its_answer_when_another_control_leaf_errs_in_the_same_period(tree_folder):
    """R20 (checker 3 of stage 2 r3, D2): the engine turns a leaf's exception into FAILURE and goes on ticking, so a
    one-shot row in the same period can still run and answer. Its answer, and its submit's, go up as given; only a row
    that gave none is answered FAILURE."""
    events = [{"do": "stop", "at_tick": 141}]
    clean = SplitRun(tree_folder, {**TWO_OBJECTS, "events": events}, events=events).go()
    turn = min(period for period, path, what, _, _ in clean.leaf_log
               if what == "tick" and path.startswith("control:") and "/TurnBack/" in path)
    run = SplitRun(tree_folder, {**TWO_OBJECTS, "events": events}, events=events,
                   raise_at=("control", "PlanActive", turn)).go()
    assert run.raised_on == turn
    got = run.ups[run.raised_on].answers["TurnBack"]
    expected = clean.ups[turn].answers["TurnBack"]
    assert expected.submission is not None and expected.submission.accepted
    assert (got.id, got.status, got.submission) == (expected.id, expected.status, expected.submission), (got, expected)


def test_recover_whose_ready_move_is_refused_still_lowers_recovering_and_the_picks_after_it_react_normally(
        tree_folder):
    """TWO_LOOPS 3.3 and 4.4 (checker 2 of stage 2 r3, D2): Recover's ReadyFromHere refused (`start_tolerance`, the
    controller's own designed refusal) fails Recover; {recovering} must not stay raised, or every later pick is
    handed down with stopping on and never re-attempts."""
    base = SPLIT_SCENARIOS["sequential__a_trip_at_rest_holds_the_arm_then_the_run_picks_on"]
    scenario = {**base, "cell": {**base.get("cell", {}), "refuse_submit": {"ready-*": ["", "start_tolerance"]}}}
    run = run_split(tree_folder, scenario)
    stopping = {period: result.planning.down.stopping for period, result in enumerate(run.results, start=1)
                if result.planning is not None and result.planning.down is not None}
    picks = [tick for tick, name, _, _ in submitted(run) if role(name) in ("pick", "place")]
    assert picks and all(stopping[tick + 1] is False for tick in picks), [(tick, stopping[tick + 1]) for tick in picks]
    assert not run.board.get("recovering")


def test_p8_a_planning_tree_exception_is_recorded_hands_down_stopping_and_the_next_tick_runs_recover(tree_folder):
    run = run_split(tree_folder, {**TWO_OBJECTS, "events": []}, raise_at=("planning", "StillMoving", 1))
    assert run.raised_on is not None
    (error,) = errors_recorded(run)
    assert error.fields["side"] == "planning" and "StillMoving: RuntimeError: scripted" in error.fields["error"]
    result = run.results[run.raised_on - 1]
    assert result.planning.error and not result.finished
    assert result.planning.down is not None and result.planning.down.stopping is True
    recover_ticks = [period for period, path, what, _, _ in run.leaf_log
                     if what == "tick" and not path.startswith("control:") and "/Recover/Recover/" in path]
    assert recover_ticks and recover_ticks[0] == run.raised_on + 1, recover_ticks
    cleared = [outputs.get("cleared") for _, path, what, status, outputs in run.leaf_log
               if what == "tick" and run.leaf_ids[path] == "ClearFault" and status == "SUCCESS"]
    assert [fault.reason for fault in cleared] == [bt_loop.PLANNING_TREE_ERROR]
    check_split(run, {"root": "SUCCESS", "placed": ["a", "b"], "stop_reason": "tray_empty", "arm_at": "ready"})


def test_p8_a_refused_write_holds_at_the_measured_joints_and_submits_no_reaction_until_writes_are_taken(tree_folder):
    """A trip from the period before the bottom decision: `writes_refused` from the next period, the open attempt
    scored `tripped`, no command row runs, the reaction due is never submitted, HoldHere re-holds at the measured
    joints every refused period, and the first accepted write commands the measured pose (no step)."""
    scenario = {**TWO_OBJECTS, "events": [{"do": "trip", "at_decision": "bottom", "offset": -1, "periods": 4}]}
    first = SplitRun(tree_folder, scenario, events=[]).go()
    bottom = first.decision_tick("bottom")
    trip = range(bottom - 1, bottom + 3)
    run = SplitRun(tree_folder, scenario, events=[{"do": "trip", "from_tick": trip[0], "to_tick": trip[-1]}]).go()
    refused = [index + 1 for index, result in enumerate(run.results) if result.writes_refused]
    assert refused == list(trip)
    assert scored(run)[0] == ["a", "fail", "tripped"] and len(scored(run)) == 3
    rows = {"ExecuteGraspMotion", "TurnBack", "SettleHand", "SubmitMotion", "CancelQueuedPick"}
    ran = [(period, path) for period, path, what, _, _ in run.leaf_log
           if what == "tick" and path.startswith("control:") and period in trip[1:]
           and any(f"/{row}/" in path or path.endswith(f"/{row}") for row in rows)]
    assert ran == [], ran
    during = [(tick, name) for tick, name, _, _ in submitted(run) if trip[0] <= tick <= trip[-1]]
    assert [role(name) for _, name in during] == ["hold"] * len(trip)
    assert not [name for tick, name, _, _ in submitted(run) if tick > trip[0] and role(name) in ("regrasp", "place")
                and tick < trip[-1] + 2]
    holds = [(name, measured) for name, measured in run.controller.measured_given if role(name) == "hold"]
    assert len(holds) == len(trip) and all(measured for _, measured in holds), "a hold went without the measured joints"
    # the scripted cell commands what the controller holds (`ScriptedHw.read`): the pose read in the first period whose
    # write is taken is the pose held through the trip, so the first accepted write is no step
    pose = {period: np.asarray(result.state.position, dtype=float) for period, result in enumerate(run.results, start=1)}
    first_taken = trip[-1] + 1
    for period in (*trip[1:], first_taken):
        np.testing.assert_allclose(pose[period], pose[trip[0]], atol=1e-9)
    # the next photo after Recover ranks b first: the order of the places is the new photo's
    check_split(run, {"root": "SUCCESS", "placed_set": ["a", "b"], "stop_reason": "tray_empty", "arm_at": "ready"})


def test_p8_recover_refused_ends_the_run_with_its_reason(tree_folder):
    scenario = SPLIT_SCENARIOS["sequential__the_cell_refusing_to_clear_ends_the_run_with_its_reason"]
    run = run_split(tree_folder, scenario)
    assert run.status == "FAILURE" and run.world.ledger.stop_reason == "estop_latched"
    assert run.results[-1].stop_reason == "estop_latched"


@pytest.mark.parametrize("side,leaf_id", [("control", "PlanActive"), ("planning", "StillMoving")])
def test_p8_with_stop_on_error_a_tree_exception_ends_the_run(tree_folder, side, leaf_id):
    run = run_split(tree_folder, {**TWO_OBJECTS, "events": []}, raise_at=(side, leaf_id, 1), stop_on_error=True)
    assert run.raised_on is not None
    assert run.results[-1].finished and run.results[-1].error and len(run.results) < 3000
    later = [name for tick, name, _, _ in submitted(run) if tick > run.raised_on and role(name) in ("pick", "regrasp")]
    assert later == [] and run.world.placed in ([], ["a"])


def test_p8_with_stop_on_error_a_refused_write_does_not_end_the_run(tree_folder):
    run = run_split(tree_folder, {**TWO_OBJECTS, "events": [{"do": "trip", "from_tick": 40, "to_tick": 44}]},
                    stop_on_error=True)
    assert [result.finished for result in run.results[39:45]] == [False] * 6
    check_split(run, {"root": "SUCCESS", "placed": ["a", "b"], "stop_reason": "tray_empty"})


# ------------------------------------------------------------------------------------------------ N1: the parity oracle

#: E3 (TWO_LOOPS.md 7.1): scenarios where a stop or fault in E1/E2's extra time before a close may finish a pick the
#: one tree turned back (or the reverse), compared at outcome level. Each with its reason. None so far.
E3_SCENARIOS: dict[str, str] = {}

#: Submits the control tree makes (a reaction to a decision, the place at the end of the attempt): the period they go
#: on is the control loop's, so it keeps its tick relative to the attempt's activation exactly.
def made_by_control(name: str) -> bool:
    return "@" in name or role(name) == "place"


#: E2: a start on the move taken after a one-shot answer (WindDown's turn-back after the cancel; GoToReady on a moving
#: arm): a timed move to ready the planning tree made.
def on_the_move_after_a_one_shot(name: str, at_s) -> bool:
    return role(name) == "ready" and "@" not in name and at_s is not None


def one_shot_answers_between(run: SplitRun, after_tick: int, tick: int) -> int:
    """The one-shot answers (subtree, id) the up records first carried after control tick `after_tick`, up to and
    including the period of control tick `tick` (the up record of period p is `run.ups[p - 1]`; tick t runs in
    period t + 1)."""
    seen: set = set()
    counted = 0
    for index, up in enumerate(run.ups[:tick + 1]):
        for subtree, answer in ({} if up is None else up.answers).items():
            if subtree in ONE_SHOTS and (subtree, answer.id) not in seen:
                seen.add((subtree, answer.id))
                counted += index >= after_tick
    return counted


def started_on_the_move_between(run: SplitRun, after_tick: int, tick: int) -> bool:
    """A planning-side StartOnTheMove answered SUCCESS in a period after control tick `after_tick`, up to tick's."""
    return any(run.leaf_ids.get(path) == "StartOnTheMove" and what == "tick" and status == "SUCCESS"
               and after_tick < period <= tick + 1 and not path.startswith("control:")
               for period, path, what, status, _ in run.leaf_log)


#: The stages an R20 fault scores an open attempt with (TWO_LOOPS.md 4.3).
R20_STAGES = ("aborted", "tripped", "fault")


@dataclass
class Parity:
    """One scenario, both runs, attempt by attempt: what differs and whether each difference is one of E1-E5."""

    name: str
    differences: list[str] = field(default_factory=list)
    late_answers: int = 0
    shifts: list[int] = field(default_factory=list)  # per planning-made submit: split period - one-tree period
    bounds: list[int] = field(default_factory=list)  # per planning-made submit: E1's bound on its shift
    e2: list[str] = field(default_factory=list)
    e4_after_tick: int | None = None

    def differ(self, what: str, one, split) -> None:
        self.differences.append(f"{self.name}: {what}\n  one tree: {one!r}\n  split:    {split!r}")


def compare_runs(name: str, scenario: dict, one, split: SplitRun, r20: bool = False) -> Parity:
    """`r20`: an R20 scenario, compared up to its first fault (E4): the first scripted abort or trip, or the period
    after the first submit the controller refused for a reason other than `in_the_past`."""
    parity = Parity(name, late_answers=split.late_answers[-1] if split.late_answers else 0)
    fault = None
    if r20:
        refused = [tick + 1 for tick, _, _, answer in submitted(split) if answer not in ("accepted", "in_the_past")]
        fault = min([tick for tick in (first_fault_tick(split), *refused) if tick is not None], default=None)
    if fault is not None:
        parity.e4_after_tick = fault
    dt = split.dt

    def before(run, tick):
        return fault is None or tick < fault

    one_submits = [submit for submit in submitted(one) if before(one, submit[0])]
    split_submits = [submit for submit in submitted(split) if before(split, submit[0])]
    # E4 starts at the fault: both runs' submits before it are compared whole, an extra split submit included
    # (checker 1 of stage 2 r3: cutting it silently widened E4 to before the fault)
    if [(role(name), "@" in name, answer) for _, name, _, answer in one_submits] != [
            (role(name), "@" in name, answer) for _, name, _, answer in split_submits]:
        parity.differ("the submits (role, reaction, answer)", [submit[1:] for submit in one_submits],
                      [submit[1:] for submit in split_submits])
        return parity

    def activation(run, name):
        return next((tick for tick, active in run.controller.activations if active == name), None)

    anchor = {"one": None, "split": None}
    previous_shift, previous_split_tick = 0, 0
    late = split.late_answers

    def late_before(tick):
        """The late answers counted before control tick `tick`; none before the first period (never `late[-1]`)."""
        return late[tick - 1] if tick > 0 else 0

    for (tick_one, name_one, at_one, _), (tick_split, name_split, at_split, _) in zip(one_submits, split_submits):
        if role(name_one) == "pick":
            anchor = {"one": activation(one, name_one), "split": activation(split, name_split)}
        e2 = on_the_move_after_a_one_shot(name_one, at_one)
        if e2 and at_one != at_split:
            parity.e2.append(f"{name_split}: at_s {at_one} -> {at_split}")
            steps = (at_split - at_one) / dt
            # TWO_LOOPS 7.1 E2 (checker 2 of stage 2 r3, D5): a start StartOnTheMove made after a one-shot answer,
            # moved by T_c per one-shot answered ahead of it, never more
            one_shots = one_shot_answers_between(split, previous_split_tick, tick_split)
            if not (steps > -1e-9 and abs(steps - round(steps)) < 1e-6):
                parity.differ(f"E2 at_s of {name_split} is not a whole number of periods later", at_one, at_split)
            elif round(steps) > one_shots:
                parity.differ(f"E2: {name_split} moved {round(steps)} periods with {one_shots} one-shot answers "
                              f"ahead of it", at_one, at_split)
            elif not started_on_the_move_between(split, previous_split_tick, tick_split):
                parity.differ(f"E2: {name_split} was not started by StartOnTheMove", at_one, at_split)
        elif at_one != at_split:
            parity.differ(f"at_s of {name_split}", at_one, at_split)
        segments_one, segments_split = one.world.segments.get(name_one), split.world.segments.get(name_split)
        if not e2 and segments_one is not None and segments_split is not None and not np.array_equal(
                segments_one.trajectory.positions, segments_split.trajectory.positions):
            parity.differ(f"the trajectory of {name_split}", name_one, name_split)
        if made_by_control(name_one):
            relative = (tick_one - (anchor["one"] or 0), tick_split - (anchor["split"] or 0))
            if relative[0] != relative[1]:
                parity.differ(f"the period of {name_split} relative to its attempt's activation", *relative)
        else:
            shift = tick_split - tick_one
            answers_since = late_before(tick_split) - late_before(previous_split_tick)
            parity.shifts.append(shift)
            parity.bounds.append(previous_shift + answers_since)
            # WHY a bound, not equality (ruling R25, dispatcher 2026-12-03; TWO_LOOPS.md 7.1 as amended): a late
            # answer delays the planning step after it by one period unless a wait on the controller or the detector
            # absorbs it, so 0 <= shift_i <= shift_(i-1) + k_i periods, k_i the late answers since the previous one
            if not 0 <= shift <= previous_shift + answers_since:
                parity.differ(f"E1: {name_split} moved {shift} periods with {answers_since} late answers since the "
                              f"last planning-made submit (which moved {previous_shift})", tick_one, tick_split)
            previous_shift, previous_split_tick = shift, tick_split

    def rows(run):
        return [(row["object_id"], row["outcome"], row["stage_failed"]) for row in run.world.ledger.picks]

    def decisions(run, attempts=None):
        """Per attempt in order (a bundle and its re-attempts), its decisions; the first `attempts` attempts."""
        by_attempt: dict[str, list] = {}
        for bundle_id, point, verdict, reaction in run.world.ledger.decisions:
            by_attempt.setdefault(bundle_id.split("@")[0], []).append(
                (bundle_id.split("-", 1)[1], point, verdict, reaction))
        return list(by_attempt.values())[:attempts]

    def photos(run):
        return [stamp for stamp, _ in run.camera.triggers if fault is None or stamp < fault * dt]

    if fault is None:
        checks = [("the ledger rows", rows(one), rows(split)), ("the decisions", decisions(one), decisions(split)),
                  ("the photos taken", len(photos(one)), len(photos(split))),
                  ("history", (one.board["history"].successes, one.board["history"].failures),
                   (split.board["history"].successes, split.board["history"].failures)),
                  ("picks_done", one.board.get("picks_done"), split.board.get("picks_done")),
                  ("the attempts' outcomes", one.attempts(), split.attempts()),
                  ("placed", one.world.placed, split.world.placed)]
    else:  # E4: the attempts the one tree closed before the fault, and the photos up to it
        closed = len([row for row in one.world.ledger.picks if row["t_end"] < fault * dt])
        # the attempt R20 scored at the fault (aborted, tripped, or settled at stage fault) is E4's open attempt
        closed = min(closed, next((index for index, row in enumerate(split.world.ledger.picks)
                                   if row["stage_failed"] in R20_STAGES), closed))
        checks = [("the ledger rows closed before the fault", rows(one)[:closed], rows(split)[:closed]),
                  ("the decisions of the attempts closed before the fault", decisions(one, closed),
                   decisions(split, closed)),
                  ("the photos before the fault", len(photos(one)), len(photos(split)))]
    for what, from_one, from_split in checks:
        if from_one != from_split:
            parity.differ(what, from_one, from_split)
    return parity


class OneTreeUntilRecover(Run):
    """The committed one-tree `Run` on an R20 scenario, stopped where the one tree cannot go on (addendum A5): its
    Recover waits for an attempt nothing closes, or its ClearFault finds no `clear` bound (the one-tree harness binds
    none). What it did up to there is what N1 compares (E4)."""

    def go(self) -> Run:
        for _ in range(int(self.scenario["ticks"])):
            try:
                self.step()
            except AssertionError:
                if "ClearFault" not in str(self.board.get("last_error", "")):
                    raise
                break
            if self.status != "RUNNING":
                break
        return self


PARITY_SCENARIOS = {**{name: SCENARIOS[name] for name in ROOT_SCENARIOS}, **SPLIT_SCENARIOS}


@pytest.mark.parametrize("name", sorted(PARITY_SCENARIOS))
def test_n1_one_period_split_reproduces_the_one_tree_attempt_by_attempt(tree_folder, name):
    """N1 (TWO_LOOPS.md 7.1; Zach, 2026-12-02, ruling R18: "N = 1 must reproduce the single-loop behaviour exactly"):
    per attempt, the grasp tried, every decision and reaction, every submit's trajectory and `at_s`, the control
    tree's submits on their period relative to the attempt's activation, the ledger rows, history, picks_done and the
    photos are the one tree's; a planning-made submit moves only within E1; E2 only on a start on the move after a
    one-shot; E3 only where listed; E4 only after a scripted fault (the one tree cannot close that attempt)."""
    from test_bt_subtree_scenarios import run_scenario

    scenario = PARITY_SCENARIOS[name]
    split = run_split(tree_folder, scenario)
    if name in SPLIT_SCENARIOS:
        # E4: the one tree gets the split's fault ticks (it cannot reach a move only Recover makes, nor trip)
        one = OneTreeUntilRecover(tree_folder, scenario, events=[event for event in split.events
                                                                 if event["do"] != "trip"]).go()
    else:
        one = run_scenario(tree_folder, scenario)
    parity = compare_runs(name, scenario, one, split, r20=name in SPLIT_SCENARIOS)
    if name in E3_SCENARIOS:
        assert one.world.ledger.stats["attempts"] == split.world.ledger.stats["attempts"], E3_SCENARIOS[name]
        return
    assert parity.differences == [], "\n".join(parity.differences)


def test_e1_bound_at_the_first_attempt_counts_no_late_answer_before_the_run_began(tree_folder):
    """E1's bound (TWO_LOOPS.md 7.1, ruling R25, dispatcher 2026-12-03): `0 <= shift_i <= shift_(i-1) + k_i * T_c`,
    `k_i` the late answers since the previous attempt's primary. At the first planning-made submit there is no previous
    one: shift_0 is 0 and k counts from 0, so a submit in the first period (control tick 0) has a bound of 0, never the
    run's total late answers (`late_answers[-1]`, what `late[tick - 1]` reads at tick 0)."""
    name = TRACER_SCENARIO
    scenario = PARITY_SCENARIOS[name]
    split = run_split(tree_folder, scenario)
    from test_bt_subtree_scenarios import run_scenario

    parity = compare_runs(name, scenario, run_scenario(tree_folder, scenario), split)
    first_tick = next(tick for tick, submit_name, _, _ in submitted(split) if not made_by_control(submit_name))
    assert first_tick == 0 and split.late_answers[-1] > 0  # the case the hole hides: a first submit at tick 0
    assert parity.bounds[0] == 0, (parity.bounds, split.late_answers[-1])


def stepped(run: SplitRun) -> tuple[SplitRun, list]:
    """`SplitRun.go`, also keeping each period's up record (the control period's publish, in period order)."""
    ups = []
    for _ in range(int(run.scenario["ticks"])):
        run.step()
        ups.append(run.handoff.up)
        if run.results[-1].finished:
            break
    return run, ups


def test_late_answers_count_each_answer_once_the_first_planning_tick_that_sees_it(tree_folder):
    """E1's bound (R25) rests on `late_answers`: one per control answer, counted on the first planning tick whose up
    record carries it (TWO_LOOPS 7.1). At N = 1 every up record is read, so the count is the number of distinct
    (subtree, id, status) answers the up records carried, never one per tick an answer stays up."""
    scenario = PARITY_SCENARIOS["contingent__regrasps_on_a_miss_and_takes_the_next_photo_en_route"]
    run, ups = stepped(SplitRun(tree_folder, scenario))
    carried = {(subtree, answer.id, answer.status) for up in ups if up is not None
               for subtree, answer in up.answers.items()}
    assert len(ups) > 100 and run.late_answers[-1] == len(carried) > 0, (run.late_answers[-1], len(carried))


def test_a_fault_the_planning_tree_cleared_is_gone_from_the_next_up_records(tree_folder):
    """TWO_LOOPS 4.2: ClearFault's id goes down in `cleared_faults`; the control side drops that fault, so no up
    record from the period after the down record that first carried it names it again."""
    scenario = SPLIT_SCENARIOS["sequential__a_trip_at_rest_holds_the_arm_then_the_run_picks_on"]
    run, ups = stepped(SplitRun(tree_folder, scenario))
    cleared = [(period, down.cleared_faults) for period, down in
               enumerate((result.planning.down if result.planning else None for result in run.results), start=1)
               if down is not None and down.cleared_faults]
    assert cleared, "the scenario clears a fault"
    first_period, ids = cleared[0]
    named = [period for period, up in enumerate(ups, start=1) if up is not None
             and any(fault.id in ids for fault in up.faults)]
    assert named and max(named) <= first_period + 1, (first_period, ids, named[-3:])


def test_recover_raises_stopping_while_it_works_and_lowers_it_for_the_picks_after_it(tree_folder):
    """TWO_LOOPS 3.3 and 4.4: `down.stopping` is true while Recover settles a fault ({recovering}), so its moves
    never re-attempt; once Recover is done it is false again, and every pick after it reacts with stopping off."""
    scenario = SPLIT_SCENARIOS["sequential__a_controller_abort_is_scored_and_recover_picks_on"]
    run = run_split(tree_folder, scenario)
    stopping = {period: result.planning.down.stopping for period, result in enumerate(run.results, start=1)
                if result.planning is not None and result.planning.down is not None}
    fault = first_fault_tick(run)
    after = [(tick, name) for tick, name, _, _ in submitted(run) if tick >= fault]
    recover_ready = next(tick for tick, name in after if role(name) == "ready")
    picks = [tick for tick, name in after if role(name) in ("pick", "place")]
    assert stopping[recover_ready + 1] is True, "Recover's own move is made with stopping on"
    assert picks and all(stopping[tick + 1] is False for tick in picks), [(tick, stopping[tick + 1]) for tick in picks]
    assert not run.board.get("recovering")


#: P7's determinism scenarios: one per root, each with a hand-over, a reaction and a photo.
DETERMINISM_SCENARIOS = ("sequential__picks_the_tray_empty_and_ends_by_itself",
                         "contingent__regrasps_on_a_miss_and_takes_the_next_photo_en_route",
                         "concurrent__hands_the_next_pick_over_at_the_end_of_the_release")


def _busy(seconds: float) -> None:
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pass


def run_digest(run: SplitRun) -> str:
    """Every observable of a split run, as one hash: submits with their periods, the ledger, the decisions, the photos,
    the late answers and the leaf log."""
    import hashlib

    from robot_behaviour_tree.blackboard import json_value

    record = {"submits": submitted(run), "picks": run.world.ledger.picks, "decisions": run.world.ledger.decisions,
              "photos": run.camera.triggers, "placed": run.world.placed, "late": run.late_answers,
              "leaf_log": run.leaf_log}
    return hashlib.sha256(json.dumps(json_value(record), sort_keys=True, default=str).encode()).hexdigest()


@pytest.mark.parametrize("name", DETERMINISM_SCENARIOS)
def test_p7_two_n5_runs_are_identical_and_host_load_changes_nothing(tree_folder, name):
    """P7 and "FAIL looks like: two N = 5 runs differ" (STAGE_2_LOOPS.md): the sim's planning loop runs on the loop's
    own clock, never the wall, so a second N = 5 run of the same scenario, made while four processes load every core,
    is the same run to the byte."""
    import multiprocessing

    scenario = PARITY_SCENARIOS[name]
    first = run_digest(run_split(tree_folder, scenario, every_n=5))
    load = [multiprocessing.Process(target=_busy, args=(120.0,), daemon=True) for _ in range(4)]
    for process in load:
        process.start()
    try:
        second = run_digest(run_split(tree_folder, scenario, every_n=5))
    finally:
        for process in load:
            process.terminate()
            process.join()
    assert first == second


# ------------------------------------------------------------------------------------------------ the tracer

#: The tracer's scenario: a committed PickLoopSequential root whose every pick is held all the way (no fault, no stop).
TRACER_SCENARIO = "sequential__picks_the_tray_empty_and_ends_by_itself"


def test_tracer_the_real_planning_tree_hands_a_pick_down_and_the_real_control_tree_runs_it(tree_folder):
    """The first transition a pick needs, end to end on the real trees (dispatcher order, 2026-12-03 00:22Z, from the
    outside audit Zach asked for): `two_loops.planning_repo` hands an ExecuteGraspMotion request down,
    `two_loops.control_repo`'s ControlTree takes it and commands the controller, the reaction table reacts on thread
    control, the answer goes up and the planning tree sees it one period later, and the run picks on. Asserted in
    that order, so the first failing line names the first missing transition.

    WHY the decision at the bottom is checked as "no reaction" and the tree-issued submit at the top (the place):
    PickLoopSequential plans no contingency (its file: "Nothing here plans a contingency"), so a held bottom submits
    nothing and the jaw closes inside the primary (the scripted cell's pick legs: approach, descend, close, lift); the
    first submit the reaction table itself issues on a held pick is the place at the top. Both are asserted on their
    period relative to the primary's acceptance, against the committed unsplit run of the same scenario."""
    import inspect

    from test_bt_subtree_scenarios import run_scenario

    scenario = SCENARIOS[TRACER_SCENARIO]
    assert scenario["tree"] == "PickLoopSequential" and not scenario.get("events")
    one = run_scenario(tree_folder, scenario)
    run = SplitRun(tree_folder, scenario)
    assert isinstance(run.planning, bt_loop.SameThreadPlanning) and run.planning.every_n == 1

    handed_down: list[tuple[int, object]] = []  # (control period, the down record it took)
    take_down = run.handoff.take_down

    def taking_down():
        down = take_down()
        handed_down.append((run.memory.period, down))
        return down

    run.handoff.take_down = taking_down
    went_up: list[tuple[int, object]] = []  # (control period, the ExecuteGraspMotion answer the up record carries)
    publish_up = run.handoff.publish_up

    def publishing_up(up):
        went_up.append((up.period, up.answers.get(bt_loop.EXECUTE)))
        return publish_up(up)

    run.handoff.publish_up = publishing_up
    callers: list[tuple[int, str, str | None, bool]] = []  # (period, name, the ticking leaf's path, inside planning)
    submit = run.controller.submit

    def submitting(trajectory, **options):
        frames = [frame_info.frame for frame_info in inspect.stack()[1:]]
        leaf = next((frame.f_locals["self"]._path for frame in frames
                     if isinstance(frame.f_locals.get("self"), Recorder)), None)
        inside_planning = any(frame.f_code.co_name == "run_planning_period" for frame in frames)
        callers.append((run.memory.period, options.get("name", ""), leaf, inside_planning))
        return submit(trajectory, **options)

    run.controller.submit = submitting
    seen: list[tuple[int, object]] = []  # (control period, what the planning side last saw ExecuteGraspMotion answer)
    plan_run = run.planning.run

    def planning_run(up, handoff, dt_s):
        result = plan_run(up, handoff, dt_s)
        seen.append((up.period, run.planning.memory.seen_answers.get(bt_loop.EXECUTE)))
        return result

    run.planning.run = planning_run
    run.go()

    # 1. the planning tree handed down exactly one ExecuteGraspMotion request for the first attempt, with its plan's id
    plans = list(run.plans_seen.values())
    assert plans, "the planning tree made no plan"
    plan = plans[0]
    requests = [(period, down.execute) for period, down in handed_down if down is not None and down.execute is not None]
    assert requests, "the planning tree handed no ExecuteGraspMotion request down"
    first_ids = []
    for _, request in requests:
        if request.id not in first_ids:
            first_ids.append(request.id)
    assert first_ids[0] == plan.id, (first_ids, plan.id)
    first = [request for _, request in requests if request.id == plan.id]
    assert all(request.subtree == bt_loop.EXECUTE and request.inputs["plan"].id == plan.id for request in first)
    taken_on = requests[0][0]

    # 2. the control period took it and ControlTree's ExecuteGraspMotion row submitted the primary to the controller
    primary = next(((period, name, leaf, inside) for period, name, leaf, inside in callers
                    if role(name) == "pick" and plan.id.split("-")[0] in name), None)
    assert primary is not None, f"no primary submitted for {plan.id}: {callers}"
    primary_period, primary_name, primary_leaf, primary_inside_planning = primary
    assert primary_leaf is not None and primary_leaf.startswith("control:") and "ExecuteGraspMotion" in primary_leaf, \
        f"the primary was submitted by {primary_leaf}, not ControlTree's ExecuteGraspMotion row"
    assert not primary_inside_planning, "the primary was submitted from inside the planning period"
    assert primary_period == taken_on, (primary_period, taken_on)
    accepted = [(tick, name) for tick, name, _, answer in submitted(run) if name == primary_name]
    assert accepted == [(primary_period, primary_name)] and dict(
        (name, answer) for _, name, _, answer in submitted(run))[primary_name] == "accepted"

    # 3. the decisions on the attempt, on thread control, on the unsplit run's period relative to the primary's acceptance
    one_primary = next(tick for tick, name, _, _ in submitted(one) if name == primary_name)
    for point in ("bottom", "top"):
        split_tick, one_tick = run.decision_tick(point), one.decision_tick(point)
        assert split_tick - primary_period == one_tick - one_primary, (point, split_tick - primary_period,
                                                                      one_tick - one_primary)
        recorded = [path for tick, path, what, _, _ in run.leaf_log
                    if tick == split_tick and what == "tick" and f"/At{point.capitalize()}/" in path
                    and path.endswith("RecordDecision")]
        assert recorded and all(path.startswith("control:") for path in recorded), recorded
    attempt_decisions = [decision for decision in run.world.ledger.decisions if decision[0] == plan.id]
    assert attempt_decisions == [decision for decision in one.world.ledger.decisions if decision[0] == plan.id]
    assert attempt_decisions[0][1:] == ("bottom", "held", None), attempt_decisions
    reactions = [(period, name, leaf, inside) for period, name, leaf, inside in callers
                 if period > primary_period and role(name) == "place" and plan.id.split("-")[0] in name]
    assert reactions, f"the reaction table submitted no place for {plan.id}: {callers}"
    reaction_period, reaction_name, reaction_leaf, reaction_inside_planning = reactions[0]
    assert reaction_leaf.startswith("control:") and "ExecuteGraspMotion" in reaction_leaf and \
        not reaction_inside_planning, reaction_leaf
    one_reaction = next(tick for tick, name, _, _ in submitted(one) if name == reaction_name)
    assert reaction_period - primary_period == one_reaction - one_primary
    # the leaf log counts the harness's periods from 1 (`SplitRun.step`), the controller's submits from 0: the same
    # control period
    assert reaction_period + 1 == run.decision_tick("top")

    # 4. the attempt's outcome and stage are the unsplit run's; its answer went up and the planning tree saw it one
    # period later, counted as a late answer
    assert scored(run)[0] == scored(one)[0] == ["a", "success", None]
    assert one.attempts() == run.attempts()
    answered = next(((period, answer) for period, answer in went_up
                     if answer is not None and answer.id == plan.id and answer.status == "FAILURE"), None)
    assert answered is not None, "the attempt's end never went up"
    up_period, answer = answered
    assert up_period == answer.period + 1, (up_period, answer.period)
    seen_on = next(period for period, last in seen if last == (plan.id, "FAILURE"))
    assert seen_on == up_period
    assert run.late_answers[seen_on] > run.late_answers[seen_on - 1]

    # 5. the next pick was attempted in the same run
    assert len(first_ids) >= 2, f"no second ExecuteGraspMotion request was handed down: {first_ids}"
    second = next(name for period, name, leaf, _ in callers
                  if period > up_period and role(name) == "pick" and leaf.startswith("control:"))
    assert second.split("-")[1] == first_ids[1].split("-")[0]
    assert run.world.placed == one.world.placed == ["a", "b"]
