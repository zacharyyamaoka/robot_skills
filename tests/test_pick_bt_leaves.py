"""The leaves of the pick trees (skills/leaves), each ticked alone against scripted parts, and the rules they keep.

Pick stack redo, design build step 3 (2026-12-02). A leaf is a rule from `pick_loop/bt_functions.py` plus its ports,
so what is pinned here is the wrapper: which ports it reads, what it writes on which answer, which part of the wiring
table it calls with what, and that it writes nothing when it has nothing to say. The rules themselves are pinned in
`test_pick_bt_functions.py`; the trees are ticked in `test_bt_subtree_scenarios.py`.

Rules checked over every pick leaf file (Zach, 2026-12-02: leaves are thin, of three kinds, and reach devices and
functions only through the one wiring table per cell):
- it names the parts it uses in `USES` and reaches the wiring table only through `take_parts`;
- no state at module level, no import of another leaf, no part built inside a leaf;
- a forward-pass leaf's input ports are its function's argument names (a port that is not an argument says so);
- a port that takes its value says so (`"takes": True`), and there are exactly two.
"""

from __future__ import annotations

import ast
import math
from types import MappingProxyType
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the leaves (robot_skills[bt])")
from robot_behaviour_tree.call import InlineCall  # noqa: E402
from robot_behaviour_tree.engine import TreeBuilder  # noqa: E402
from robot_behaviour_tree.repo import Repo, leaf_files  # noqa: E402
from robot_behaviour_tree.swap import TreeRefused  # noqa: E402
from robot_msgs.manipulation import PlanFailure, PlanResult  # noqa: E402
from robot_msgs.sensor import JointState  # noqa: E402
from robot_skills.pick_loop import bt_functions as rules  # noqa: E402
from robot_skills.pick_loop import bt_parts  # noqa: E402
from robot_skills.pick_loop.bt_types import (  # noqa: E402
    Executing,
    PhotoRequest,
    PickHistory,
    PickOutcome,
    PickWaypoints,
    LoopFault,
    PlanTiming,
    Proposals,
    ReportedUp,
    SubmitAnswer,
)
from robot_skills.pick_loop.grasp_rank import RankedGrasp  # noqa: E402
from test_pick_bt_functions import (  # noqa: E402 - the synthetic pick of the rules' own test
    ACCEPTED,
    DT,
    EMPTY,
    HELD,
    JOINTS,
    REFUSED,
    bundle_for,
    candidate,
    motion_for,
    rest_start,
    rest_to_rest,
    status,
    with_contingencies,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "robot_skills"
LEAVES = PACKAGE / "skills" / "leaves"
REPO = Repo.load(PACKAGE)
#: The leaves of the pick trees: every leaf file that names the parts it uses.
PICK_LEAVES = {leaf.id: leaf for leaf in REPO.leaves.values() if hasattr(leaf.module, "USES")}
CONDITIONS = ("CountReached", "Decided", "DecisionDue", "HeadingToReady", "IsFresh", "IsStopRequested", "JtcIs",
              "OutcomeIs", "PlanActive", "PlanFailedWith", "ProposalsUnused", "StartsBefore", "ViewIsClear",
              "IsTrue", "NoFault", "FaultIs")
SAME_TICK = ("CancelPending", "MakeBundle", "MarkSpent", "NextRanked", "NoteLatency", "ReactionFor", "RecordDecision",
             "RecordLoop", "ScoreAttempt", "StartFromRest", "StartOnTheMove", "SubmitTrajectory", "Tally",
             "TriggerCamera", "HoldAtMeasured", "ViewClearsAt", "RecordRecovery")
FORWARD_PASSES = {"DetectGrasps": "detect", "ChooseGrasp": "rank", "BuildWaypoints": "build_waypoints",
                  "GenerateJointTrajectory": "generate_trajectory", "ViewClearTime": "view_clear_time",
                  "PlanContingencies": "plan_contingencies", "PlanReady": "plan_ready"}
#: The two forward passes of Recover (TWO_LOOPS 4.4): function parts with a default of None in the wiring table.
FAULT_PASSES = {"ClearFault": "clear", "PlanPlace": "plan_place"}
#: The planning-side bodies of the five subtrees the control loop ticks (TWO_LOOPS 2.1): RUNNING until answered.
HAND_DOWNS = {"HandDownExecuteGraspMotion": "ExecuteGraspMotion", "HandDownSubmitMotion": "SubmitMotion",
              "HandDownTurnBack": "TurnBack", "HandDownCancelQueuedPick": "CancelQueuedPick",
              "HandDownSettleHand": "SettleHand"}
WAITS = ("AwaitPhoto", "StillMoving", *HAND_DOWNS)
NOW = 10.0


# ------------------------------------------------------------------------------------------------ scripted parts


class Clock:
    def __init__(self, now_s: float = NOW) -> None:
        self.now = now_s

    def now_s(self) -> float:
        return self.now


class Controller:
    """The `jtc` part: records what it was asked and answers what the test said."""

    def __init__(self, answer=ACCEPTED, pending: bool = True) -> None:
        self.answer, self.has_pending = answer, pending
        self.submits: list[tuple] = []
        self.cancels = 0
        self.asked: list[float] = []
        self.trajectory, _ = rest_to_rest((("return", 0.4, (0.0, 0.0)),), start=(0.5, 0.2))

    def submit(self, trajectory, *, at_s=None, name="", measured=None):
        self.submits.append((name, at_s, measured, trajectory))
        return self.answer

    def cancel_pending(self) -> bool:
        self.cancels += 1
        return self.has_pending

    def predicted_state(self, at_s: float):
        self.asked.append(at_s)
        return np.array([0.5, 0.2]), np.array([0.3, -0.1]), np.array([0.0, 0.0])


class Camera:
    def __init__(self, frames=()) -> None:
        self.triggers: list[tuple[float, str]] = []
        self.frames = list(frames)

    def trigger(self, stamp_s: float, tag: str) -> None:
        self.triggers.append((stamp_s, tag))

    def poll(self):
        frames, self.frames = self.frames, []
        return frames


class Frame:
    def __init__(self, tag: str, frame_stamp_s: float) -> None:
        self.tag, self.frame_stamp_s, self.trigger_stamp_s, self.stale = tag, frame_stamp_s, frame_stamp_s, False


class Events:
    def __init__(self) -> None:
        self.emitted, self.decisions, self.loops = [], [], []

    def emit(self, event) -> None:
        self.emitted.append(event)

    def decision(self, *args) -> None:
        self.decisions.append(args)

    def loop(self, state, fields, now_s) -> None:
        self.loops.append((state, dict(fields), now_s))


def wiring(**parts) -> bt_parts.CellWiring:
    """A wiring table with only the named parts bound: a leaf that reaches for another one raises."""
    names = (*bt_parts.LOOP_PARTS, *bt_parts.DEVICE_PARTS, *bt_parts.FUNCTION_PARTS)
    return bt_parts.CellWiring(**{name: parts.get(name) for name in names})


def tick(leaf_id: str, table=None, *, memory=None, now_s: float = NOW, **given):
    """One tick of one leaf as the engine ticks it: its port defaults, then what the XML would give. Returns
    (status, {output port: what it wrote})."""
    leaf = PICK_LEAVES[leaf_id]
    unknown = set(given) - set(leaf.ports)
    assert not unknown, f"{leaf_id} has no port {sorted(unknown)}"
    params = {name: port.get("default") for name, port in leaf.ports.items()}
    params.update(given)
    params.update(now_s=now_s, memory={} if memory is None else memory, robot=table if table is not None else wiring())
    written: dict = {}
    return leaf.tick(written, params), written


def halt(leaf_id: str, table, memory, now_s: float = NOW) -> None:
    PICK_LEAVES[leaf_id].module.halt({}, {"memory": memory, "now_s": now_s, "robot": table})


def answer(leaf_id: str, **given) -> str:
    result, written = tick(leaf_id, **given)
    assert written == {}, f"{leaf_id} is a condition: it writes nothing"
    return result


def planned_bundle(**options):
    return with_contingencies(bundle_for(**options))


# ------------------------------------------------------------------------------------------------ the leaf set


def test_the_pick_leaves_are_the_ones_the_trees_need_and_each_is_of_one_kind():
    assert set(PICK_LEAVES) == {*CONDITIONS, *SAME_TICK, *FORWARD_PASSES, *FAULT_PASSES, *WAITS}
    assert len(PICK_LEAVES) == 49
    for leaf_id, leaf in PICK_LEAVES.items():
        assert leaf.file.startswith("skills/leaves/"), leaf.file
        assert leaf.kind == ("condition" if leaf_id in CONDITIONS else "action"), leaf_id
        # WHY (Zach, 2026-12-02, the reactive profile): an action that says REACTIVE answers in the tick it is
        # ticked, never RUNNING; the ones that can wait or call a slow function must not say it
        assert (getattr(leaf.module, "REACTIVE", False) is True) == (leaf_id in SAME_TICK), leaf_id
        assert isinstance(leaf.module.USES, tuple), leaf_id


def test_a_leaf_names_the_parts_it_uses_and_never_one_the_loop_keeps():
    leaf_parts = (*bt_parts.DEVICE_PARTS, *bt_parts.FUNCTION_PARTS)
    for leaf_id, leaf in PICK_LEAVES.items():
        assert set(leaf.module.USES) <= set(leaf_parts), f"{leaf_id} uses {leaf.module.USES}"
        if leaf_id in CONDITIONS:
            assert leaf.module.USES == (), f"{leaf_id}: a condition is a pure predicate over its ports"
    for leaf_id, part in {**FORWARD_PASSES, **FAULT_PASSES}.items():
        assert PICK_LEAVES[leaf_id].module.USES == (part, "events"), leaf_id
    # WHY StartFromRest and StartOnTheMove left (TWO_LOOPS 3.1, P4; Zach, 2026-12-02: planning is not in the control
    # loop): they read the prediction frozen on {jtc}, so a planning-thread leaf never reaches the controller
    assert {leaf_id for leaf_id, leaf in PICK_LEAVES.items() if "jtc" in leaf.module.USES} == {
        "SubmitTrajectory", "CancelPending", "HoldAtMeasured"}
    assert {leaf_id for leaf_id, leaf in PICK_LEAVES.items() if "handoff" in leaf.module.USES} == set(HAND_DOWNS)
    assert {leaf_id for leaf_id, leaf in PICK_LEAVES.items() if "camera" in leaf.module.USES} == {
        "TriggerCamera", "AwaitPhoto"}


def _pick_leaf_files() -> list[Path]:
    files = [PACKAGE / leaf.file for leaf in PICK_LEAVES.values()]
    assert len(files) == 49
    return files


def test_a_leaf_reaches_the_wiring_table_only_through_take_parts_and_keeps_nothing_at_module_level():
    allowed_names = {"ID", "KIND", "USES", "PORTS", "MOCK_DURATION_S", "REACTIVE"}
    for path in [*_pick_leaf_files(), LEAVES / "_forward_pass.py"]:
        source = path.read_text()
        tree = ast.parse(source)
        strings = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert "robot" not in strings, f"{path.name} reads params['robot'] itself; a leaf takes its parts with take_parts"
        assert "slot" not in source.lower(), f"{path.name}: say 'part' (the wiring table: name -> implementation)"
        if path.name.startswith("_"):
            continue
        assigned = {target.id for node in tree.body if isinstance(node, ast.Assign) for target in node.targets
                    if isinstance(target, ast.Name)}
        assert assigned <= allowed_names, f"{path.name} keeps {sorted(assigned - allowed_names)} at module level"
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert functions <= {"tick", "halt"}, f"{path.name}: a leaf is tick (and halt), found {sorted(functions)}"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("robot_skills.skills.leaves"):
                assert node.module == "robot_skills.skills.leaves._forward_pass", f"{path.name} imports another leaf"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("InlineCall", "WorkerCall", "PickLedger", "CellWiring"), (
                    f"{path.name} builds a part; parts are built in the cell's one builder")


def test_a_forward_pass_leaf_has_its_function_s_arguments_as_input_ports():
    """The argument names are read from the wiring table's own declaration (bt_parts.CellWiring), not from here."""
    source = (PACKAGE / "pick_loop" / "bt_parts.py").read_text()
    for leaf_id, part in FORWARD_PASSES.items():
        declared = re.search(rf"^    {part}: Any  # {part}\(([^)]*)\)", source, re.M)
        assert declared, f"bt_parts.CellWiring does not declare {part}(...)"
        arguments = tuple(name.strip() for name in declared.group(1).split(","))
        ports = PICK_LEAVES[leaf_id].ports
        inputs = tuple(name for name, port in ports.items()
                       if port.get("direction", "input") != "output" and port.get("argument", True))
        assert inputs == arguments, f"{leaf_id}: input ports {inputs}, {part}{arguments}"
    not_arguments = {(leaf_id, name) for leaf_id, leaf in PICK_LEAVES.items() for name, port in leaf.ports.items()
                     if port.get("argument") is False}
    assert not_arguments == {("DetectGrasps", "empty_looks"), ("ChooseGrasp", "spent_stamp"),
                             ("ViewClearTime", "enabled")}


def test_a_port_that_takes_its_value_says_so_and_there_are_two():
    takes = {(leaf_id, name) for leaf_id, leaf in PICK_LEAVES.items() for name, port in leaf.ports.items()
             if port.get("takes")}
    assert takes == {("AwaitPhoto", "photo_tag"), ("DetectGrasps", "photo")}
    for leaf_id, name in takes:
        assert PICK_LEAVES[leaf_id].ports[name]["direction"] == "inout"
    assert "TakeValue" not in REPO.leaves, "clearing is the stock UnsetBlackboard / SetBlackboard (ruling R5)"


def test_an_action_under_the_reactive_profile_without_reactive_true_refuses_the_tree(tmp_path):
    """The red case of the profile check, on the real files: ExecuteGraspMotion builds; with one line removed from one
    of its action leaves the engine refuses it."""
    shutil.copytree(PACKAGE / "skills", tmp_path / "skills", ignore=shutil.ignore_patterns("__pycache__"))
    TreeBuilder(Repo.load(tmp_path)).build("ExecuteGraspMotion")
    leaf = tmp_path / "skills" / "leaves" / "submit_trajectory.py"
    leaf.write_text(leaf.read_text().replace("REACTIVE = True\n", ""))
    with pytest.raises(TreeRefused, match="SubmitTrajectory.*REACTIVE = True"):
        TreeBuilder(Repo.load(tmp_path)).build("ExecuteGraspMotion")


# ------------------------------------------------------------------------------------------------ conditions


def test_is_stop_requested_reads_its_port_only():
    assert answer("IsStopRequested", stop=True) == "SUCCESS" and answer("IsStopRequested", stop="true") == "SUCCESS"
    for unset in (False, None, "false", 0):
        assert answer("IsStopRequested", stop=unset) == "FAILURE"


def test_jtc_is_and_outcome_is_take_one_name_or_a_comma_list():
    assert answer("JtcIs", jtc=status("running"), status="running,done") == "SUCCESS"
    assert answer("JtcIs", jtc=status("aborted"), status="running,done") == "FAILURE"
    assert answer("JtcIs", jtc=None, status="done") == "FAILURE"
    closed = PickOutcome(bundle_id="b", result="stranded")
    assert answer("OutcomeIs", outcome=closed, result="fail,stranded") == "SUCCESS"
    assert answer("OutcomeIs", outcome=closed, result="pending") == "FAILURE"
    assert answer("OutcomeIs", outcome=None, result="pending") == "FAILURE"


def test_count_reached_adds_its_offset_and_a_limit_of_zero_is_never_reached():
    assert answer("CountReached", value=3, limit=3) == "SUCCESS"
    assert answer("CountReached", value=2, limit=3) == "FAILURE"
    assert answer("CountReached", value=2, limit=3, offset="1") == "SUCCESS"
    assert answer("CountReached", value=99, limit=0) == "FAILURE"
    assert answer("CountReached", value=None, limit=3) == "FAILURE"


def test_is_fresh_is_strictly_younger_and_fails_on_unset():
    request = PhotoRequest(tag="snapshot-9000", stamp_s=9.0)
    assert answer("IsFresh", value=request, max_age_s="1.5") == "SUCCESS"
    assert answer("IsFresh", value=request, max_age_s="1.0") == "FAILURE"  # exactly that old: not younger
    assert answer("IsFresh", value=request) == "SUCCESS"  # no age given: "is it there"
    assert answer("IsFresh", value=None, max_age_s="1.5") == "FAILURE"
    assert answer("IsFresh", value="no stamp", max_age_s="1.5") == "FAILURE"


def test_proposals_unused_compares_stamps():
    proposals = Proposals(stamp_s=3.8, tag="snapshot-3800", candidates=(candidate(),))
    assert answer("ProposalsUnused", proposals=proposals, spent_stamp=-math.inf, executing=Executing()) == "SUCCESS"
    assert answer("ProposalsUnused", proposals=proposals, spent_stamp=3.8, executing=Executing()) == "FAILURE"
    assert answer("ProposalsUnused", proposals=proposals, pending_plan=bundle_for(), executing=Executing()) == "FAILURE"
    executing = Executing(active=bundle_for().primary)
    assert answer("ProposalsUnused", proposals=proposals, executing=executing) == "FAILURE"
    assert answer("ProposalsUnused", proposals=proposals, executing=Executing(), max_age_s="6.0") == "FAILURE"
    assert answer("ProposalsUnused", proposals=None, executing=Executing()) == "FAILURE"


def test_view_is_clear_heading_to_ready_and_plan_active_read_the_executing_port():
    bundle = bundle_for()
    place = bundle.place_segment
    flying = Executing(active=place)
    clear_s = place.view_clear_s
    assert answer("ViewIsClear", jtc=status(clock_s=clear_s + DT, active=place.name), executing=flying) == "SUCCESS"
    assert answer("ViewIsClear", jtc=status(clock_s=clear_s - DT, active=place.name), executing=flying) == "FAILURE"
    switching = Executing(active=place, pending=bundle.primary)
    assert answer("ViewIsClear", jtc=status(clock_s=clear_s + DT, active=place.name), executing=switching) == "FAILURE"
    assert answer("HeadingToReady", executing=flying) == "SUCCESS"
    assert answer("HeadingToReady", executing=Executing(active=bundle.primary)) == "FAILURE"
    assert answer("HeadingToReady", executing=Executing(active=bundle.primary, pending=place)) == "SUCCESS"
    assert answer("HeadingToReady", executing=None) == "FAILURE"
    assert answer("PlanActive", plan=bundle, executing=Executing(pending=bundle.primary)) == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=flying) == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=Executing()) == "FAILURE"
    assert answer("PlanActive", plan=None, executing=flying) == "FAILURE"


def test_starts_before_tests_the_switch_time_against_the_stage():
    bundle = bundle_for()
    close_s = rules.stage_start(bundle.primary.stages, "close")
    early = rest_start(owner=bundle.primary.name, at_s=close_s - 0.3)
    late = rest_start(owner=bundle.primary.name, at_s=close_s + 0.01)
    assert answer("StartsBefore", start=early, plan=bundle, point="close") == "SUCCESS"
    assert answer("StartsBefore", start=late, plan=bundle, point="close") == "FAILURE"
    elsewhere = rest_start(owner="ready-0", at_s=0.1)
    assert answer("StartsBefore", start=elsewhere, plan=bundle, point="close") == "FAILURE"
    assert answer("StartsBefore", start=None, plan=bundle, point="close") == "FAILURE"


def test_decision_due_is_level_and_decided_reads_the_latch():
    bundle = bundle_for()
    name = bundle.primary.name
    before = status(clock_s=bundle.bottom_s - DT, active=name)
    assert answer("DecisionDue", plan=bundle, point="bottom", jtc=before) == "SUCCESS"  # lead_ticks defaults to 1
    assert answer("DecisionDue", plan=bundle, point="bottom", jtc=before, lead_ticks="0") == "FAILURE"
    assert answer("DecisionDue", plan=bundle, point="bottom", jtc=status(clock_s=bundle.bottom_s - 2 * DT - 1e-6,
                                                                          active=name)) == "FAILURE"
    assert answer("DecisionDue", plan=bundle, point="bottom", jtc=status(clock_s=bundle.top_s, active=name)) == "SUCCESS"
    assert answer("DecisionDue", plan=bundle, point="bottom", jtc=status(clock_s=9.0, active="ready-1")) == "FAILURE"
    latch = PickOutcome(bundle_id=bundle.id, decided=((bundle.id, "start"),))
    assert answer("Decided", outcome=latch, plan=bundle, point="start") == "SUCCESS"
    assert answer("Decided", outcome=latch, plan=bundle, point="bottom") == "FAILURE"
    assert answer("Decided", outcome=None, plan=bundle, point="start") == "FAILURE"


def test_plan_failed_with_matches_the_planner_s_reason():
    grasp_codes = "NO_IK_SOLUTION,TRAJECTORY_INFEASIBLE,INVALID_REQUEST,PLANNING_FAILED,INFEASIBLE"
    no_ik = PlanResult(failure=PlanFailure.NO_IK_SOLUTION)
    assert answer("PlanFailedWith", plan_result=no_ik, codes=grasp_codes) == "SUCCESS"
    assert answer("PlanFailedWith", plan_result=PlanResult(failure=PlanFailure.CRASH), codes=grasp_codes) == "FAILURE"
    assert answer("PlanFailedWith", plan_result=PlanResult(), codes=grasp_codes) == "FAILURE"
    assert answer("PlanFailedWith", plan_result=None, codes=grasp_codes) == "FAILURE"


# ------------------------------------------------------------------------------------------------ same-tick forward passes


def test_start_from_rest_asks_the_controller_for_its_hold_and_never_after_an_abort():
    controller = Controller()  # stands in for the frozen prediction the loop put on the snapshot
    table = wiring()
    result, written = tick("StartFromRest", table, jtc=status("done", clock_s=1.2, active="ready-0",
                                                              prediction=controller), executing=Executing())
    start = written["start"]
    assert result == "SUCCESS" and controller.asked == [1.2]
    assert start.at_s is None and start.owner == "ready-0" and start.stamp_s == NOW
    assert tuple(start.state.name) == JOINTS and np.all(start.state.velocity == 0.0)  # a hold: at rest whatever was sampled
    for moving in (status("running"), status("aborted"), status("done", pending=("pick-1", 0.5))):
        assert tick("StartFromRest", table, jtc=replace(moving, prediction=controller),
                    executing=Executing()) == ("FAILURE", {})
    # no prediction on the snapshot: nothing to start from, and the controller is never reached for
    assert tick("StartFromRest", table, jtc=status("done"), executing=Executing()) == ("FAILURE", {})


def test_start_from_rest_starts_from_the_abort_hold_only_when_its_after_abort_port_says_so():
    """Stage 1's carried hole P16 (STAGE_2_LOOPS.md A10; TWO_LOOPS 4.4 and 8: "`after_abort` port on StartFromRest"):
    the function `start_from_rest(after_abort=...)` is pinned, this pins the LEAF's port. On an aborted controller
    the start is the abort hold, from the next tick, only when Recover's call site says `after_abort="true"`."""
    for not_asked in ({}, {"after_abort": "false"}):
        controller = Controller()
        assert tick("StartFromRest", wiring(), jtc=status("aborted", clock_s=0.7, active="pick-1", prediction=controller),
                    executing=Executing(), **not_asked) == ("FAILURE", {}), not_asked
    controller = Controller()
    result, written = tick("StartFromRest", wiring(), jtc=status("aborted", clock_s=0.7, active="pick-1",
                                                                 prediction=controller),
                           executing=Executing(), after_abort="true")
    start = written["start"]
    assert result == "SUCCESS" and controller.asked == [0.7]
    assert start.at_s is None and start.owner == "pick-1" and np.all(start.state.velocity == 0.0)


def test_a_start_from_rest_on_a_real_controller_s_published_status_names_its_joints():
    """TWO_LOOPS 3.1: the published status carries the controller's joint names (`JtcStatus.joint_names`), in its
    trajectory's order. With them StartFromRest names the start's joints with no active segment on the executing
    port (the first look, a restart after Recover); without them it could not, and HoldAtMeasured would fall back to
    every measured joint (checker defect 4 of the stage-1 fix: nothing pinned the field)."""
    joint_trajectory = pytest.importorskip("robot_controllers.controllers.joint_trajectory",
                                           reason="the real controller (robot_skills[contact])")
    from robot_skills.pick_loop.bt_parts import jtc_status

    move, _ = rest_to_rest((("approach", 0.1, (0.3, 0.1)),))
    controller = joint_trajectory.JointTrajectoryController(
        move, joint_trajectory.JointTrajectoryConfig(path_tolerance_rad=1.0))
    for _ in range(200):
        position = controller.predicted_state(controller.clock_s)[0]
        controller.tick(JointState(name=JOINTS, position=np.array(position), velocity=np.zeros(2)), DT)
    published = jtc_status(controller, dt_s=DT, now_s=NOW)
    assert published.status == "done"
    assert published.joint_names == tuple(controller.trajectory.joint_names) == JOINTS
    result, written = tick("StartFromRest", wiring(), jtc=published, executing=Executing())
    assert result == "SUCCESS" and tuple(written["start"].state.name) == JOINTS


def test_start_on_the_move_predicts_the_state_at_the_time_its_policy_names():
    bundle = bundle_for()
    place = bundle.place_segment
    flying = Executing(active=place)
    controller = Controller()  # stands in for the frozen prediction the loop put on the snapshot
    running = status(clock_s=0.2, active=place.name, remaining=place.duration_s - 0.2, prediction=controller)
    timing = PlanTiming(assumed_s=0.1)
    table = wiring()
    assert tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="never") == ("FAILURE", {})
    result, written = tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="end")
    assert result == "SUCCESS" and written["start"].at_s == pytest.approx(place.duration_s)
    result, written = tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="handover")
    assert written["start"].at_s == pytest.approx(place.release_end_s) and written["start"].bottleneck == "arm"
    result, written = tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="now")
    assert written["start"].at_s == pytest.approx(0.2 + 0.1 + 0.05)  # clock + the lead + the leaf's own margin
    assert controller.asked[-1] == written["start"].at_s and np.allclose(written["start"].state.velocity, [0.3, -0.1])
    on_the_pick = Executing(active=bundle.primary)
    assert tick("StartOnTheMove", table, jtc=status(clock_s=0.2, active=bundle.primary.name, prediction=controller),
                executing=on_the_pick, plan_timing=timing, at="handover") == ("FAILURE", {})
    assert tick("StartOnTheMove", table, jtc=replace(running, prediction=None), executing=flying, plan_timing=timing,
                at="now") == ("FAILURE", {})
    with pytest.raises(ValueError, match="sideways"):  # a wrong literal in a tree is a programming error
        tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="sideways")


def test_reaction_for_looks_up_the_planned_answer_and_writes_nothing_when_there_is_none():
    bundle = planned_bundle()
    result, written = tick("ReactionFor", plan=bundle, point="top", grasp_status=HELD)
    assert result == "SUCCESS" and written["reaction"].kind == "place"
    result, written = tick("ReactionFor", plan=bundle, point="bottom", grasp_status=EMPTY)
    assert written["reaction"].kind == "reattempt"
    result, written = tick("ReactionFor", plan=bundle, point="bottom", grasp_status=EMPTY, stopping="true")
    assert written["reaction"].kind == "ready"
    assert tick("ReactionFor", plan=bundle_for(), point="bottom", grasp_status=EMPTY) == ("FAILURE", {})
    assert tick("ReactionFor", plan=None, point="top", grasp_status=HELD) == ("FAILURE", {})


def test_score_attempt_is_the_one_writer_of_the_latch():
    bundle = bundle_for()
    result, written = tick("ScoreAttempt", plan=bundle, point="start", grasp_status=HELD, submission=ACCEPTED)
    assert result == "SUCCESS" and written["outcome"].result == "pending" and written["attempt"] is bundle
    assert written["outcome"].decided == ((bundle.id, "start"),)
    result, written = tick("ScoreAttempt", plan=bundle, point="start", grasp_status=HELD, submission=REFUSED)
    assert written["outcome"].result == "refused" and "attempt" not in written  # no attempt opened: nothing written
    opened = PickOutcome(bundle_id=bundle.id, decided=((bundle.id, "start"),))
    result, written = tick("ScoreAttempt", plan=bundle, point="lost", grasp_status=HELD, outcome=opened, attempt=bundle)
    assert written["outcome"].result == "cancelled"
    assert tick("ScoreAttempt", plan=None, point="start", grasp_status=HELD) == ("FAILURE", {})


def test_tally_counts_a_closed_pick_once():
    bundle = bundle_for()
    opened = PickOutcome(bundle_id=bundle.id, decided=((bundle.id, "start"),))
    closed, _ = rules.score_attempt(bundle, "release", HELD, None, None, opened, bundle, now_s=NOW)
    result, written = tick("Tally", outcome=closed, history=PickHistory())
    assert result == "SUCCESS" and written["picks_done"] == 1 and type(written["picks_done"]) is int
    again = tick("Tally", outcome=closed, history=written["history"])[1]
    assert again["history"] == written["history"] and again["picks_done"] == 1
    assert tick("Tally", outcome=None, history=None)[1]["picks_done"] == 0  # nothing to count is not a failure
    assert tick("Tally", outcome=opened, history=PickHistory())[1]["history"] == PickHistory()


def test_next_ranked_mark_spent_and_note_latency():
    first, second = candidate("obj1"), candidate("obj2")
    ranked = (RankedGrasp(first, 1.0, {}), RankedGrasp(second, 0.5, {}))
    assert tick("NextRanked", ranked=ranked, grasp=first) == ("SUCCESS", {"grasp": second})
    assert tick("NextRanked", ranked=ranked, grasp=second) == ("FAILURE", {})
    assert tick("MarkSpent", ranked=ranked, spent_stamp=-math.inf) == ("SUCCESS", {"spent_stamp": 3.8})
    assert tick("MarkSpent", ranked=ranked, spent_stamp=5.0) == ("SUCCESS", {"spent_stamp": 5.0})
    result, written = tick("NoteLatency", start=rest_start(stamp_s=9.25), plan_timing=PlanTiming(assumed_s=2.0))
    assert result == "SUCCESS" and written["plan_timing"].recent_s == pytest.approx((0.75,))


def test_make_bundle_cuts_at_the_top_and_refuses_as_data():
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start)
    result, written = tick("MakeBundle", grasp=grasp, motion=motion, start=start)
    assert result == "SUCCESS" and written["bundle"].place_segment is not None and written["plan_result"].ok
    mid_lift = replace(motion, top_s=motion.top_s - 0.2)  # the arm is still moving there
    result, written = tick("MakeBundle", grasp=grasp, motion=mid_lift, start=start)
    assert result == "FAILURE" and "bundle" not in written
    assert written["plan_result"].failure is PlanFailure.TRAJECTORY_INFEASIBLE
    assert tick("MakeBundle", grasp=grasp, motion=None, start=start) == ("FAILURE", {})


# ------------------------------------------------------------------------------------------------ commands


def test_trigger_camera_arms_one_tag_named_after_the_trigger_time():
    camera = Camera()
    result, written = tick("TriggerCamera", wiring(camera=camera), now_s=4.15)
    assert result == "SUCCESS" and camera.triggers == [(4.15, "snapshot-4150")]
    assert written == {"photo_tag": PhotoRequest(tag="snapshot-4150", stamp_s=4.15)}


def test_await_photo_takes_the_request_when_its_frame_arrives_and_gives_up_at_max_wait():
    request = PhotoRequest(tag="snapshot-9500", stamp_s=9.5)
    frame = Frame("snapshot-9500", 9.52)
    result, written = tick("AwaitPhoto", wiring(camera=Camera([Frame("snapshot-8000", 8.0), frame])), photo_tag=request)
    assert result == "SUCCESS" and written == {"photo": frame, "photo_tag": None}
    assert tick("AwaitPhoto", wiring(camera=Camera([Frame("snapshot-8000", 8.0)])), photo_tag=request) == ("RUNNING", {})
    waited = PhotoRequest(tag="snapshot-8500", stamp_s=8.5)  # exactly max_wait_s old: given up, the tag stays
    assert tick("AwaitPhoto", wiring(camera=Camera()), photo_tag=waited) == ("FAILURE", {})
    assert tick("AwaitPhoto", wiring(camera=Camera()), photo_tag=waited, max_wait_s="2.0") == ("RUNNING", {})
    assert tick("AwaitPhoto", wiring(camera=Camera([frame])), photo_tag=None) == ("FAILURE", {})


def test_submit_trajectory_sends_a_timed_start_as_it_is():
    controller = Controller()
    on_the_move = rest_start(owner="place-1", at_s=0.5)
    bundle = bundle_for(start=on_the_move)
    measured = JointState(name=JOINTS, position=np.zeros(2), velocity=np.zeros(2))
    # the controller is still on the segment the start was planned on (else: owner_changed, TWO_LOOPS.md 3.3)
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=bundle,
                           jtc=status("running", active="place-1"), state=measured, executing=Executing())
    name, at_s, sent_measured, trajectory = controller.submits[0]
    assert result == "SUCCESS" and (name, at_s, sent_measured) == (bundle.primary.name, 0.5, None)
    assert trajectory is bundle.primary.trajectory  # the object itself: no copy
    assert written == {"submission": SubmitAnswer.of(ACCEPTED), "executing": Executing(pending=bundle.primary)}


def test_submit_trajectory_starts_from_rest_only_at_rest_and_with_the_measured_joints():
    controller = Controller()
    bundle = bundle_for()  # planned from rest
    measured = JointState(name=JOINTS, position=np.zeros(2), velocity=np.zeros(2))
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=bundle, jtc=status("done"),
                           state=measured, executing=Executing())
    assert result == "SUCCESS" and controller.submits[0][1:3] == (None, measured)
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=bundle, jtc=status("running"),
                           state=measured, executing=Executing())
    assert result == "FAILURE" and len(controller.submits) == 1  # nothing was sent
    assert isinstance(written["submission"], SubmitAnswer) and written["submission"].reason == "not_at_rest"
    assert "executing" not in written
    timed = bundle_for(start=rest_start(owner="place-1", at_s=0.5))
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=timed, jtc=status("done"),
                           state=measured, from_rest="true", executing=Executing())
    assert result == "SUCCESS" and controller.submits[1][1:3] == (None, measured)


def test_submit_trajectory_reports_a_refusal_and_an_unset_motion_as_data():
    refusing = Controller(answer=REFUSED)
    timed = bundle_for(start=rest_start(owner="place-1", at_s=0.5))
    result, written = tick("SubmitTrajectory", wiring(jtc=refusing), motion=timed, jtc=status("running", active="place-1"),
                           executing=Executing())
    assert result == "FAILURE" and written == {"submission": SubmitAnswer.of(REFUSED)}  # executing keeps what it had
    # planned on a segment the controller has left: refused before anything is sent
    result, written = tick("SubmitTrajectory", wiring(jtc=refusing), motion=timed, jtc=status("running", active="ready-9"),
                           executing=Executing())
    assert result == "FAILURE" and written["submission"].reason == "owner_changed" and len(refusing.submits) == 1
    result, written = tick("SubmitTrajectory", wiring(jtc=refusing), motion=None, jtc=status("done"),
                           executing=Executing())
    assert result == "FAILURE" and written["submission"].reason == "no_motion" and len(refusing.submits) == 1
    assert written["submission"].accepted is False


def test_submit_trajectory_after_an_abort_starts_from_the_abort_hold_only_when_asked():
    """TWO_LOOPS 4.4 and 8 (critique 35): Recover's moves reach the controller through SubmitTrajectory's `after_abort`
    port. On an aborted controller with nothing pending, a start from rest goes with the measured joints on the next
    tick (`at_s=None`: the controller's one accepted form after an abort, joint_trajectory.py `submit`) only when
    `after_abort` is true. Without it the abort hold is no rest and nothing is sent; with a trajectory already pending
    it is no rest either (checker defect 3 of the stage-1 fix: nothing exercised the port)."""
    controller = Controller()
    ready = bundle_for()  # planned from rest
    measured = JointState(name=JOINTS, position=np.zeros(2), velocity=np.zeros(2))
    for not_asked in ({}, {"after_abort": "false"}):  # the port's default, and false said
        result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=ready, jtc=status("aborted"),
                               state=measured, executing=Executing(), **not_asked)
        assert result == "FAILURE" and controller.submits == [], not_asked
        assert written == {"submission": written["submission"]} and written["submission"].reason == "not_at_rest"
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=ready, jtc=status("aborted"),
                           state=measured, after_abort="true", executing=Executing())
    assert result == "SUCCESS" and len(controller.submits) == 1
    name, at_s, sent_measured, trajectory = controller.submits[0]
    assert (name, at_s, sent_measured) == (ready.primary.name, None, measured)
    assert trajectory is ready.primary.trajectory
    assert written == {"submission": SubmitAnswer.of(ACCEPTED), "executing": Executing(pending=ready.primary)}
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=ready,
                           jtc=status("aborted", pending=("ready-2", None)), state=measured, after_abort="true",
                           executing=Executing())
    assert result == "FAILURE" and len(controller.submits) == 1 and written["submission"].reason == "not_at_rest"


def test_cancel_pending_drops_only_this_bundle_s_queued_primary():
    bundle = bundle_for()
    queued = Executing(active=bundle.place_segment, pending=bundle.primary)
    controller = Controller()
    result, written = tick("CancelPending", wiring(jtc=controller), plan=bundle, jtc=status(), executing=queued)
    assert result == "SUCCESS" and controller.cancels == 1
    assert written == {"executing": Executing(active=bundle.place_segment)}
    other = Executing(pending=bundle_for(grasp=candidate("obj2"), start=rest_start(stamp_s=7.0)).primary)
    assert tick("CancelPending", wiring(jtc=controller), plan=bundle, jtc=status(), executing=other) == ("FAILURE", {})
    assert controller.cancels == 1  # a pending trajectory of another name is left alone
    gone = Controller(pending=False)
    assert tick("CancelPending", wiring(jtc=gone), plan=bundle, jtc=status(), executing=queued) == ("FAILURE", {})


def test_the_record_leaves_write_to_the_events_part_and_nothing_else():
    events = Events()
    bundle = planned_bundle()
    latch = PickOutcome(bundle_id=bundle.id)
    reaction = bundle.reactions[0]
    result, written = tick("RecordDecision", wiring(events=events), plan=bundle, point="top", grasp_status=HELD,
                           reaction=reaction, submission=ACCEPTED, outcome=latch)
    assert (result, written) == ("SUCCESS", {})
    assert events.decisions == [(bundle, "top", HELD, reaction, ACCEPTED, latch, NOW)]
    assert tick("RecordDecision", wiring(events=events), plan=None, point="top") == ("FAILURE", {})
    result, written = tick("RecordLoop", wiring(events=events), state="stop", reason="", picks_done=3, empty_looks=2,
                           outcome=latch, max_picks=0, empty_looks_to_stop=2)
    assert (result, written) == ("SUCCESS", {})
    state, fields, stamp = events.loops[0]
    assert (state, fields["reason"], fields["picks_done"], stamp) == ("stop", "tray_empty", 3, NOW)
    tick("RecordLoop", wiring(events=events), state="stop", reason="cancelled", picks_done=3, empty_looks=0,
         max_picks=3, empty_looks_to_stop=2)
    assert events.loops[1][1]["reason"] == "cancelled"  # what the loop was told wins
    tick("RecordLoop", wiring(events=events), state="finished", reason="", picks_done=3, empty_looks=0, max_picks=3,
         empty_looks_to_stop=2)
    assert events.loops[2][0] == "finished" and events.loops[2][1]["reason"] == "max_picks"
    with pytest.raises(LookupError, match="events"):  # a part the table does not bind is a wiring mistake
        tick("RecordLoop", wiring(), state="stop")


# ------------------------------------------------------------------------------------------------ waits


def test_still_moving_waits_while_the_controller_runs_or_a_submit_of_this_tick_waits():
    bundle = bundle_for()
    assert tick("StillMoving", jtc=status("running"), executing=Executing()) == ("RUNNING", {})
    assert tick("StillMoving", jtc=status("done"), executing=Executing(active=bundle.place_segment)) == ("SUCCESS", {})
    # the status was published before the tick; the submit made in it shows on the executing port
    assert tick("StillMoving", jtc=status("done"), executing=Executing(pending=bundle.primary)) == ("RUNNING", {})
    assert tick("StillMoving", jtc=status("done", pending=("pick-1", 0.5)), executing=Executing()) == ("RUNNING", {})
    assert tick("StillMoving", jtc=status("aborted"), executing=Executing()) == ("FAILURE", {})
    assert tick("StillMoving", jtc=None, executing=None) == ("FAILURE", {})


# ------------------------------------------------------------------------------------------------ forward passes behind a call


def call_events(events: Events) -> list[dict]:
    return [{"part": event.state, **event.fields} for event in events.emitted if event.lane == "call"]


def test_detect_grasps_submits_once_polls_takes_the_photo_and_reports_its_timing():
    clock, events, seen = Clock(), Events(), []

    def detect(photo):
        seen.append(photo)
        return Proposals(stamp_s=photo.frame_stamp_s, tag=photo.tag, candidates=(candidate(),))

    table = wiring(detect=InlineCall(detect, latency_s=0.35, clock=clock.now_s), events=events)
    photo, memory = Frame("snapshot-9900", 9.9), {}
    assert tick("DetectGrasps", table, memory=memory, photo=photo, empty_looks=2) == ("RUNNING", {})
    clock.now = NOW + 0.2
    assert tick("DetectGrasps", table, memory=memory, now_s=clock.now, photo=photo, empty_looks=2) == ("RUNNING", {})
    clock.now = NOW + 0.35
    result, written = tick("DetectGrasps", table, memory=memory, now_s=clock.now, photo=photo, empty_looks=2)
    assert result == "SUCCESS" and seen == [photo]  # handed over once, as it is
    assert written["proposals"].stamp_s == 9.9 and written["empty_looks"] == 0 and written["photo"] is None
    assert memory == {}  # the call in flight lived in the node's own memory, and is gone
    (report,) = call_events(events)
    assert (report["part"], report["leaf"], report["where"]) == ("detect", "DetectGrasps", "inline")
    assert (report["started_s"], report["finished_s"]) == (NOW, pytest.approx(NOW + 0.35))
    assert report["took_s"] == pytest.approx(0.35) and report["error"] == ""


def test_detect_grasps_counts_an_empty_look_as_data_and_fails_on_a_failed_call():
    events = Events()
    nothing = InlineCall(lambda photo: Proposals(stamp_s=photo.frame_stamp_s, tag=photo.tag))
    result, written = tick("DetectGrasps", wiring(detect=nothing, events=events), photo=Frame("t", 9.9), empty_looks=2)
    assert result == "SUCCESS" and written["proposals"].candidates == () and written["empty_looks"] == 3

    def broken(photo):
        raise RuntimeError("detector fell over")

    result, written = tick("DetectGrasps", wiring(detect=InlineCall(broken), events=events), photo=Frame("t", 9.9))
    assert result == "FAILURE" and written == {"photo": None}  # the look is over: the photo is not tried again
    assert "detector fell over" in call_events(events)[-1]["error"]
    assert tick("DetectGrasps", wiring(detect=nothing, events=events), photo=None) == ("FAILURE", {})


def test_a_halt_cancels_the_call_in_flight_and_its_answer_is_never_delivered():
    clock, events = Clock(), Events()
    table = wiring(detect=InlineCall(lambda photo: Proposals(stamp_s=9.9, tag="t"), latency_s=1.0, clock=clock.now_s),
                   events=events)
    memory: dict = {}
    assert tick("DetectGrasps", table, memory=memory, photo=Frame("t", 9.9)) == ("RUNNING", {})
    pending = memory["pending"]
    halt("DetectGrasps", table, memory)
    assert memory == {} and pending.poll().error == "cancelled"
    assert call_events(events)[-1]["error"] == "cancelled"
    halt("DetectGrasps", table, memory)  # halting a leaf with nothing in flight changes nothing
    assert len(call_events(events)) == 1


def test_choose_grasp_takes_the_first_row_not_rejected_and_marks_the_list_spent_when_there_is_none():
    first, second = candidate("obj1"), candidate("obj2")
    proposals = Proposals(stamp_s=3.8, tag="snapshot-3800", candidates=(first, second))
    start, history, asked = rest_start(), PickHistory(), []

    def rank(proposals, start, history):
        asked.append((proposals, start, history))
        return [RankedGrasp(first, 1.0, {}, rejected="out of reach"), RankedGrasp(second, 0.5, {})]

    events = Events()
    result, written = tick("ChooseGrasp", wiring(rank=InlineCall(rank), events=events), proposals=proposals,
                           start=start, history=history, spent_stamp=-math.inf)
    assert result == "SUCCESS" and asked == [(proposals, start, history)]
    assert written["grasp"] is second and len(written["ranked"]) == 2 and "spent_stamp" not in written
    none_left = InlineCall(lambda proposals, start, history: [RankedGrasp(first, 1.0, {}, rejected="out of reach")])
    result, written = tick("ChooseGrasp", wiring(rank=none_left, events=events), proposals=proposals, start=start,
                           history=history, spent_stamp=-math.inf)
    assert result == "FAILURE" and written == {"spent_stamp": 3.8}
    empty = Proposals(stamp_s=6.2, tag="snapshot-6200")
    result, written = tick("ChooseGrasp", wiring(rank=InlineCall(lambda proposals, start, history: ()), events=events),
                           proposals=empty, start=start, history=history, spent_stamp=3.8)
    assert result == "FAILURE" and written == {"spent_stamp": 6.2}  # no grasps is spent too: the next entry looks again
    assert tick("ChooseGrasp", wiring(rank=none_left, events=events), proposals=None, start=start) == ("FAILURE", {})


def test_the_planning_leaves_put_the_planner_s_refusal_and_a_failed_call_on_plan_result():
    grasp, start, events = candidate(), rest_start(), Events()
    waypoints = PickWaypoints(grasp=grasp, place="metal", legs=())
    motion = motion_for(grasp, start)
    no_ik = PlanResult(failure=PlanFailure.NO_IK_SOLUTION, message="no yaw admits the grasp")

    def crash(**inputs):
        raise RuntimeError("planner child died")

    cases = (
        ("BuildWaypoints", "build_waypoints", {"grasp": grasp, "start": start}, "waypoints", waypoints),
        ("GenerateJointTrajectory", "generate_trajectory",
         {"waypoints": waypoints, "start": start, "executing": Executing()}, "motion", motion),
        ("PlanReady", "plan_ready", {"start": start, "executing": Executing()}, "ready",
         rules.ready_motion(rest_to_rest((("return", 0.6, (0.0, 0.0)),), start=(0.5, 0.2))[0], start)),
    )
    for leaf_id, part, inputs, port, value in cases:
        got = []

        def planner(value=value, got=got, **given):
            got.append(given)
            return value, PlanResult()

        result, written = tick(leaf_id, wiring(**{part: InlineCall(planner), "events": events}), **inputs)
        assert result == "SUCCESS" and written[port] is value and written["plan_result"].ok, leaf_id
        assert got == [inputs], f"{leaf_id}: the function gets the port values as they are"
        refusing = InlineCall(lambda **given: (None, no_ik))
        result, written = tick(leaf_id, wiring(**{part: refusing, "events": events}), **inputs)
        assert result == "FAILURE" and written == {"plan_result": no_ik}, leaf_id
        result, written = tick(leaf_id, wiring(**{part: InlineCall(crash), "events": events}), **inputs)
        assert result == "FAILURE" and written["plan_result"].failure is PlanFailure.CRASH, leaf_id
        assert "planner child died" in written["plan_result"].message
    assert [report["part"] for report in call_events(events)] == [part for _, part, _, _, _ in cases for _ in range(3)]


def test_view_clear_time_fills_the_motion_in_and_is_not_called_when_disabled():
    grasp, start, events = candidate(), rest_start(), Events()
    motion = motion_for(grasp, start, view_clear_s=None)
    filled = InlineCall(lambda motion: replace(motion, view_clear_s=2.5))
    result, written = tick("ViewClearTime", wiring(view_clear_time=filled, events=events), motion=motion)
    assert result == "SUCCESS" and written["motion"].view_clear_s == 2.5
    # disabled: no part is reached for (this table binds none), nothing is written
    assert tick("ViewClearTime", wiring(), motion=motion, enabled="false") == ("SUCCESS", {})
    assert tick("ViewClearTime", wiring(), motion=None, enabled="false") == ("FAILURE", {})
    assert tick("ViewClearTime", wiring(view_clear_time=filled, events=events), motion=None) == ("FAILURE", {})


def test_plan_contingencies_parses_its_literals_and_returns_the_bundle_with_reactions():
    bundle, events, got = bundle_for(), Events(), []
    ranked = (RankedGrasp(candidate(), 1.0, {}),)

    def plan_contingencies(plan, ranked, history, max_attempts, view_clear):
        got.append((max_attempts, view_clear))
        return with_contingencies(plan, reattempt=max_attempts >= 2)

    table = wiring(plan_contingencies=InlineCall(plan_contingencies), events=events)
    result, written = tick("PlanContingencies", table, plan=bundle, ranked=ranked, history=PickHistory(),
                           max_attempts="2", view_clear="false")
    assert result == "SUCCESS" and [reaction.kind for reaction in written["plan"].reactions] == [
        "place", "reattempt", "reattempt"]
    tick("PlanContingencies", table, plan=bundle, ranked=ranked, history=PickHistory(), max_attempts=None)
    assert got == [(2, False), (0, True)]  # an unset max_attempts plans nothing beside the place
    assert tick("PlanContingencies", table, plan=None, ranked=ranked) == ("FAILURE", {})


# ------------------------------------------------------------------------------------------------ the two-loop split


def test_the_two_fault_passes_have_their_function_s_arguments_as_input_ports():
    """As every forward pass: the input ports are the arguments the wiring table declares for the part, which has a
    default of None (a cell that binds none still builds; TWO_LOOPS 6)."""
    source = (PACKAGE / "pick_loop" / "bt_parts.py").read_text()
    for leaf_id, part in FAULT_PASSES.items():
        declared = re.search(rf"^    {part}: Any = None  # {part}\(([^)]*)\)", source, re.M)
        assert declared, f"bt_parts.CellWiring does not declare {part}(...)"
        arguments = tuple(name.strip() for name in declared.group(1).split(","))
        ports = PICK_LEAVES[leaf_id].ports
        inputs = tuple(name for name, port in ports.items() if port.get("direction", "input") != "output")
        assert inputs == arguments, f"{leaf_id}: input ports {inputs}, {part}{arguments}"


def test_is_true_is_present_and_truthy():
    """TWO_LOOPS 1.2 (critique 36): a False flag, the text "false" and an absent value all fail."""
    for value in (True, "true", "True", 1, "1"):
        assert answer("IsTrue", value=value) == "SUCCESS", value
    for value in (False, "false", None, 0, "", "0"):
        assert answer("IsTrue", value=value) == "FAILURE", value
    assert tick("IsTrue") == ("FAILURE", {})  # the port not given at all


def test_no_fault_passes_only_when_no_fault_is_offered():
    fault = LoopFault("write_refused", "trip", "the plant refused a write", 3.0, "control-1")
    assert answer("NoFault", fault=None) == "SUCCESS" and answer("NoFault", fault=fault) == "FAILURE"


def test_view_clears_at_is_view_is_clear_at_zero_lead_and_arms_the_photo_ahead_with_one():
    """TWO_LOOPS 3.4: SUCCESS when the loop time the view clears is within `within_s` of now; the time goes out on
    `clear_at_s` for TriggerCamera. At a lead of 0 it is today's ViewIsClear."""
    place = bundle_for().place_segment  # clears the view 0.5 s in
    flying = Executing(active=place)
    for clock_s in (0.3, 0.45, 0.4999999, 0.5, 0.7):
        jtc = status(clock_s=clock_s, active=place.name)
        result, written = tick("ViewClearsAt", jtc=jtc, executing=flying)
        assert result == answer("ViewIsClear", jtc=jtc, executing=flying), clock_s
        assert (written == {}) == (result == "FAILURE")
        if result == "SUCCESS":
            assert written["clear_at_s"] == pytest.approx(NOW + 0.5 - clock_s)
    result, written = tick("ViewClearsAt", jtc=status(clock_s=0.45, active=place.name), executing=flying,
                           within_s="0.1")
    assert result == "SUCCESS" and written["clear_at_s"] == pytest.approx(NOW + 0.05)  # armed 50 ms ahead
    assert tick("ViewClearsAt", jtc=status(clock_s=0.3, active=place.name), executing=flying,
                within_s=0.1) == ("FAILURE", {})
    assert tick("ViewClearsAt", jtc=status(clock_s=0.45, active=place.name, pending=("x", 0.6)), executing=flying,
                within_s=1.0) == ("FAILURE", {})  # a switch is pending: the arm moves again


def test_view_clears_at_treats_a_handed_down_primary_the_controller_does_not_name_as_pending():
    """Ruling R24 (dispatcher, 2026-12-03; TWO_LOOPS 2.4): `handed_down` names a primary the planning tree handed down
    that {executing} does not name yet; ViewClearsAt answers as for a pending switch (FAILURE: the arm moves into the
    view). Empty or unset (the unsplit tree): today's answer. Named by {executing}: {executing} decides."""
    place = bundle_for().place_segment  # clears the view 0.5 s in
    flying = Executing(active=place)
    jtc = status(clock_s=0.7, active=place.name)
    clear = tick("ViewClearsAt", jtc=jtc, executing=flying)
    assert clear[0] == "SUCCESS"
    assert tick("ViewClearsAt", jtc=jtc, executing=flying, handed_down="") == clear
    assert tick("ViewClearsAt", jtc=jtc, executing=flying, handed_down="pick-680") == ("FAILURE", {})
    assert tick("ViewClearsAt", jtc=jtc, executing=flying, handed_down="pick-680", within_s=1.0) == ("FAILURE", {})
    assert tick("ViewClearsAt", jtc=jtc, executing=flying, handed_down=place.name) == clear  # named: {executing} rules


def test_trigger_camera_stamps_the_later_of_now_and_the_clear_time():
    camera = Camera()
    tick("TriggerCamera", wiring(camera=camera), now_s=4.15, at_s=4.2)
    tick("TriggerCamera", wiring(camera=camera), now_s=4.15, at_s=4.0)  # the clear time is already past: now
    result, written = tick("TriggerCamera", wiring(camera=camera), now_s=4.15, at_s=None)
    assert camera.triggers == [(4.2, "snapshot-4200"), (4.15, "snapshot-4150"), (4.15, "snapshot-4150")]
    assert result == "SUCCESS" and written == {"photo_tag": PhotoRequest(tag="snapshot-4150", stamp_s=4.15)}


def test_hold_at_measured_holds_the_controller_where_the_arm_was_measured():
    """TWO_LOOPS 4.3 (K8, accepted by R21): while the plant refuses writes, the controller is re-held at this
    period's measured joints with a one-sample trajectory from the next tick, so the first accepted write commands
    where the arm is. The measured state goes along (a start from rest is checked against it)."""
    controller = Controller()
    measured = JointState(name=("extra", *JOINTS), position=np.array([9.0, 0.31, -0.12]), velocity=np.zeros(3))
    result, written = tick("HoldAtMeasured", wiring(jtc=controller), now_s=4.15, jtc=status("running"),
                           state=measured)
    assert (result, written) == ("SUCCESS", {})
    ((name, at_s, sent_measured, trajectory),) = controller.submits
    assert name == "hold-4150" and at_s is None and sent_measured is measured
    assert tuple(trajectory.joint_names) == JOINTS and len(trajectory) == 1
    assert np.array_equal(trajectory.positions[0], [0.31, -0.12]) and np.all(trajectory.velocities == 0.0)
    refusing = Controller(answer=REFUSED)
    assert tick("HoldAtMeasured", wiring(jtc=refusing), jtc=status("running"), state=measured) == ("FAILURE", {})
    assert tick("HoldAtMeasured", wiring(jtc=controller), jtc=status("running"), state=None) == ("FAILURE", {})
    assert len(controller.submits) == 1  # no measurement: nothing sent


def test_plan_place_is_a_forward_pass_and_fails_no_place_planner_when_none_is_bound():
    events, start, bundle = Events(), rest_start(), bundle_for()
    result, written = tick("PlanPlace", wiring(), start=start, plan=bundle)
    assert result == "FAILURE" and written["plan_result"].message.startswith("no_place_planner")
    assert written["plan_result"].failure is PlanFailure.INVALID_REQUEST
    place = rules.ready_motion(bundle.place_segment.trajectory, start)
    got = []

    def plan_place(start, plan):
        got.append((start, plan))
        return place, PlanResult()

    result, written = tick("PlanPlace", wiring(plan_place=InlineCall(plan_place), events=events), start=start,
                           plan=bundle)
    assert result == "SUCCESS" and written["place"] is place and got == [(start, bundle)]
    assert [report["part"] for report in call_events(events)] == ["plan_place"]
    assert tick("PlanPlace", wiring(plan_place=InlineCall(plan_place), events=events), start=None,
                plan=bundle) == ("FAILURE", {})


def test_clear_fault_asks_the_cell_and_writes_what_it_cleared_or_why_not():
    from robot_skills.pick_loop.bt_types import ClearVerdict

    events = Events()
    fault = LoopFault("write_refused", "trip", "", 3.0, "control-1")
    asked = []

    def clear(fault, jtc):
        asked.append((fault, jtc))
        return ClearVerdict(True, "")

    aborted = status("aborted")
    result, written = tick("ClearFault", wiring(clear=InlineCall(clear), events=events), fault=fault, jtc=aborted)
    assert result == "SUCCESS" and written == {"cleared": fault} and asked == [(fault, aborted)]
    result, written = tick("ClearFault", wiring(clear=InlineCall(clear), events=events), fault=None, jtc=aborted)
    assert result == "SUCCESS" and written == {} and asked[-1] == (None, aborted)  # an abort alone: asked, nothing to mark
    refusing = InlineCall(lambda fault, jtc: ClearVerdict(False, "drive_fault_latched"))
    result, written = tick("ClearFault", wiring(clear=refusing, events=events), fault=fault, jtc=aborted)
    assert result == "FAILURE" and written == {"refused": "drive_fault_latched"}
    # WHY no `refused` when the call itself failed (Zach, 2026-12-02, ruling R20: "a function that raised or timed out
    # ... never the end of the run"; only the cell refusing to clear ends it): `refused` is the port Recover latches
    # into a run end, so a clear that raised (a transient bus timeout in the rig's recovery) is a FAILURE that is
    # asked again on the next tick, its error in the ledger's call record
    result, written = tick("ClearFault", wiring(clear=InlineCall(lambda fault, jtc: 1 / 0), events=events),
                           fault=fault, jtc=aborted)
    assert result == "FAILURE" and written == {}
    assert "ZeroDivisionError" in call_events(events)[-1]["error"]
    assert [report["part"] for report in call_events(events)] == ["clear"] * 4


class Handoff:
    """Stands in for `bt_handoff.Handoff` on the planning side: what was staged, and the answers of one up record."""

    def __init__(self, answers=None) -> None:
        self.staged, self.answers, self.tick = [], dict(answers or {}), 3
        self._count = 0

    def fresh_id(self, subtree):
        self._count += 1
        return f"{subtree}-{self.tick}-{self._count}"

    def stage(self, request):
        self.staged.append(request)

    def answer(self, subtree, request_id):
        found = self.answers.get(subtree)
        return found if found is not None and found.id == request_id else None


def test_the_hand_down_bodies_mirror_their_subtree_s_ports_and_name_what_they_hand_down():
    from robot_skills.pick_loop.bt_handoff import CONTROL_PORTS

    # WHY one written port (ruling R24, dispatcher 2026-12-03): ExecuteGraspMotion's body names the primary it handed
    # down on {handed_down}, thread planning's only key, after its subtree's ports; every other port is read only
    planning_only = {"HandDownExecuteGraspMotion": ["handed_down"]}
    for leaf_id, subtree in HAND_DOWNS.items():
        leaf = PICK_LEAVES[leaf_id]
        declared = REPO.subtrees[subtree].ports
        own = planning_only.get(leaf_id, [])
        assert list(leaf.ports) == [*declared, *own], f"{leaf_id}: one port per port of {subtree}, in its order"
        assert all(port.get("direction", "input") == "input" for name, port in leaf.ports.items() if name not in own), (
            f"{leaf_id} writes nothing of its subtree's: the planning period writes what comes up")
        assert all(leaf.ports[name]["direction"] == "output" and not leaf.ports[name].get("hands_down")
                   for name in own), leaf_id
        handed = {name for name, port in leaf.ports.items() if port.get("hands_down")}
        assert handed == set(declared) - set(CONTROL_PORTS), leaf_id
    assert {name for name, port in PICK_LEAVES["HandDownExecuteGraspMotion"].ports.items()
            if port.get("hands_down")} == {"plan", "stopping", "decision_lead_ticks"}


def test_hand_down_execute_grasp_motion_stages_the_plan_every_tick_and_mirrors_the_answer():
    """TWO_LOOPS 2.1-2.2: RUNNING until the up record answers for this plan id (P2: StillMoving is never asked before
    {executing} shows the new segment), then the newest answer for it every tick; a re-tick re-stages the same id."""
    from robot_skills.pick_loop.bt_types import Answer

    bundle = bundle_for()
    handoff = Handoff()
    table = wiring(handoff=handoff)
    ports = {"plan": bundle, "stopping": "false", "decision_lead_ticks": 1, "jtc": status(), "executing": Executing()}
    # R24: while staged and neither answered nor named by {executing}, the primary is on {handed_down}
    waiting = {"handed_down": bundle.primary.name}
    assert tick("HandDownExecuteGraspMotion", table, **ports) == ("RUNNING", waiting)
    assert tick("HandDownExecuteGraspMotion", table, **ports) == ("RUNNING", waiting)
    first, second = handoff.staged
    assert first.subtree == "ExecuteGraspMotion" and first.id == second.id == bundle.id
    assert dict(first.inputs) == {"plan": bundle, "stopping": "false", "decision_lead_ticks": 1}
    handoff.answers["ExecuteGraspMotion"] = Answer("ExecuteGraspMotion", "another-plan", "FAILURE", 4)
    assert tick("HandDownExecuteGraspMotion", table, **ports) == ("RUNNING", waiting)
    handoff.answers["ExecuteGraspMotion"] = Answer("ExecuteGraspMotion", bundle.id, "SUCCESS", 5)
    assert tick("HandDownExecuteGraspMotion", table, **ports) == ("SUCCESS", {"handed_down": ""})  # open: call me again
    handoff.answers["ExecuteGraspMotion"] = Answer("ExecuteGraspMotion", bundle.id, "FAILURE", 6)
    assert tick("HandDownExecuteGraspMotion", table, **ports) == ("FAILURE", {"handed_down": ""})  # over: read {outcome}
    staged = len(handoff.staged)
    assert tick("HandDownExecuteGraspMotion", table, **{**ports, "plan": None}) == ("FAILURE", {"handed_down": ""})
    assert len(handoff.staged) == staged  # no plan: nothing handed down, as the unsplit table fails at once


def test_hand_down_execute_grasp_motion_clears_handed_down_once_the_controller_names_the_primary():
    """Ruling R24 (dispatcher, 2026-12-03): {handed_down} names the primary only until the up record's {executing}
    names it as pending or active; from then {executing} itself holds the arm in the view."""
    bundle = bundle_for()
    table = wiring(handoff=Handoff())
    ports = {"plan": bundle, "stopping": "false", "decision_lead_ticks": 1, "jtc": status()}
    for executing in (Executing(pending=bundle.primary), Executing(active=bundle.primary)):
        assert tick("HandDownExecuteGraspMotion", table, executing=executing, **ports) == ("RUNNING", {"handed_down": ""})
    other = bundle.place_segment  # another segment named: the primary is still only handed down
    assert tick("HandDownExecuteGraspMotion", table, executing=Executing(active=other), **ports) == (
        "RUNNING", {"handed_down": bundle.primary.name})


def test_a_one_shot_hand_down_keeps_its_id_until_answered_and_a_halt_forgets_it():
    from robot_skills.pick_loop.bt_types import Answer

    handoff, memory = Handoff(), {}
    table = wiring(handoff=handoff)
    ready = rules.ready_motion(bundle_for().place_segment.trajectory, rest_start())
    ports = {"motion": ready, "from_rest": "false", "after_abort": "false", "jtc": status(), "executing": Executing()}
    assert tick("HandDownSubmitMotion", table, memory=memory, **ports) == ("RUNNING", {})
    assert tick("HandDownSubmitMotion", table, memory=memory, **ports) == ("RUNNING", {})
    first, again = handoff.staged
    assert first.id == again.id == "SubmitMotion-3-1" and first is again  # one request, kept in node memory
    assert dict(first.inputs) == {"motion": ready, "from_rest": "false", "after_abort": "false"}
    handoff.answers["SubmitMotion"] = Answer("SubmitMotion", "SubmitMotion-3-1", "FAILURE", 9,
                                             SubmitAnswer(False, "in_the_past"))
    assert tick("HandDownSubmitMotion", table, memory=memory, **ports) == ("FAILURE", {})
    halted = {}
    assert tick("HandDownTurnBack", table, memory=halted, motion=ready) == ("RUNNING", {})
    halt("HandDownTurnBack", table, halted)
    assert halted == {}, "a halt forgets the id; a late answer for it is never mirrored"
    assert tick("HandDownTurnBack", table, memory=halted, motion=ready) == ("RUNNING", {})
    assert handoff.staged[-1].id == "TurnBack-3-3"
    with pytest.raises(LookupError, match="handoff"):  # the planning wiring binds a hand-off; a table without one is a mistake
        tick("HandDownCancelQueuedPick", wiring(), memory={}, plan=bundle_for())


def test_plan_active_with_ran_answers_whether_the_controller_ran_the_bundle():
    """Exposed by R27's tally (2026-12-03): ControlTree's CloseOnFault scores the open attempt at the fault only if the
    controller ran it; a pick only queued behind another segment when the fault comes is `lost`. `ran="true"`:
    FAILURE only when the controller names another active segment and not this bundle's (at most queued behind it);
    with no active segment named it cannot tell, and answers SUCCESS (the fault is scored as before). The default
    keeps the reaction table's rule (active or pending)."""
    bundle = bundle_for()
    place = bundle.place_segment
    other = bundle_for(grasp=candidate(object_id="other"), start=rest_start(stamp_s=9.0)).place_segment
    assert other.name not in (bundle.primary.name, place.name)
    queued = Executing(active=other, pending=bundle.primary)
    assert answer("PlanActive", plan=bundle, executing=queued) == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=queued, ran="true") == "FAILURE"
    assert answer("PlanActive", plan=bundle, executing=queued, ran=True) == "FAILURE"
    assert answer("PlanActive", plan=bundle, executing=Executing(active=other), ran="true") == "FAILURE"
    assert answer("PlanActive", plan=bundle, executing=Executing(active=bundle.primary), ran="true") == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=Executing(active=place), ran="true") == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=Executing(active=bundle.primary, pending=place),
                  ran="true") == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=Executing(), ran="true") == "SUCCESS"
    assert answer("PlanActive", plan=bundle, executing=Executing(), ran="false") == "FAILURE"
    assert answer("PlanActive", plan=None, executing=queued, ran="true") == "FAILURE"
