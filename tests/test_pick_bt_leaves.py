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
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the leaves (robot_skills[bt])")
from robot_bt.call import InlineCall  # noqa: E402
from robot_bt.engine import TreeBuilder  # noqa: E402
from robot_bt.repo import Repo, leaf_files  # noqa: E402
from robot_bt.swap import TreeRefused  # noqa: E402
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
    PlanTiming,
    Proposals,
    SubmitRefusal,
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
              "OutcomeIs", "PlanActive", "PlanFailedWith", "ProposalsUnused", "StartsBefore", "ViewIsClear")
SAME_TICK = ("CancelPending", "MakeBundle", "MarkSpent", "NextRanked", "NoteLatency", "ReactionFor", "RecordDecision",
             "RecordLoop", "ScoreAttempt", "StartFromRest", "StartOnTheMove", "SubmitTrajectory", "Tally",
             "TriggerCamera")
FORWARD_PASSES = {"DetectGrasps": "detect", "ChooseGrasp": "rank", "BuildWaypoints": "build_waypoints",
                  "GenerateJointTrajectory": "generate_trajectory", "ViewClearTime": "view_clear_time",
                  "PlanContingencies": "plan_contingencies", "PlanReady": "plan_ready"}
WAITS = ("AwaitPhoto", "StillMoving")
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
    assert set(PICK_LEAVES) == {*CONDITIONS, *SAME_TICK, *FORWARD_PASSES, *WAITS}
    assert len(PICK_LEAVES) == 36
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
    for leaf_id, part in FORWARD_PASSES.items():
        assert PICK_LEAVES[leaf_id].module.USES == (part, "events"), leaf_id
    assert {leaf_id for leaf_id, leaf in PICK_LEAVES.items() if "jtc" in leaf.module.USES} == {
        "StartFromRest", "StartOnTheMove", "SubmitTrajectory", "CancelPending"}
    assert {leaf_id for leaf_id, leaf in PICK_LEAVES.items() if "camera" in leaf.module.USES} == {
        "TriggerCamera", "AwaitPhoto"}


def _pick_leaf_files() -> list[Path]:
    files = [PACKAGE / leaf.file for leaf in PICK_LEAVES.values()]
    assert len(files) == 36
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
    controller = Controller()
    table = wiring(jtc=controller)
    result, written = tick("StartFromRest", table, jtc=status("done", clock_s=1.2, active="ready-0"),
                           executing=Executing())
    start = written["start"]
    assert result == "SUCCESS" and controller.asked == [1.2]
    assert start.at_s is None and start.owner == "ready-0" and start.stamp_s == NOW
    assert tuple(start.state.name) == JOINTS and np.all(start.state.velocity == 0.0)  # a hold: at rest whatever was sampled
    for moving in (status("running"), status("aborted"), status("done", pending=("pick-1", 0.5))):
        assert tick("StartFromRest", table, jtc=moving, executing=Executing()) == ("FAILURE", {})


def test_start_on_the_move_predicts_the_state_at_the_time_its_policy_names():
    bundle = bundle_for()
    place = bundle.place_segment
    flying = Executing(active=place)
    running = status(clock_s=0.2, active=place.name, remaining=place.duration_s - 0.2)
    timing = PlanTiming(assumed_s=0.1)
    controller = Controller()
    table = wiring(jtc=controller)
    assert tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="never") == ("FAILURE", {})
    result, written = tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="end")
    assert result == "SUCCESS" and written["start"].at_s == pytest.approx(place.duration_s)
    result, written = tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="handover")
    assert written["start"].at_s == pytest.approx(place.release_end_s) and written["start"].bottleneck == "arm"
    result, written = tick("StartOnTheMove", table, jtc=running, executing=flying, plan_timing=timing, at="now")
    assert written["start"].at_s == pytest.approx(0.2 + 0.1 + 0.05)  # clock + the lead + the leaf's own margin
    assert controller.asked[-1] == written["start"].at_s and np.allclose(written["start"].state.velocity, [0.3, -0.1])
    on_the_pick = Executing(active=bundle.primary)
    assert tick("StartOnTheMove", table, jtc=status(clock_s=0.2, active=bundle.primary.name), executing=on_the_pick,
                plan_timing=timing, at="handover") == ("FAILURE", {})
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
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=bundle, jtc=status("running"),
                           state=measured, executing=Executing())
    name, at_s, sent_measured, trajectory = controller.submits[0]
    assert result == "SUCCESS" and (name, at_s, sent_measured) == (bundle.primary.name, 0.5, None)
    assert trajectory is bundle.primary.trajectory  # the object itself: no copy
    assert written == {"submission": ACCEPTED, "executing": Executing(pending=bundle.primary)}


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
    assert isinstance(written["submission"], SubmitRefusal) and written["submission"].reason == "not_at_rest"
    assert "executing" not in written
    timed = bundle_for(start=rest_start(owner="place-1", at_s=0.5))
    result, written = tick("SubmitTrajectory", wiring(jtc=controller), motion=timed, jtc=status("done"),
                           state=measured, from_rest="true", executing=Executing())
    assert result == "SUCCESS" and controller.submits[1][1:3] == (None, measured)


def test_submit_trajectory_reports_a_refusal_and_an_unset_motion_as_data():
    refusing = Controller(answer=REFUSED)
    timed = bundle_for(start=rest_start(owner="place-1", at_s=0.5))
    result, written = tick("SubmitTrajectory", wiring(jtc=refusing), motion=timed, jtc=status("running"),
                           executing=Executing())
    assert result == "FAILURE" and written == {"submission": REFUSED}  # executing keeps what it had
    result, written = tick("SubmitTrajectory", wiring(jtc=refusing), motion=None, jtc=status("done"),
                           executing=Executing())
    assert result == "FAILURE" and written["submission"].reason == "no_motion" and len(refusing.submits) == 1
    assert written["submission"].accepted is False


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
