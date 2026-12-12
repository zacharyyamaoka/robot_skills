"""Every pick tree ticked on a scripted cell, before any real cell (pick stack redo, design build step 3b, 2026-12-02).

The REAL leaf files and the REAL tree files are loaded; what is scripted is the cell behind the wiring table: a
time-exact joint trajectory controller, a triggered camera, a tray of objects, and the seven functions (detect, rank,
waypoints, trajectory, view-clear time, contingencies, ready), each bound through robot_bt's `InlineCall`, with a
latency on the loop clock where a scenario asks for one. The events part is the real `PickLedger`.

One control period is the fixed order Zach set on 2026-12-02 (decision D1: "one process, one thread, one fixed order
per control period"): publish the loop's inputs on the blackboard -> `Simulator.tick_once()` -> the controller's tick
-> the clock moves -> the ledger observes. The clock is fake: a tick is `dt` whatever the wall says.

Scenarios are data: `src/robot_skills/tasks/scenarios/pick_trees/*.json` (what the cell does, what happens when, what
must come out). `test_bt_trees_two_engines.py` replays the same files through both tree controllers.

What the scripted world knows that no tree does, so a tree cannot pass by agreeing with itself: which object is
really in the jaw (`World.in_jaw`), which objects really reached their bin (`World.placed`), and every submit the
controller was really given.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the trees (robot_skills[bt])")
from robot_behaviour_tree.call import InlineCall  # noqa: E402
from robot_behaviour_tree.engine import Simulator  # noqa: E402
from robot_behaviour_tree.repo import Repo  # noqa: E402
from robot_msgs.manipulation import PlanFailure, PlanResult  # noqa: E402
from robot_msgs.sensor import JointState  # noqa: E402
from robot_skills.pick_loop import bt_functions as rules  # noqa: E402
from robot_skills.pick_loop.bt_parts import CellWiring, jtc_status  # noqa: E402
from robot_skills.pick_loop.bt_types import (  # noqa: E402
    Executing,
    PhotoRequest,
    PickHistory,
    PickOutcome,
    PickWaypoints,
    PlannedMotion,
    PlanTiming,
    Proposals,
    ReadyMotion,
    StartState,
)
from robot_skills.pick_loop.grasp_rank import RankedGrasp  # noqa: E402
from robot_skills.pick_loop.ledger import PickLedger  # noqa: E402
from robot_skills.pick_loop.loop import DROP_AT_LIFT, LoopEvent  # noqa: E402
from test_pick_bt_functions import EMPTY, HELD, JOINTS, candidate, rest_to_rest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "robot_skills"
SCENARIO_DIR = PACKAGE / "tasks" / "scenarios" / "pick_trees"
PICK_SUBTREES = ("GetGrasp", "PlanGraspMotion", "ExecuteGraspMotion", "GoToReady", "WindDown", "RefreshProposals",
                 "PrepareProposals")
PICK_LOOPS = ("PickLoopSequential", "PickLoopContingent", "PickLoopConcurrent")
#: The subtrees the two-loop split extracts from the ten (TWO_LOOPS.md 1.1, 4.4: the controller commands of GoToReady
#: and WindDown, Recover's settle, Recover). Linked beside the ten so the trees that call them load; each is ticked
#: only through its caller, and one that is not written yet is not linked.
SPLIT_SUBTREES = ("SubmitMotion", "TurnBack", "CancelQueuedPick", "SettleHand", "Recover")
#: Skill subtrees a pick tree calls that are not pick trees themselves: GetGrasp's belt search (Zach, 2026-12-04),
#: ticked only when a cell sets `belt_search_after_looks` (tests/test_search_belt.py).
CALLED_SUBTREES = ("SearchBelt",)
#: Their leaves, which declare no USES (not pick leaves: a cell binds their parts only when it turns the search on).
CALLED_LEAVES = ("plan_belt_search", "next_belt_leg", "move_belt", "look_for_items", "watch_for_items", "item_in_view",
                 "belt_search_over", "give_up_belt_search")
READY = (0.0, 0.0)
BIN = (-0.6, 0.3)
TOLERANCE_S = 1e-9

# ------------------------------------------------------------------------------------------------ harness trees
# A subtree is ticked the way the loops call it: its ports connected to root entries. These exist only in the test's
# tree folder (never in the package): the ten real files are linked beside them.

EXECUTE = ('<SubTree ID="ExecuteGraspMotion" plan="{plan}" jtc="{jtc}" grasp_status="{grasp_status}" state="{state}" '
           'stopping="STOPPING" decision_lead_ticks="{decision_lead_ticks}" executing="{executing}" '
           'outcome="{outcome}" attempt="{attempt}" submission="{submission}"/>')
RUN_GRASP_MOTION = f"""<Sequence name="RunGraspMotion">
      <ForceSuccess name="UntilTheAttemptIsOver">
        <ReactiveSequence name="ReactWhileMoving">
          {EXECUTE}
          <StillMoving jtc="{{jtc}}" executing="{{executing}}"/>
        </ReactiveSequence>
      </ForceSuccess>
      <OutcomeIs outcome="{{outcome}}" result="success"/>
    </Sequence>"""
HARNESSES = {
    "RunGraspMotionHarness": RUN_GRASP_MOTION.replace("STOPPING", "false"),
    "FinishThePickHarness": RUN_GRASP_MOTION.replace("STOPPING", "true"),
    "GetGraspHarness": (
        '<SubTree ID="GetGrasp" jtc="{jtc}" state="{state}" history="{history}" outcome="{outcome}" '
        'pending_plan="{nothing_pending}" start_at="{start_at}" plan_timing="{plan_timing}" view_clear="true" '
        'proposals_max_age_s="{proposals_max_age_s}" plan_deadline_s="{plan_deadline_s}" executing="{executing}" '
        'request="{source_request}" sample="{source_sample}" proposals="{proposals}" spent_stamp="{spent_stamp}" '
        'empty_looks="{empty_looks}" submission="{submission}" grasp="{grasp}" ranked="{ranked}" start="{start}"/>'),
    "PlanGraspMotionHarness": (
        '<Sequence name="PlanOnce"><UnsetBlackboard name="ForgetLastPlan" key="plan"/>'
        '<SubTree ID="PlanGraspMotion" ranked="{ranked}" start="{start}" executing="{executing}" history="{history}" '
        'max_attempts="{max_attempts}" view_clear="true" plan_deadline_s="{plan_deadline_s}" grasp="{grasp}" '
        'plan_timing="{plan_timing}" spent_stamp="{spent_stamp}" plan="{plan}" plan_result="{plan_result}"/>'
        '</Sequence>'),
    "GoToReadyHarness": (
        '<SubTree ID="GoToReady" jtc="{jtc}" state="{state}" plan_timing="{plan_timing}" view_clear="true" '
        'plan_deadline_s="{plan_deadline_s}" executing="{executing}" submission="{submission}"/>'),
    "RefreshProposalsHarness": (
        '<SubTree ID="RefreshProposals" jtc="{jtc}" executing="{executing}" request="{source_request}" '
        'sample="{source_sample}" empty_looks="{empty_looks}" proposals="{proposals}"/>'),
    "PrepareProposalsHarness": (
        '<SubTree ID="PrepareProposals" jtc="{jtc}" executing="{executing}" request="{source_request}" '
        'sample="{source_sample}"/>'),
}


def make_tree_folder(folder: Path) -> Path:
    """A tree folder holding the real pick leaves and the ten real trees (links, so the files ticked are the files in
    the package) plus the harness trees."""
    leaves = folder / "skills" / "leaves"
    leaves.mkdir(parents=True)
    for path in sorted((PACKAGE / "skills" / "leaves").glob("*.py")):
        if path.name.startswith("_") or "\nUSES = " in path.read_text() or path.stem in CALLED_LEAVES:
            os.symlink(path, leaves / path.name)
    for layer, names in (("skills", PICK_SUBTREES + SPLIT_SUBTREES + CALLED_SUBTREES), ("tasks", PICK_LOOPS)):
        (folder / layer / "trees").mkdir(parents=True, exist_ok=True)
        for name in names:
            source = PACKAGE / layer / "trees" / f"{name}.xml"
            if name in SPLIT_SUBTREES and not source.exists():
                continue
            os.symlink(source, folder / layer / "trees" / f"{name}.xml")
    for name, body in HARNESSES.items():
        (folder / "tasks" / "trees" / f"{name}.xml").write_text(
            f'<root BTCPP_format="4">\n  <BehaviorTree ID="{name}">\n    {body}\n  </BehaviorTree>\n</root>\n')
    return folder


@pytest.fixture(scope="session")
def tree_folder(tmp_path_factory) -> Path:
    return make_tree_folder(tmp_path_factory.mktemp("pick_trees"))


# ------------------------------------------------------------------------------------------------ the scripted cell


_REPOS: dict[Path, Repo] = {}


def repo_of(folder: Path) -> Repo:
    """The tree folder, loaded once: leaf files are stateless, so every run may share them."""
    if folder not in _REPOS:
        _REPOS[folder] = Repo.load(folder)
    return _REPOS[folder]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def now_s(self) -> float:
        return self.now


@dataclass(frozen=True)
class Answer:
    """What the controller answers a submit with: the five attributes of robot_controllers' `Submission`."""

    accepted: bool
    reason: str = ""
    detail: str = ""
    at_s: float | None = None
    replaced: str = ""


@dataclass(frozen=True)
class ControllerEvent:
    kind: str
    name: str
    clock_s: float


def hold_at(position):
    """A short trajectory that stays where the arm is: what a controller is built on (it has no idle state)."""
    trajectory, _ = rest_to_rest((("hold", 0.02, tuple(position)),), start=tuple(position))
    return trajectory


def predicted(trajectory, clock_s: float, pending, at_s: float):
    """What the scripted controller commands at `at_s` on its active clock: the active trajectory, or the pending one
    from its switch time; held at rest after the end."""
    clock = float(at_s)
    if pending is not None:
        switch_s = clock_s if pending[1] is None else pending[1]
        if at_s >= switch_s:
            trajectory, clock = pending[2], float(at_s) - switch_s
    times = np.asarray(trajectory.t, dtype=float) - float(trajectory.t[0])
    position = np.array([np.interp(clock, times, trajectory.positions[:, joint]) for joint in range(len(JOINTS))])
    velocity = np.array([np.interp(clock, times, trajectory.velocities[:, joint]) for joint in range(len(JOINTS))])
    if clock >= times[-1]:
        velocity = np.zeros(len(JOINTS))
    return position, velocity, np.zeros(len(JOINTS))


@dataclass(frozen=True)
class ScriptedPrediction:
    """The scripted controller's `prediction()`: its trajectory, clock and pending switch at one instant (each is
    replaced whole by the controller, never changed in place)."""

    trajectory: object
    clock_s: float
    pending: tuple | None

    def predicted_state(self, at_s: float):
        return predicted(self.trajectory, self.clock_s, self.pending, at_s)


class ScriptedController:
    """The `jtc` part: one active trajectory, one pending one, and a switch that is exact in time.

    The contract of robot_controllers' JointTrajectoryController that the trees lean on: a submit for "the next
    tick" (`at_s=None`) starts at t = 0 on the next tick; a timed one switches on the tick whose clock crosses
    `at_s`, with the overshoot carried; a time behind the clock is refused `in_the_past`; a refusal changes nothing.
    It checks no continuity (a scenario scripts a refusal by name instead)."""

    def __init__(self, position, *, refuse=None, on_submit=None) -> None:
        self.trajectory = hold_at(position)
        self.active_name = "hold"
        self.clock_s = float(self.trajectory.t[-1])  # built holding: done from the first period
        self._pending: tuple[str, float | None, object] | None = None
        self.aborted = False
        self.refuse = {name: list(reasons) for name, reasons in (refuse or {}).items()}
        self.on_submit = on_submit
        self.submits: list[tuple[str, float | None, str]] = []  # (name, at_s, "accepted" or the refusal)
        self.measured_given: list[tuple[str, bool]] = []
        self.ticks = 0
        self.submit_ticks: list[int] = []
        self.activations: list[tuple[int, str]] = []  # (controller tick, name)
        self._events: list[ControllerEvent] = []

    @property
    def end_s(self) -> float:
        return float(self.trajectory.t[-1] - self.trajectory.t[0])

    @property
    def status(self) -> str:
        if self.aborted:
            return "aborted"
        return "done" if self.clock_s + TOLERANCE_S >= self.end_s else "running"

    @property
    def time_remaining_s(self) -> float:
        return max(self.end_s - self.clock_s, 0.0) if self.status == "running" else 0.0

    @property
    def pending(self):
        return None if self._pending is None else (self._pending[0], self._pending[1])

    def submit(self, trajectory, *, at_s=None, name="", measured=None) -> Answer:
        reason = ""
        scripted = next((key for key in self.refuse if key == name or (key.endswith("*") and name.startswith(key[:-1]))),
                        None)
        if scripted is not None and self.refuse[scripted]:
            reason = self.refuse[scripted].pop(0)
        elif at_s is not None and self.aborted:
            reason = "aborted"
        elif at_s is not None and at_s < self.clock_s - TOLERANCE_S:
            reason = "in_the_past"
        self.submits.append((name, None if at_s is None else round(float(at_s), 6), reason or "accepted"))
        self.measured_given.append((name, measured is not None))
        self.submit_ticks.append(self.ticks)
        if reason:
            answer = Answer(False, reason, f"{name} refused: {reason}", at_s, "")
        else:
            replaced = self._pending[0] if self._pending is not None else ""
            self._pending = (name, None if at_s is None else float(at_s), trajectory)
            answer = Answer(True, "", "accepted", at_s, replaced)
        if self.on_submit is not None:
            self.on_submit(name, at_s, answer)
        return answer

    def cancel_pending(self) -> bool:
        dropped, self._pending = self._pending, None
        return dropped is not None

    def predicted_state(self, at_s: float):
        return predicted(self.trajectory, self.clock_s, self._pending, at_s)

    def prediction(self) -> "ScriptedPrediction":
        """`predicted_state` frozen at this instant (robot_controllers `prediction()`): the loop puts it on the
        `{jtc}` snapshot, and later ticks and submits never change it."""
        return ScriptedPrediction(self.trajectory, self.clock_s, self._pending)

    def tick(self, state, dt: float):
        self.ticks += 1
        if self.aborted:
            if self._pending is None or self._pending[1] is not None:
                return None, {}
            # after an abort the one submit taken is from rest, and it runs from the next tick (joint_trajectory.py
            # `submit`: "the one form taken after an abort"); tests/test_scripted_controller_matches_jtc.py pins it
            self.aborted = False
        clock = self.clock_s + float(dt)
        if self._pending is not None:
            name, at_s, trajectory = self._pending
            if at_s is None or clock + TOLERANCE_S >= at_s:
                self.trajectory, self.active_name, self._pending = trajectory, name, None
                clock = 0.0 if at_s is None else max(clock - at_s, 0.0)
                self._events.append(ControllerEvent("activated", name, clock))
                self.activations.append((self.ticks, name))
        self.clock_s = clock
        return None, {}

    def drain_events(self):
        events, self._events = self._events, []
        return events


@dataclass(frozen=True)
class Frame:
    """A tagged camera frame, with the attributes of robot_models' `TaggedFrame`. `frame` is what was on the tray."""

    tag: str
    trigger_stamp_s: float
    frame: tuple[str, ...]
    frame_stamp_s: float
    skew_s: float = 0.0
    stale: bool = False


class ScriptedCamera:
    """The `camera` part: a trigger arms a tag; its frame is there `frame_delay_s` later (the next stream frame),
    showing the tray as it was then. The first `dead` triggers are never answered."""

    def __init__(self, world: "World", clock: Clock, *, frame_delay_s: float = 0.02, dead: int = 0) -> None:
        self.world, self.clock, self.frame_delay_s, self.dead = world, clock, float(frame_delay_s), int(dead)
        self.triggers: list[tuple[float, str]] = []
        self.trigger_status: list[str] = []  # the controller's status at each trigger
        self._armed: list[tuple[float, str]] = []

    def trigger(self, stamp_s: float, tag: str) -> None:
        self.triggers.append((float(stamp_s), tag))
        self.trigger_status.append(self.world.controller.status)
        self.world.ledger.emit(LoopEvent(t_s=float(stamp_s), lane="camera", state="trigger", fields={"tag": tag}))
        if len(self.triggers) > self.dead:
            self._armed.append((float(stamp_s), tag))

    def poll(self):
        now, due = self.clock.now, []
        for stamp_s, tag in list(self._armed):
            if now + TOLERANCE_S >= stamp_s + self.frame_delay_s:
                self._armed.remove((stamp_s, tag))
                due.append(Frame(tag, stamp_s, tuple(self.world.visible()), stamp_s + self.frame_delay_s,
                                 self.frame_delay_s))
        return due

    def service(self, now_s: float) -> None:
        """The loop's part of a streamed camera: nothing to do for this one."""


class RecordingLedger(PickLedger):
    """The real ledger as the `events` part, which also keeps the calls it was given (a test reads those)."""

    def __init__(self) -> None:
        self.events: list[LoopEvent] = []
        self.decisions: list[tuple] = []
        self.loops: list[tuple] = []
        super().__init__(self.events.append)

    def decision(self, plan, point, status, reaction, submission, outcome, now_s) -> None:
        accepted = reaction is not None and bool(getattr(submission, "accepted", False))
        # after a miss that switched to a re-attempt the port already holds the re-attempt's bundle: the decision
        # belongs to its parent
        switched = accepted and reaction.bundle is not None and reaction.bundle.id == plan.id
        self.decisions.append((plan.id.rpartition("@")[0] if switched else plan.id, point,
                               "held" if rules.is_held(status) else "empty", reaction.kind if accepted else None))
        super().decision(plan, point, status, reaction, submission, outcome, now_s)

    def loop(self, state, fields, now_s) -> None:
        self.loops.append((state, dict(fields).get("reason")))
        super().loop(state, fields, now_s)


PICK_LEGS = (("approach", 0.8), ("descend", 0.4), ("close", 0.4), ("lift", 0.4))
VIEW_CLEAR_AFTER_TOP_S = 0.6  # on the carry, the arm leaves the view this long after the top of the lift


class World:
    """What is scripted: the tray, which grasps miss, which plans are refused, how long each function takes."""

    def __init__(self, script: dict, clock: Clock) -> None:
        self.script, self.clock = script, clock
        self.tray: list[str] = list(script.get("tray", ()))
        self.looks = [list(look) for look in script["looks"]] if "looks" in script else None
        self.miss = {name: list(points) for name, points in script.get("miss", {}).items()}
        self.refuse = {part: {name: list(codes) for name, codes in by_object.items()}
                       for part, by_object in script.get("refuse", {}).items()}
        self.crash = {part: set(calls) for part, calls in script.get("crash", {}).items()}
        self.reject = set(script.get("reject", ()))
        self.drop = bool(script.get("drop", False))
        self.calls = {part: 0 for part in ("detect", "rank", "build_waypoints", "generate_trajectory",
                                           "view_clear_time", "plan_contingencies", "plan_ready")}
        self.ledger = RecordingLedger()
        self.objects = sorted({*script.get("objects", ()), *self.tray})
        # world truth, kept from the controller's own segments
        self.segments: dict[str, object] = {}
        self.in_jaw: str | None = None
        self.jaw_closed = False
        self.tries: dict[str, int] = {}
        self.placed: list[str] = []
        self.empty_releases = 0
        self._slips_in_carry = False
        self._last = ("", 0.0)

    # ---- the tray and the camera ------------------------------------------------------------------------------------
    def visible(self) -> list[str]:
        if self.looks is not None:
            return self.looks.pop(0) if len(self.looks) > 1 else list(self.looks[0]) if self.looks else []
        return [name for name in self.tray if name != self.in_jaw]  # what is in the jaw is not on the tray

    def _index(self, object_id: str) -> int:
        if object_id not in self.objects:
            self.objects.append(object_id)
        return self.objects.index(object_id)

    def grasp_of(self, object_id: str, seen_s: float):
        return candidate(object_id, class_id="metal", seen_s=seen_s, xyz=(0.4 + 0.05 * self._index(object_id), 0.1, 0.02))

    def pregrasp_of(self, object_id: str) -> tuple[float, float]:
        return (0.5 + 0.05 * self._index(object_id), 0.2)

    # ---- the seven functions -----------------------------------------------------------------------------------------
    def _called(self, part: str) -> None:
        self.calls[part] += 1
        if self.calls[part] in self.crash.get(part, ()):
            raise RuntimeError(f"scripted: {part} call {self.calls[part]} fell over")

    def _refusal(self, part: str, object_id: str) -> PlanResult | None:
        codes = self.refuse.get(part, {}).get(object_id)
        if not codes:
            return None
        code = codes.pop(0) if len(codes) > 1 else codes[0]
        return None if code is None else PlanResult(failure=PlanFailure[code], message=f"scripted: {object_id}")

    def detect(self, photo) -> Proposals:
        self._called("detect")
        found = tuple(self.grasp_of(object_id, photo.frame_stamp_s) for object_id in photo.frame)
        return Proposals(stamp_s=float(photo.frame_stamp_s), tag=photo.tag, candidates=found)

    def rank(self, proposals, start, history):
        self._called("rank")
        rows = [RankedGrasp(found, 1.0 - 0.1 * index, {},
                            rejected="scripted: filtered" if found.object_id in self.reject else None)
                for index, found in enumerate(proposals.candidates)]
        return tuple(sorted(rows, key=lambda row: row.rejected is not None))

    def build_waypoints(self, grasp, start):
        self._called("build_waypoints")
        refusal = self._refusal("build_waypoints", grasp.object_id)
        if refusal is not None:
            return None, refusal
        return PickWaypoints(grasp=grasp, place=DROP_AT_LIFT if self.drop else grasp.class_id, legs=()), PlanResult()

    def pick_motion(self, grasp, start) -> PlannedMotion:
        pregrasp = self.pregrasp_of(grasp.object_id)
        down = (pregrasp[0], -0.1)
        targets = {"approach": pregrasp, "descend": down, "close": down, "lift": pregrasp}
        legs = [(stage, duration, targets[stage]) for stage, duration in PICK_LEGS]
        if self.drop:
            legs += [("release", 0.2, pregrasp), ("return", 0.8, READY)]
        else:
            legs += [("carry", 1.0, BIN), ("release", 0.2, BIN), ("return", 0.8, READY)]
        trajectory, stages = rest_to_rest(legs, start=tuple(start.state.position))
        spans = {name: (begin, end) for name, begin, end in stages}
        return PlannedMotion(
            trajectory=trajectory, stages=stages, grasp=grasp, place=DROP_AT_LIFT if self.drop else grasp.class_id,
            bottom_s=spans["close"][1], top_s=spans["lift"][1], release_s=spans["release"][0],
            release_end_s=spans["release"][1], view_clear_s=None, valid_for=start)

    def generate_trajectory(self, waypoints, start, executing):
        self._called("generate_trajectory")
        refusal = self._refusal("generate_trajectory", waypoints.grasp.object_id)
        if refusal is not None:
            return None, refusal
        return self.pick_motion(waypoints.grasp, start), PlanResult()

    def view_clear_time(self, motion):
        self._called("view_clear_time")
        if isinstance(motion, ReadyMotion):
            segment = replace(motion.segment, view_clear_s=0.5 * motion.segment.duration_s)
            return replace(motion, segment=segment)
        return replace(motion, view_clear_s=motion.top_s + VIEW_CLEAR_AFTER_TOP_S)

    def ready_trajectory(self, position):
        trajectory, _ = rest_to_rest((("return", 0.6, READY),), start=tuple(position))
        return trajectory

    def plan_ready(self, start, executing):
        self._called("plan_ready")
        refusal = self._refusal("plan_ready", "ready")
        if refusal is not None:
            return None, refusal
        return rules.ready_motion(self.ready_trajectory(start.state.position), start), PlanResult()

    def plan_contingencies(self, plan, ranked, history, max_attempts, view_clear):
        """The reactions to an empty hand at the two decision times: nothing, ready, or a re-attempt on the next
        ranked grasp (the same one when there is no other) with ready beside it."""
        self._called("plan_contingencies")
        if max_attempts <= 0:
            return plan
        reactions = []
        for point in ("bottom", "top"):
            at_s = rules.decision_time(plan, point)
            times = np.asarray(plan.primary.trajectory.t, dtype=float)
            position = [float(np.interp(at_s, times, plan.primary.trajectory.positions[:, joint]))
                        for joint in range(len(JOINTS))]
            view_clear_s = 0.3 if view_clear else None
            to_ready = rules.ready_reaction(plan, point, self.ready_trajectory(position), view_clear_s=view_clear_s)
            if max_attempts < 2:
                reactions.append(to_ready)
                continue
            grasp = rules.next_ranked(ranked, plan.grasp) or plan.grasp
            state = JointState(name=JOINTS, position=np.array(position), velocity=np.zeros(len(JOINTS)))
            start = StartState(state=state, accel=np.zeros(len(JOINTS)), owner=plan.primary.name, at_s=at_s,
                               start_s=plan.valid_for.start_s + at_s, bottleneck="arm",
                               stamp_s=plan.valid_for.stamp_s)
            motion = self.pick_motion(grasp, start)
            if view_clear:
                motion = replace(motion, view_clear_s=motion.top_s + VIEW_CLEAR_AFTER_TOP_S)
            again, _ = rules.make_bundle(grasp, motion, start, parent=plan, point=point)
            again = rules.with_reactions(again, [
                rules.ready_reaction(again, inner, self.ready_trajectory(self.pregrasp_of(grasp.object_id)
                                                                         if inner == "top" else
                                                                         (self.pregrasp_of(grasp.object_id)[0], -0.1)),
                                     view_clear_s=view_clear_s)
                for inner in ("bottom", "top")])
            reactions.append(rules.reattempt_reaction(plan, point, again, alternative=to_ready.segment))
        return rules.with_reactions(plan, reactions)

    # ---- world truth -------------------------------------------------------------------------------------------------
    def observe(self, controller: ScriptedController, executing: Executing | None) -> None:
        """After the controller's tick: what is really in the jaw, from the segment it is really running."""
        for segment in ((executing.active, executing.pending) if executing is not None else ()):
            if segment is not None:
                self.segments[segment.name] = segment
        name, clock = controller.active_name, controller.clock_s
        last_name, last_clock = self._last
        segment = self.segments.get(name)
        if name != last_name:  # the controller switched: a new segment is active
            last_clock = -1.0
            if segment is not None and segment.kind == "pick":
                self.tries[segment.object_id] = self.tries.get(segment.object_id, 0) + 1
                self.jaw_closed = False  # an approach opens the jaw
            elif segment is not None and segment.kind == "ready" and self.in_jaw is None:
                self.jaw_closed = False

        def crossed(at_s) -> bool:
            return at_s is not None and last_clock + TOLERANCE_S < at_s <= clock + TOLERANCE_S

        if segment is not None and segment.kind == "pick":
            misses = self.miss.get(segment.object_id, [])
            tried = self.tries.get(segment.object_id, 1)
            missed_at = misses[tried - 1] if tried <= len(misses) else None
            self._slips_in_carry = missed_at == "carry"
            close = next(((begin, end) for stage, begin, end in segment.stages if stage == "close"), None)
            # the jaw is commanded closed when the close stage begins and has settled half way through its dwell,
            # so the monitor's verdict is there before the decision at the dwell's end
            if close is not None and crossed(0.5 * (close[0] + close[1])):
                self.jaw_closed = True
                self.in_jaw = None if missed_at == "bottom" else segment.object_id
            lift = next(((begin, end) for stage, begin, end in segment.stages if stage == "lift"), None)
            if lift is not None and missed_at == "top" and crossed(0.5 * (lift[0] + lift[1])):
                self.in_jaw = None  # it slipped out half way up
        elif segment is not None and segment.kind == "place":
            if self._slips_in_carry and crossed(0.5 * segment.release_s):
                self.in_jaw = None  # it fell on the way to the bin
            # the jaw opens over the release dwell: half way through it the object is in the bin (or nothing was)
            if crossed(0.5 * (segment.release_s + segment.release_end_s)):
                if self.in_jaw is None:
                    self.empty_releases += 1
                elif not self.drop:
                    self.placed.append(self.in_jaw)
                    if self.in_jaw in self.tray:
                        self.tray.remove(self.in_jaw)
                self.in_jaw, self.jaw_closed = None, False
        self._last = (name, clock)

    def grasp_status(self):
        """The grasp monitor's verdict: empty only while the jaw is closed on nothing."""
        return EMPTY if self.jaw_closed and self.in_jaw is None else HELD


# ------------------------------------------------------------------------------------------------ one run


class Recorder:
    """A leaf's module, wrapped: every tick and halt of the node is logged, the real leaf does the work."""

    def __init__(self, run: "Run", path: str, leaf) -> None:
        self._run, self._path, self._leaf = run, path, leaf
        if leaf.kind == "action":
            self.halt = self._halt

    def tick(self, blackboard, params):
        answer = self._leaf.module.tick(blackboard, params)
        status, outputs = answer if isinstance(answer, tuple) else (answer, {})
        self._run.leaf_log.append((self._run.sim.tick_no, self._path, "tick", status, dict(outputs)))
        return answer

    def _halt(self, blackboard, params) -> None:
        self._run.leaf_log.append((self._run.sim.tick_no, self._path, "halt", "IDLE", {}))
        halt = getattr(self._leaf.module, "halt", None)
        if callable(halt):
            halt(blackboard, params)


DEFAULT_BLACKBOARD = {
    "max_picks": 0, "empty_looks_to_stop": 2, "max_attempts": 2, "decision_lead_ticks": 1,
    "proposals_max_age_s": math.inf, "plan_deadline_s": 10.0, "picks_done": 0, "empty_looks": 0,
    "spent_stamp": -math.inf, "stop_requested": False, "stop_reason": "",
    # the cell's True, which WindDown copies into {winding_down} (dispatcher ruling C2, 2026-12-02: a bool flag is
    # set by copying an entry the cell seeds, never by a literal, which the two engines type differently)
    "always_true": True,
    # fake (b) of step 1b.1 (stage 2 addendum A4): the owner loop's own entries, one type per key (R11). The trees set
    # `winding_down` and `recovering` by copying {always_true} (ruling C2), so they are bools here too; one tree hands
    # nothing down, so its planning lead is 0.
    "planning_lead_s": 0.0, "winding_down": False, "recovering": False,
}


@dataclass
class Run:
    """One scenario on one scripted cell: the owner loop of decision D1 around `Simulator.tick_once`."""

    folder: Path
    scenario: dict
    events: list | None = None  # overrides the scenario's own (the halt-at-a-decision passes)

    def __post_init__(self) -> None:
        scenario = self.scenario
        self.dt = float(scenario.get("dt", 0.01))
        self.clock = Clock()
        self.world = World(scenario.get("world", {}), self.clock)
        ledger = self.world.ledger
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
        self.wiring = CellWiring(hw=None, jtc=self.controller, camera=self.camera, events=ledger, grasp_monitor=None,
                                 clock=self.clock, **parts)
        board = {**DEFAULT_BLACKBOARD, "plan_timing": PlanTiming(assumed_s=float(cell.get("assumed_plan_s", 0.0))),
                 "history": PickHistory(), "executing": Executing()}
        board.update(scenario.get("blackboard", {}))
        board = {key: (math.inf if value == "inf" else value) for key, value in board.items()}
        self.given(board, scenario.get("given", {}))
        self.sim = Simulator(repo_of(self.folder), scenario["tree"], board, robot=self.wiring, keep_rows=32,
                             snapshots=False)
        self.board = self.sim.blackboard
        self.initial_board = dict(self.board)  # what the cell and the scenario put there before the first tick
        self.leaf_log: list[tuple] = []  # (tick, path, tick | halt, status, {port: value})
        self.leaf_ids: dict[str, str] = {}  # node path -> the leaf it is
        self._bind(self.sim.root)
        self.statuses: list[str | None] = []  # the root's answer per control period (None: the tree was not ticked)
        self.owner_writes: list[dict] = []
        self.completions: list[tuple[int, str]] = []
        self.halted_on: list[int] = []
        self.plan_first_seen: dict[str, int] = {}
        self.tree_wall_s: list[float] = []
        self.stopped = False
        self.status = "RUNNING"
        self.period = 0
        self.plans_seen: dict[str, object] = {}
        if self.events is None:
            self.events = list(scenario.get("events", ()))

    def _bind(self, node) -> None:
        if node.leaf is not None:
            self.leaf_ids[node.path] = node.leaf.id
            node.leaf = replace(node.leaf, module=Recorder(self, node.path, node.leaf))
        for child in node.children:
            self._bind(child)

    # ---- what a scenario puts in place before the first tick ----------------------------------------------------------
    def given(self, board: dict, given: dict) -> None:
        world, controller = self.world, self.controller
        if "arm" in given:  # the segment the controller is on when the scenario starts
            arm = given["arm"]
            if arm["on"] == "ready":
                segment = rules.ready_segment(world.ready_trajectory(arm.get("from", (0.5, 0.2))), "ready-0",
                                              view_clear_s=arm.get("view_clear_s"))
            else:  # a pick that is under way: its primary, or (held) its place: carry, release, return
                start = self.rest(stamp_s=-5.0)
                bundle, _ = rules.make_bundle(world.grasp_of(arm.get("object", "z"), -6.0),
                                              world.view_clear_time(world.pick_motion(
                                                  world.grasp_of(arm.get("object", "z"), -6.0), start)), start)
                segment = bundle.place_segment if arm["on"] == "place" else bundle.primary
                if arm["on"] == "place" and float(arm.get("clock_s", 0.0)) < segment.release_s:
                    world.in_jaw, world.jaw_closed = segment.object_id, True  # it is carrying what it picked
            controller.trajectory, controller.active_name = segment.trajectory, segment.name
            controller.clock_s = segment.duration_s if arm.get("clock_s") == "end" else float(arm.get("clock_s", 0.0))
            board["executing"] = Executing(active=segment)
            world.segments[segment.name] = segment
            world._last = (segment.name, controller.clock_s)  # what happened before the scenario is not replayed
        if "proposals" in given:
            spec = given["proposals"]
            stamp_s = float(spec.get("stamp_s", -0.5))
            board["proposals"] = Proposals(stamp_s=stamp_s, tag="given", candidates=tuple(
                world.grasp_of(object_id, stamp_s) for object_id in spec["objects"]))
        if "sample" in given:
            stamp_s = float(given["sample"]["stamp_s"])
            board["source_sample"] = Frame("given", stamp_s, tuple(given["sample"].get("objects", world.tray)), stamp_s)
        if "request" in given:
            stamp_s = float(given["request"]["stamp_s"])
            board["source_request"] = PhotoRequest(tag=given["request"].get("tag", "given"), stamp_s=stamp_s)
            if given["request"].get("armed", True):
                self.camera._armed.append((stamp_s, board["source_request"].tag))
        if "outcome" in given:
            board["outcome"] = PickOutcome(bundle_id="given", result=given["outcome"])
        if given.get("ranked"):
            board["start"] = self.rest()
            board["ranked"] = world.rank(board["proposals"], board["start"], board["history"])
            world.calls["rank"] = 0
            board["grasp"] = rules.first_ranked(board["ranked"])
        if "plan" in given:
            board["plan"] = self.bundle(**given["plan"])

    def rest(self, stamp_s: float = 0.0, at_s: float | None = None, owner: str = "hold") -> StartState:
        position = np.array(self.controller.predicted_state(self.controller.clock_s)[0])
        state = JointState(name=JOINTS, position=position, velocity=np.zeros(len(JOINTS)))
        return StartState(state=state, accel=np.zeros(len(JOINTS)), owner=owner, at_s=at_s, start_s=stamp_s,
                          bottleneck="perception", stamp_s=stamp_s)

    def bundle(self, object: str = "a", max_attempts: int = 0, at_s: float | None = None, place: bool = True,
               others: tuple = ()):
        """A finished bundle for `object`, as PlanGraspMotion would publish it."""
        world = self.world
        start = self.rest(at_s=at_s, owner=self.controller.active_name)
        grasp = world.grasp_of(object, -0.5)
        motion = world.view_clear_time(world.pick_motion(grasp, start))
        bundle, result = rules.make_bundle(grasp, motion, start)
        assert result.ok
        ranked = tuple(RankedGrasp(world.grasp_of(name, -0.5), 1.0, {}) for name in (object, *others))
        ranked = (RankedGrasp(grasp, 1.0, {}), *ranked[1:])
        bundle = world.plan_contingencies(bundle, ranked, PickHistory(), max_attempts, True)
        world.calls["plan_contingencies"] = world.calls["view_clear_time"] = 0
        if not place:
            bundle = replace(bundle, reactions=tuple(r for r in bundle.reactions if r.kind != "place"))
        return bundle

    # ---- the loop -----------------------------------------------------------------------------------------------------
    def _events_at(self, period: int, action: str) -> list[dict]:
        hits = []
        for event in self.events:
            if event["do"] != action:
                continue
            first = event.get("at_tick", event.get("from_tick"))
            last = event.get("to_tick", first)
            if event.get("every_tick") or (first is not None and first <= period <= last):
                hits.append(event)
        return hits

    def step(self) -> None:
        """One control period, in the order of decision D1."""
        self.period += 1
        period, controller, board, world = self.period, self.controller, self.board, self.world
        if self._events_at(period, "abort"):
            controller.aborted = True
        if self._events_at(period, "drop_pending"):
            controller.cancel_pending()  # somebody else took the controller's pending place
        for event in self._events_at(period, "stop"):
            self.stopped, board["stop_reason"] = True, event.get("reason", "cancelled")
        for event in self._events_at(period, "set"):
            board[event["key"]] = event["value"]
        position, velocity, _ = controller.predicted_state(controller.clock_s)
        published = {
            "state": JointState(name=JOINTS, position=position, velocity=velocity),
            "grasp_status": world.grasp_status(),
            "jtc": jtc_status(controller, dt_s=self.dt, now_s=self.clock.now),
            "stop_requested": self.stopped,
            "stop_reason": board.get("stop_reason", ""),
        }
        published["executing"] = rules.named_by(published["jtc"], board.get("executing"))
        board.update(published)
        self.owner_writes.append(dict(published))
        ticked = self.status == "RUNNING" and not self._events_at(period, "skip_tree")
        if ticked:
            began = time.perf_counter()
            self.status = self.sim.tick_once()
            self.tree_wall_s.append(time.perf_counter() - began)
            assert "last_error" not in board, f"period {period}: a leaf raised: {board['last_error']}"
            self.statuses.append(self.status)
            for key in ("plan", "next_plan"):
                plan = board.get(key)
                if plan is not None:
                    self.plans_seen.setdefault(plan.id, plan)
                    self.plan_first_seen.setdefault(key, period)
            if self.status != "RUNNING":
                self.completions.append((period, self.status))
                if self.scenario.get("reenter") and len(self.completions) < int(self.scenario["reenter"]):
                    self.status = "RUNNING"
            elif self._events_at(period, "halt"):
                self.sim.halt()  # the wind-down's re-entry: whatever was kept must have been on a port
                self.halted_on.append(period)
        else:
            self.statuses.append(None)
        late = self._events_at(period, "late")
        dt = self.dt * (late[0]["periods"] if late else 1)
        controller.tick(published["state"], dt)
        self.clock.now += dt
        world.observe(controller, board.get("executing"))
        world.ledger.observe(self.clock.now, jtc_status(controller, dt_s=self.dt, now_s=self.clock.now),
                             controller.drain_events(), board.get("executing"))

    def go(self) -> "Run":
        # after the root has answered the controller is still ticked for a while: the arm finishes what it was given
        settle = int(self.scenario.get("settle_ticks", 150))
        for _ in range(int(self.scenario["ticks"])):
            self.step()
            if self.status != "RUNNING":
                if settle <= 0:
                    break
                settle -= 1
        return self

    # ---- what came out ------------------------------------------------------------------------------------------------
    def decision_tick(self, point: str) -> int:
        """The control period on which the first decision at `point` was recorded."""
        row = f"/At{point.capitalize()}/"
        return next(tick for tick, path, what, _, _ in self.leaf_log
                    if what == "tick" and row in path and path.endswith("RecordDecision"))

    def activation_tick(self, role: str, nth: int = 1) -> int:
        """The control period after which the controller was on its `nth` segment named `<role>-...`."""
        return [tick for tick, name in self.controller.activations if name.split("-")[0] == role][nth - 1]

    @property
    def outcome(self):
        return self.board.get("outcome")

    def attempts(self) -> list[str]:
        outcome = self.outcome
        return [] if outcome is None else [
            scored.result if scored.stage_failed is None else f"{scored.result}@{scored.stage_failed}"
            for scored in outcome.attempts]

    def arm_at(self) -> str:
        segment = self.world.segments.get(self.controller.active_name)
        where = segment.ends_at if segment is not None else "hold"
        return where if self.controller.status == "done" else f"moving:{where}"


def run_scenario(folder: Path, scenario: dict) -> Run:
    """Run a scenario. An event may name its moment instead of a tick; a first pass without those events finds it:
    `{"do": "halt", "at_decision": "bottom"}` is the tick that decision is made on, and
    `{"do": "stop", "after": "place", "nth": 1, "plus_ticks": 50}` is that many ticks after the controller activated
    its first segment named `place-...`."""
    events = list(scenario.get("events", ()))
    symbolic = [event for event in events if "at_decision" in event or "after" in event]
    if symbolic:
        plain = [event for event in events if event not in symbolic]
        first = Run(folder, scenario, events=plain).go()
        for event in symbolic:
            if "at_decision" in event:
                tick = first.decision_tick(event["at_decision"]) + int(event.get("offset", 0))
            else:
                tick = first.activation_tick(event["after"], int(event.get("nth", 1))) + int(event.get("plus_ticks", 0))
            plain.append({key: value for key, value in event.items()
                          if key not in ("at_decision", "after", "nth", "plus_ticks", "offset")} | {"at_tick": tick})
        events = plain
    return Run(folder, scenario, events=events).go()


def load_scenarios() -> dict[str, dict]:
    scenarios = {}
    for path in sorted(SCENARIO_DIR.glob("*.json")):
        for name, scenario in json.loads(path.read_text()).items():
            assert name not in scenarios, f"{path.name}: scenario {name!r} is defined twice"
            scenarios[name] = {**scenario, "file": path.name}
    return scenarios


SCENARIOS = load_scenarios()


def check_always(run: Run) -> None:
    """What holds in every scenario, whatever it scripts."""
    ledger, controller = run.world.ledger, run.controller
    assert "last_error" not in run.board
    assert ledger.write_errors == 0, ledger.last_error
    keys = [(bundle_id, point) for bundle_id, point, _, _ in ledger.decisions]
    assert len(keys) == len(set(keys)), f"a decision was recorded twice: {keys}"
    primaries = [name for name, _, answer in controller.submits
                 if answer == "accepted" and name.split("-")[0] in ("pick", "regrasp")]
    assert len(primaries) == len(set(primaries)), f"a bundle was handed over twice: {primaries}"
    timed_with_measured = [name for (name, at_s, _), (_, measured) in zip(controller.submits, controller.measured_given)
                           if at_s is not None and measured]
    assert not timed_with_measured, f"a timed submit carried the measured joints: {timed_with_measured}"
    from_rest_without = [name for (name, at_s, _), (_, measured) in zip(controller.submits, controller.measured_given)
                         if at_s is None and not measured]
    assert not from_rest_without, f"a start from rest went without the measured joints: {from_rest_without}"
    if run.world.empty_releases:
        # an empty hand was carried to the bin: only ever after a slip the monitor could not see before the release
        assert any("carry" in points for points in run.world.script.get("miss", {}).values())


def check_expected(run: Run, expect: dict) -> None:
    board, world, controller, ledger = run.board, run.world, run.controller, run.world.ledger
    got = {
        "root": run.status,
        "completions": [status for _, status in run.completions],
        "submits": [list(submit) for submit in controller.submits],
        "outcome": None if run.outcome is None else run.outcome.result,
        "attempts": run.attempts(),
        "decisions": [[point, verdict, reaction] for _, point, verdict, reaction in ledger.decisions],
        "placed": list(world.placed),
        "in_jaw": world.in_jaw,
        "tray": list(world.tray),
        "empty_releases": world.empty_releases,
        "picks_done": board.get("picks_done"),
        "empty_looks": board.get("empty_looks"),
        "successes": board["history"].successes,
        "failures": board["history"].failures,
        "stop_reason": ledger.stop_reason,
        "ledger_outcome": ledger.outcome,
        "triggers": len(run.camera.triggers),
        "calls": dict(world.calls),
        "arm_at": run.arm_at(),
        "halts": len(run.halted_on),
        "regrasps": ledger.stats["regrasps"],
        "loops": [list(entry) for entry in ledger.loops],
        "tries": dict(world.tries),
        "primary_at_s": [at_s for name, at_s, answer in controller.submits
                         if answer == "accepted" and name.startswith("pick-")],
        "triggers_while_moving": sum(1 for status in run.camera.trigger_status if status == "running"),
        "cancelled_calls": [event.state for event in ledger.events
                            if event.lane == "call" and event.fields.get("error") == "cancelled"],
        "plan_first_seen_on_tick": run.plan_first_seen.get("plan"),
    }
    for key, wanted in expect.items():
        if key == "ended_on_tick":
            ended = run.completions[-1][0] if run.completions else None
            assert ended is not None and wanted[0] <= ended <= wanted[1], f"ended on tick {ended}, expected {wanted}"
        elif key == "calls":
            assert {part: got["calls"][part] for part in wanted} == wanted
        elif key == "blackboard":
            for name, value in wanted.items():
                value = float(value) if isinstance(value, str) and value.lstrip("-") == "inf" else value
                assert board.get(name) == pytest.approx(value), f"{name}: {board.get(name)!r}"
        elif key == "unset":
            assert [name for name in wanted if board.get(name) is not None] == [], "expected to be unset"
        elif key == "set":
            assert [name for name in wanted if board.get(name) is None] == [], "expected to hold a value"
        elif key == "no_submit_after_tick":
            assert [tick for tick in controller.submit_ticks if tick >= wanted] == []
        elif key == "refused_submits":
            assert [submit[2] for submit in controller.submits if submit[2] != "accepted"] == wanted
        elif key == "grasp_object":
            assert board["grasp"].object_id == wanted
        elif key == "plan_reactions":
            assert sorted(f"{r.point}:{r.kind}" for r in board["plan"].reactions) == sorted(wanted)
        elif key == "plan_result":
            result = board.get("plan_result")
            assert (result.failure.name if result is not None and result.failure else "OK") == wanted
        elif key == "plan_latencies":
            assert len(board["plan_timing"].recent_s) == wanted
        elif key == "first_trigger_at":
            assert wanted[0] <= run.camera.triggers[0][0] <= wanted[1], run.camera.triggers
        elif key == "proposals_stamp_min":
            assert board["proposals"].stamp_s >= wanted
        elif key == "every_plan_has_contingencies":
            bare = [plan_id for plan_id, plan in run.plans_seen.items()
                    if not any(reaction.kind in ("reattempt", "ready") for reaction in plan.reactions)]
            assert run.plans_seen and not bare, f"a bundle was published without its reactions: {bare}"
        elif key == "min":
            for name, least in wanted.items():
                assert got[name] >= least, f"{name}: got {got[name]!r}, expected at least {least!r}"
        elif key == "placed_set":
            assert sorted(world.placed) == sorted(wanted), world.placed
        elif key == "start_at_s":
            start = board["start"]
            assert start.at_s == (None if wanted is None else pytest.approx(wanted)), start.at_s
        elif key == "leaf_ticks":  # {leaf ID: how often it was ticked}
            counts = {leaf: sum(1 for _, path, what, _, _ in run.leaf_log
                                if what == "tick" and run.leaf_ids[path] == leaf) for leaf in wanted}
            assert counts == wanted
        elif key == "leaf_halts":
            counts = {leaf: sum(1 for _, path, what, _, _ in run.leaf_log
                                if what == "halt" and run.leaf_ids[path] == leaf) for leaf in wanted}
            assert counts == wanted
        else:
            assert key in got, f"the scenario expects {key!r}, which this test does not know"
            assert got[key] == wanted, f"{key}: got {got[key]!r}, expected {wanted!r}"


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario(tree_folder, name):
    scenario = SCENARIOS[name]
    run = run_scenario(tree_folder, scenario)
    check_always(run)
    check_expected(run, scenario["expect"])


# ------------------------------------------------------------------------------------------------ beyond single scenarios


def test_every_tree_and_every_harness_is_ticked_by_some_scenario():
    ticked = {scenario["tree"] for scenario in SCENARIOS.values()}
    assert ticked == {*PICK_LOOPS, *HARNESSES}
    called = {"RunGraspMotionHarness": "ExecuteGraspMotion", "FinishThePickHarness": "ExecuteGraspMotion",
              "GetGraspHarness": "GetGrasp", "PlanGraspMotionHarness": "PlanGraspMotion",
              "GoToReadyHarness": "GoToReady", "RefreshProposalsHarness": "RefreshProposals",
              "PrepareProposalsHarness": "PrepareProposals"}
    assert {called[name] for name in HARNESSES} | {"WindDown"} == set(PICK_SUBTREES)  # WindDown: through the loops


@pytest.mark.parametrize("name", sorted(name for name, scenario in SCENARIOS.items()
                                        if scenario["tree"] in PICK_LOOPS and scenario["expect"].get("root") == "SUCCESS"))
def test_the_ledger_agrees_with_the_history_when_a_loop_ends_by_itself(tree_folder, name):
    """The trees decide on `history` (a port); the ledger only observes. At a natural end the two must agree, and
    both must agree with what really reached a bin."""
    run = run_scenario(tree_folder, SCENARIOS[name])
    history, stats = run.board["history"], run.world.ledger.stats
    assert run.status == "SUCCESS"
    assert stats["attempts"] - stats["cancelled"] == history.attempts == history.successes + history.failures
    assert (stats["successes"], stats["failures"]) == (history.successes, history.failures)
    assert history.successes == len(run.world.placed) == run.board["picks_done"]
    assert run.world.ledger.finished and run.world.ledger.outcome == "succeeded"


@pytest.mark.parametrize("tree", PICK_LOOPS)
def test_a_stop_on_any_tick_of_a_pick_places_the_object_or_cancels_the_pick_never_both_never_neither(tree_folder, tree):
    """WindDown under each loop, with the stop on every control period from the tick the pick is handed over to the
    tick it is released: the run ends stopped (FAILURE), at rest at ready, with nothing in the jaw; and the object is
    either in its bin with the pick scored a success, or still on the tray with the pick cancelled."""
    # WHY 50 Hz by default: 150 stop ticks per loop instead of 300 keeps this under a minute; the rig's 100 Hz is
    # PICK_BT_STOP_SWEEP_DT=0.01 (about 3.5 minutes; run once for the build report, 2026-12-02: green)
    dt = float(os.environ.get("PICK_BT_STOP_SWEEP_DT", "0.02"))
    scenario = {"tree": tree, "dt": dt, "ticks": int(15.0 / dt), "settle_ticks": 0, "world": {"tray": ["a"]},
                "cell": {"latency_s": {"detect": 0.35}}, "blackboard": {"max_picks": 1}}
    free = run_scenario(tree_folder, scenario)
    assert free.status == "SUCCESS" and free.world.placed == ["a"]
    handed_over = free.activation_tick("pick") + 1  # the first period on which the controller is on the primary
    released = free.decision_tick("release")
    close_begins = handed_over + round(1.2 / dt)  # the approach and the descent are 1.2 s
    turned_back, finished = [], []
    for stop_tick in range(handed_over, released):
        run = Run(tree_folder, scenario, events=[{"do": "stop", "at_tick": stop_tick}]).go()
        check_always(run)
        world, outcome = run.world, run.outcome
        where = f"{tree}: stop on tick {stop_tick}"
        assert run.status == "FAILURE", where
        assert run.arm_at() == "ready" and world.in_jaw is None and world.empty_releases == 0, where
        placed = world.placed == ["a"]
        assert outcome is not None and outcome.result in ("success", "cancelled"), f"{where}: {outcome}"
        assert placed == (outcome.result == "success"), f"{where}: placed {world.placed}, scored {outcome.result}"
        assert (world.tray == ["a"]) == (outcome.result == "cancelled"), where
        assert run.board["history"].successes == len(world.placed) and run.board["history"].failures == 0, where
        assert world.ledger.stop_reason == "cancelled" and world.ledger.finished, where
        (turned_back if outcome.result == "cancelled" else finished).append(stop_tick)
    # the switch can never land after the jaw started closing: every turn-back was decided before the close stage
    assert turned_back and finished
    assert max(turned_back) < close_begins <= min(finished) + round(0.1 / dt), (turned_back[-1], close_begins, finished[0])
    assert turned_back == list(range(turned_back[0], turned_back[-1] + 1)), "turn-backs are one unbroken stretch"


def test_the_tree_tick_cost_is_recorded_not_gated(tree_folder):
    """How long one tree tick takes on this machine, per tree (wall time, robot_bt's Python engine, trace kept as a
    ring with no blackboard copies). Written beside the run outputs; nothing is gated on it here."""
    cost = {}
    for tree in PICK_LOOPS:
        scenario = {"tree": tree, "ticks": 3000, "world": {"tray": ["a", "b", "c"]},
                    "cell": {"latency_s": {"detect": 0.35}}}
        run = run_scenario(tree_folder, scenario)
        microseconds = sorted(seconds * 1e6 for seconds in run.tree_wall_s)
        cost[tree] = {"ticks": len(microseconds), "median_us": round(microseconds[len(microseconds) // 2], 1),
                      "p99_us": round(microseconds[int(len(microseconds) * 0.99)], 1),
                      "max_us": round(microseconds[-1], 1)}
        assert run.status == "SUCCESS" and cost[tree]["median_us"] > 0.0
    out = Path("/archive/datasets/pick_bt/stage3")
    if out.parent.is_dir():
        out.mkdir(exist_ok=True)
        (out / "tree_tick_cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    print("tree tick cost (us):", json.dumps(cost))


# ------------------------------------------------------------------------------------------------ R27: {history} after a fault

#: The R20 scenarios of the two-loop split that end by themselves (their own files, run by test_two_loops_parity.py),
#: and one more: a ControlTree leaf raising mid-approach (R26: the in-flight trajectory runs out).
SPLIT_SCENARIO_DIR = PACKAGE / "tasks" / "scenarios" / "pick_trees_two_loops"
R20_ENDS_BY_ITSELF = sorted(name for path in sorted(SPLIT_SCENARIO_DIR.glob("*.json"))
                            for name, scenario in json.loads(path.read_text()).items()
                            if scenario["expect"].get("root") == "SUCCESS")
CONTROL_TREE_RAISES = "control_tree_raises_mid_approach"


@pytest.mark.parametrize("every_n", [1, 25], ids=["N1", "N25"])
@pytest.mark.parametrize("name", [*R20_ENDS_BY_ITSELF, CONTROL_TREE_RAISES])
def test_r27_history_counts_every_attempt_the_ledger_closes_including_fault_closed_ones(tree_folder, name, every_n):
    """R27 (dispatcher, 2026-12-03, from stage 3's report): `{history}` counts every attempt the ledger closes,
    including the one a fault closed (an abort, a trip, a control-tree exception) and one a fault caught before
    PickAndTally's Tally ran. Recover tallies the attempt the fault interrupted, its outcome as the ledger scores it.
    WHY (Zach, 2026-12-02, ruling R20: "you just deal with it, and then the behavior tree just keeps on ticking"): the
    trees decide on `{history}` (max_attempts, the rank's memory of misses), so after a fault it must not under-count;
    `history_check` stays as strict as it is."""
    from test_two_loops_parity import SPLIT_SCENARIOS, TWO_OBJECTS, run_split  # the two-loop harness (one tree has no R20 path)

    if name == CONTROL_TREE_RAISES:
        run = run_split(tree_folder, {**TWO_OBJECTS, "events": []}, every_n=every_n,
                        raise_at=("control", "PlanActive", 40))
        assert run.raised_on is not None
    else:
        run = run_split(tree_folder, SPLIT_SCENARIOS[name], every_n=every_n)
    assert run.status == "SUCCESS"
    history, stats = run.board["history"], run.world.ledger.stats
    closed = stats["attempts"] - stats["cancelled"]
    assert (history.attempts, history.successes, history.failures) == (
        closed, stats["successes"], stats["failures"]), (
        f"{name} N={every_n}: history {history.attempts}/{history.successes}/{history.failures}, "
        f"ledger {closed}/{stats['successes']}/{stats['failures']}")
    assert history.successes == run.board["picks_done"]


@pytest.mark.parametrize("every_n", [1, 25], ids=["N1", "N25"])
@pytest.mark.parametrize("name", R20_ENDS_BY_ITSELF)
def test_r27_a_pick_only_queued_when_the_fault_comes_is_lost_not_an_attempt(tree_folder, name, every_n):
    """Exposed by R27's tally (2026-12-03): an abort while the next pick is queued behind the place (the hand-over)
    drops it from the controller before its primary ever ran. The ledger opens no row for it (an attempt starts when
    its primary is active), so ControlTree's CloseOnFault must not score it at the fault ("aborted" / "tripped", a
    failed attempt): it is `lost`, as the reaction table closes a pending start the controller dropped. Every
    fault-point decision names a bundle whose primary the controller ran."""
    from test_two_loops_parity import SPLIT_SCENARIOS, run_split

    run = run_split(tree_folder, SPLIT_SCENARIOS[name], every_n=every_n)
    ran = {segment.split("-")[1] for _, segment in run.controller.activations
           if segment.split("-")[0] in ("pick", "regrasp")}
    at_a_fault = [bundle_id for bundle_id, point, _, _ in run.world.ledger.decisions if point in ("aborted", "tripped")]
    never_ran = [bundle_id for bundle_id in at_a_fault if bundle_id.split("-")[0] not in ran]
    assert never_ran == [], f"{name} N={every_n}: scored at the fault, never ran: {never_ran}"


# ------------------------------------------------------------------------------------------------ the rank's memory of a miss


def test_concurrent_ranks_the_next_pick_with_the_miss_before_it_while_its_regrasp_still_runs(tree_folder, monkeypatch):
    """Exposed by stage 4's PickLoopConcurrent parity run (2026-12-03, ur5e kinematic seed 0, the 7th pick): a misses at
    the bottom, the bundle switches to its regrasp of b, and while b is still carried the next pick is ranked. v1
    counts a's miss the moment it is decided (loop.py `_close_attempt`: `_failed`, `_attempts_by_object`), so its
    rank already avoids a; the trees tallied a bundle only once it closed (at b's release), so that rank saw no miss
    and chose differently. Every rank made after a's bottom verdict must see it in `{history}`."""
    ranked_with: list[tuple[float, int, dict]] = []
    rank = World.rank

    def recording(self, proposals, start, history):
        ranked_with.append((self.clock.now, int(history.failures), dict(history.attempts_by_object)))
        return rank(self, proposals, start, history)

    monkeypatch.setattr(World, "rank", recording)
    scenario = {"tree": "PickLoopConcurrent", "ticks": 3000, "world": {"tray": ["a", "b", "c"], "miss": {"a": ["bottom"]}},
                "cell": {"latency_s": {"detect": 0.35}}, "blackboard": {"max_attempts": 2}}
    run = run_scenario(tree_folder, scenario)
    check_always(run)
    assert run.status == "SUCCESS" and sorted(run.world.placed) == ["a", "b", "c"]
    missed_s = next(event.t_s for event in run.world.ledger.events if event.lane == "gripper" and event.state == "empty")
    released_b_s = [event.t_s for event in run.world.ledger.events if event.lane == "gripper" and event.state == "open"][0]
    while_regrasping = [(now_s, failures, tries) for now_s, failures, tries in ranked_with if missed_s < now_s < released_b_s]
    assert while_regrasping, f"no rank between the miss ({missed_s}) and b's release ({released_b_s}): {ranked_with}"
    assert all(failures == 1 and tries.get("a") == 1 for _, failures, tries in while_regrasping), while_regrasping


#: The R20 scenarios of the two-loop split that the run cannot recover from: the root answers FAILURE (a held object
#: with no place, a cell that refuses to clear). Independent check 1 of stage 4 (2026-12-03): R27's test above ran only
#: the scenarios that end by themselves, and "after R27, ledger and `{history}` must agree on every run".
R20_ENDS_THE_RUN = sorted(name for path in sorted(SPLIT_SCENARIO_DIR.glob("*.json"))
                          for name, scenario in json.loads(path.read_text()).items()
                          if scenario["expect"].get("root") == "FAILURE")


@pytest.mark.parametrize("every_n", [1, 25], ids=["N1", "N25"])
@pytest.mark.parametrize("name", R20_ENDS_THE_RUN)
def test_r27_history_agrees_with_the_ledger_on_a_run_recover_cannot_save(tree_folder, name, every_n):
    """R27 (dispatcher, 2026-12-03): "after R27, ledger and `{history}` must agree on every run", the runs Recover
    cannot save included. A held object with no place ends the run `object_in_hand`: the ledger opened that attempt
    and gives it no verdict (neither a success nor a failure: the object is in the hand), so `{history}` counts it the
    same way, once. WHY (Zach, 2026-12-02, ruling R20): the run that ends is still one the ledger and the trees must
    tell the same story of."""
    from test_two_loops_parity import SPLIT_SCENARIOS, run_split  # the two-loop harness

    assert R20_ENDS_THE_RUN, "the split has R20 scenarios that end the run"
    run = run_split(tree_folder, SPLIT_SCENARIOS[name], every_n=every_n)
    assert run.status == "FAILURE"
    history, stats = run.board.get("history"), run.world.ledger.stats
    told = (0, 0, 0) if history is None else (history.attempts, history.successes, history.failures)
    closed = stats["attempts"] - stats["cancelled"]
    assert told == (closed, stats["successes"], stats["failures"]), (
        f"{name} N={every_n}: history {told}, ledger {(closed, stats['successes'], stats['failures'])}")
    assert closed >= 1, "each of these runs made an attempt before it ended"
