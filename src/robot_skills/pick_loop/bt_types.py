"""The values that travel on the ports of the pick trees (PickLoopSequential / Contingent / Concurrent).

Plain frozen records: no behaviour beyond reading themselves, no device, no clock. The functions over them are in
`bt_functions.py`; the parts a cell wires in (the controller, the camera, the ledger) are in `bt_parts.py`.

WHY here and not in robot_msgs yet (Zach, 2026-12-02, pick stack redo, design question Q1): robot_msgs is additive-only,
so a first shape there is permanent; these move once the three trees pass on the frozen ruler. What robot_msgs already
has is used as it is: `JointTrajectory`, `JointState`, `PlanResult` / `PlanFailure`, `GraspStatus`.

Three rules every value here keeps (the trees rely on them):
- one stamp name: anything that can go stale answers `stamp_s` (`stamp_of` also reads a camera frame's and a
  robot_msgs header's), so one freshness condition serves every port;
- unset is `None`: a port that was taken or never written holds `None`;
- what belongs to one pick carries that pick's bundle id, so a reader compares ids instead of trusting presence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from robot_msgs.manipulation import PlanResult
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from .grasp_rank import FailedAttempt, GraspCandidate

# (stage, t0, t1) on a trajectory's own clock; the stage words are sppm-run/1's (approach, descend, close, lift, carry,
# release, return).
Stage = tuple[str, float, float]
Vector = tuple[float, float, float]

SEGMENT_KINDS = ("pick", "place", "ready")
REACTION_KINDS = ("place", "reattempt", "ready")
# How a pick ended. "pending" = still open. "refused" = the controller never accepted its primary (not an attempt).
# "stranded" = held at the top of the lift and no place could be submitted.
PICK_RESULTS = ("pending", "success", "fail", "cancelled", "refused", "stranded")
# The decision points of one bundle, in the order they come. "cancel" and "lost" close it without a grasp verdict.
# "aborted" and "tripped" close the open attempt on a fault, "settled" closes a stranded one once the hand is empty
# (Zach, 2026-12-02, ruling R20: a failure never ends the run; TWO_LOOPS.md 4.3).
DECISION_POINTS = ("start", "bottom", "top", "release", "cancel", "lost", "aborted", "tripped", "settled")


def duration_of(trajectory: JointTrajectory) -> float:
    """Seconds from a trajectory's first sample to its last (0 for a single sample)."""
    return float(trajectory.t[-1] - trajectory.t[0]) if len(trajectory) > 1 else 0.0


def stamp_of(value: Any) -> float | None:
    """When `value` was true, on the loop clock; None when it carries no stamp (or is unset).

    Reads `stamp_s` first (every type here), then a triggered camera frame's `frame_stamp_s` (the real capture time),
    then a robot_msgs message's `header.stamp`."""
    if value is None:
        return None
    for name in ("stamp_s", "frame_stamp_s"):
        stamp = getattr(value, name, None)
        if stamp is not None:
            return float(stamp)
    header = getattr(value, "header", None)
    stamp = getattr(header, "stamp", None)
    return None if stamp is None else float(stamp)


# ------------------------------------------------------------------------------------------------ perception


@dataclass(frozen=True)
class PhotoRequest:
    """A photo that was asked for and has not arrived yet."""

    tag: str
    stamp_s: float  # when the camera was triggered


@dataclass(frozen=True)
class Proposals:
    """The grasps one image gave. No grasps is `candidates == ()`, never a failure."""

    stamp_s: float  # the image's capture time
    tag: str
    candidates: tuple[GraspCandidate, ...] = ()
    extras: Mapping[str, Any] = field(default_factory=dict)  # per object id: what the planner needs besides the grasp


# ------------------------------------------------------------------------------------------------ planning


@dataclass(frozen=True, eq=False)
class StartState:
    """Where and when the next trajectory starts.

    WHY eq=False: `accel` is an array, and two starts are only ever compared by identity (is this the start the plan
    was made from)."""

    state: JointState  # position and velocity at the start
    accel: np.ndarray  # acceleration at the start, per joint
    owner: str  # the controller's segment the start lies on (its hold, when from rest)
    at_s: float | None  # the time on the owner's clock; None = from rest, on the next tick
    start_s: float  # that instant on the loop clock
    bottleneck: str  # "arm" = the arm was the last thing to be ready; "perception" = the grasps were
    stamp_s: float  # the loop time this start was computed: plan latency is measured from it


@dataclass(frozen=True)
class Leg:
    """One leg of a pick, before timing: where the arm and the jaw go next. Start-independent.

    WHY joint targets and a jaw command, not robot_msgs' Cartesian `Waypoint` (2026-12-02): a planner's legs are
    already resolved (the pregrasp / bin / ready configurations its seeded IK chose, the wrist's half-turn twin), and
    its jaw channel is its own unit (the crab claw's angle, driven past its stop to close: negative). Re-deriving
    either from poses in the trajectory generator would not reproduce the plans bit for bit."""

    stage: str  # the stage word this leg is logged under
    kind: Literal["joint", "straight", "hold"]
    # joint: the arm joints to reach (None = the arm stays where the leg before ended, only the jaw moves);
    # straight: the tool point (x, y, z) to reach on a straight line; hold: unused.
    target: tuple[float, ...] | None = None
    jaw: float | None = None  # the jaw channel at the end of the leg, in the planner's own unit; None = unchanged
    dwell_s: float = 0.0  # a wait at rest after the motion (the close settle, the release dwell)
    rotation: tuple[tuple[float, float, float], ...] | None = None  # straight: the tool orientation kept on the line


@dataclass(frozen=True)
class PickWaypoints:
    """A pick as legs: approach, descend, close, lift, then carry, release, return (or the open at the top)."""

    grasp: GraspCandidate
    place: str  # a bin, by name, or DROP_AT_LIFT
    legs: tuple[Leg, ...]


@dataclass(frozen=True)
class PlannedMotion:
    """One whole pick as a timed trajectory (today's `PickPlan`) plus the start it is valid for."""

    trajectory: JointTrajectory
    stages: tuple[Stage, ...]
    grasp: GraspCandidate
    place: str
    bottom_s: float  # decision time after the close dwell
    top_s: float  # decision time at the top of the lift
    release_s: float  # start of the release
    release_end_s: float  # end of the release dwell
    view_clear_s: float | None  # from when the arm stays out of the camera's view; None = not searched or never
    valid_for: StartState
    # From when, on this motion's clock, a photo taken DURING the pick (before the close) is usable; it goes on the
    # primary's `view_clear_s`. None (every cell before it) = no photo during a pick. WHY (Zach, 2026-12-03: "Build
    # this as a proper behaviour tree we can integrate into our stack"): the pick20 cell's depth camera masks the arm,
    # so it looks while the arm flies to the grasp (the fast loop's overlap) instead of only once the arm has left.
    pick_view_clear_s: float | None = None
    # The overlap-lift switch (default off): the planner flew this motion through the top of the lift on purpose, so
    # `make_bundle` cuts it there with a stop tail instead of refusing a top that is not at rest. WHY the motion says it
    # (pick20 five-bar sim, 2026-12-04): held is then decided from the jaw sampled through the lift, never from a rest
    # at the top, and only the cell that turned the switch on knows its planner flies the top.
    fly_top: bool = False

    @property
    def stamp_s(self) -> float:
        return self.valid_for.stamp_s

    @classmethod
    def from_pick_plan(cls, plan: Any, valid_for: StartState) -> PlannedMotion:
        """A `PickPlan` (read by attribute) and the start it was planned from."""
        release_end_s = next((end for name, _, end in plan.stages if name == "release"), plan.release_s)
        return cls(
            trajectory=plan.trajectory, stages=tuple(plan.stages), grasp=plan.grasp, place=plan.place,
            bottom_s=float(plan.bottom_s), top_s=float(plan.top_s), release_s=float(plan.release_s),
            release_end_s=float(release_end_s), view_clear_s=plan.clear_view_s, valid_for=valid_for,
        )


@dataclass(frozen=True)
class MotionSegment:
    """One plain trajectory the controller can run alone and stop on safely: it ends at rest, at the top of a lift or
    at ready (Zach, 2026-12-02: report and wait is safe because every trajectory handed over is safe to finish).

    The last three fields say what the segment is for, so whoever only sees the controller's segments (the ledger)
    needs nothing else. WHY on the segment (2026-12-02): the hand-rolled loop's `_Segment` carried `attempt` and
    `bottleneck` the same way, and a decision is recorded after the open attempt may already have switched."""

    name: str  # the controller's name for it: "pick-4150", "place-4150", "regrasp-4150@bottom", "ready-12114"
    kind: Literal["pick", "place", "ready"]
    trajectory: JointTrajectory
    stages: tuple[Stage, ...]  # on this trajectory's clock
    ends_at: Literal["lift_top", "ready"]
    view_clear_s: float | None = None  # from when, on this clock, the arm stays out of the view; None = only at rest at ready
    release_s: float | None = None  # place only: start of the release
    release_end_s: float | None = None  # place only: end of the release dwell = the hand-over time for the next pick
    image_stamp_s: float | None = None  # the image its grasp came from (None for a start-up ready)
    object_id: str = ""
    class_id: str = ""
    attempt: int = 0  # pick only: 1 = first try of a perception cycle, 2 = the re-attempt; 0 for a place or a ready
    bottleneck: str | None = None  # a first attempt's pick only: what the arm waited on

    @property
    def duration_s(self) -> float:
        return duration_of(self.trajectory)


@dataclass(frozen=True)
class Reaction:
    """One pre-planned answer to a grasp verdict at a decision point."""

    point: Literal["bottom", "top"]
    on: tuple[str, ...]  # the verdicts that select it: ("held",), or grasp failure states
    kind: Literal["place", "reattempt", "ready"]
    segment: MotionSegment  # what to submit
    at_s: float | None  # the decision time on the owner's clock; None = from rest, on the next tick
    bundle: PlanBundle | None = None  # a re-attempt's own bundle (its decision times and reactions)
    alternative: MotionSegment | None = None  # beside a re-attempt: ready from the same state (used when stopping)


@dataclass(frozen=True)
class PlanBundle:
    """Everything one pick attempt hands the controller: the primary and its pre-planned reactions."""

    id: str  # "<start stamp in ms>-<object id>"; a re-attempt's is its parent's + "@bottom" / "@top"
    primary: MotionSegment  # kind "pick": start -> approach -> descend -> close -> lift, at rest at the top
    grasp: GraspCandidate
    attempt: int  # 1, or 2 for a re-attempt
    place: str  # a bin, by name, or DROP_AT_LIFT
    bottom_s: float  # decision time after the close dwell, on the primary's clock
    top_s: float  # decision time at the top = the primary's end
    reactions: tuple[Reaction, ...]  # ("top", held) -> place is always there; the rest come from the contingency plan
    valid_for: StartState
    result: PlanResult = field(default_factory=PlanResult)  # ok

    @property
    def segment(self) -> MotionSegment:
        """What submitting the bundle submits: its primary."""
        return self.primary

    @property
    def at_s(self) -> float | None:
        return self.valid_for.at_s

    @property
    def stamp_s(self) -> float:
        return self.valid_for.stamp_s

    @property
    def place_segment(self) -> MotionSegment | None:
        """The place that follows a held grasp at the top, if the bundle has one."""
        return next((reaction.segment for reaction in self.reactions if reaction.kind == "place"), None)


@dataclass(frozen=True)
class ReadyMotion:
    """A trajectory to ready and the start it is valid for: the smallest thing that can be submitted."""

    segment: MotionSegment
    valid_for: StartState

    @property
    def at_s(self) -> float | None:
        return self.valid_for.at_s

    @property
    def stamp_s(self) -> float:
        return self.valid_for.stamp_s


@dataclass(frozen=True)
class PlanTiming:
    """How long recent plans took on the loop clock: what a start on the move leads the controller's clock by."""

    recent_s: tuple[float, ...] = ()
    assumed_s: float = 0.0  # until one is measured
    window: int = 8

    def lead_s(self, margin_s: float = 0.0) -> float:
        # WHY the slowest, not a mean (the hand-rolled loop, 2026-12-01): a start the plan misses is refused and
        # planned again, so an optimistic lead costs a whole plan.
        return max(self.recent_s or (self.assumed_s,)) + margin_s


# ------------------------------------------------------------------------------------------------ the controller


@dataclass(frozen=True)
class JtcStatus:
    """The joint trajectory controller's status as the loop published it before a tree tick."""

    status: str  # running | done | aborted
    clock_s: float  # the ACTIVE trajectory's clock
    active: str  # the active trajectory's name
    time_remaining_s: float
    pending: tuple[str, float | None] | None  # (name, at_s) of the trajectory waiting for its switch time
    dt_s: float  # the control period: what makes "the next controller step crosses this time" computable
    stamp_s: float  # loop time of the snapshot
    # The controller's own `prediction()`, taken ONCE when the snapshot was: `prediction.predicted_state(at_s)` is what
    # it will command at `at_s` on the active clock. WHY on the snapshot (Zach, 2026-12-02, ruling R18: planning is not
    # in the control loop; TWO_LOOPS.md P4): a planning-thread leaf never reaches the controller itself, whose state
    # the control thread's tick replaces. compare=False: two snapshots of one instant are equal whatever object each
    # carries. None: the controller has no prediction() (then no start can be computed from this snapshot).
    prediction: Any = field(default=None, compare=False)
    joint_names: tuple[str, ...] = ()  # the controller's joints, in its trajectory's order


@dataclass(frozen=True)
class Executing:
    """The segments the controller itself names as active and pending, with what they are for."""

    active: MotionSegment | None = None
    pending: MotionSegment | None = None


@dataclass(frozen=True)
class SubmitRequest:
    """What to hand the controller: `submit(segment.trajectory, at_s=at_s, name=segment.name, measured=...)`."""

    segment: MotionSegment
    at_s: float | None  # None = from rest, on the next tick
    with_measured: bool  # True: pass the measured state, so the start is checked against where the arm is


@dataclass(frozen=True)
class SubmitAnswer:
    """The one type on `{submission}`: the controller's answer to a submit, or why nothing was sent, as one frozen
    value (robot_controllers `Submission`'s five attributes).

    WHY one type (TWO_LOOPS.md P3; ruling R11: a blackboard key holds one type for its whole life): a refusal before
    sending and the controller's own answer used to be two types on one key."""

    accepted: bool
    reason: str
    detail: str = ""
    at_s: float | None = None
    replaced: str = ""

    @classmethod
    def of(cls, answer: Any) -> SubmitAnswer | None:
        """Any answer read by attribute (`Submission`, `SubmitRefusal`, this) as a SubmitAnswer; None stays None."""
        if answer is None or isinstance(answer, SubmitAnswer):
            return answer
        at_s = getattr(answer, "at_s", None)
        return cls(accepted=bool(getattr(answer, "accepted", False)), reason=str(getattr(answer, "reason", "") or ""),
                   detail=str(getattr(answer, "detail", "") or ""), at_s=None if at_s is None else float(at_s),
                   replaced=str(getattr(answer, "replaced", "") or ""))


@dataclass(frozen=True)
class SubmitRefusal:
    """A submit that was not sent. The same five attributes as the controller's own answer (robot_controllers
    `Submission`), so whoever reads an answer by attribute reads either."""

    reason: str  # "not_at_rest"
    detail: str = ""
    at_s: float | None = None
    accepted: bool = False
    replaced: str = ""


# ------------------------------------------------------------------------------------------------ outcomes


@dataclass(frozen=True)
class AttemptOutcome:
    """One attempt, scored."""

    segment: str  # the attempt's primary
    object_id: str
    attempt: int
    result: Literal["success", "fail"]
    stage_failed: str | None  # close | lift | carry
    reaction: str  # the reaction the controller accepted at that decision: "", place, reattempt or ready
    held_at_lift_top: bool | None  # drop-at-lift picks only
    xyz: Vector  # the object's centre, for the rank's near-failure term
    t_s: float


@dataclass(frozen=True)
class PickOutcome:
    """The latch of one pick: which bundle was handed over, which decision points are decided, how it ended.

    WHY a port value (Zach, 2026-12-02: the fast subtree is described as a mini behaviour tree that can be halted,
    re-entered or compiled to a table): nothing under ExecuteGraspMotion remembers, so what must happen once is read
    from here."""

    bundle_id: str
    result: Literal["pending", "success", "fail", "cancelled", "refused", "stranded"] = "pending"
    decided: tuple[tuple[str, str], ...] = ()  # (bundle id, point): a re-attempt's points carry its own id
    attempts: tuple[AttemptOutcome, ...] = ()


# ------------------------------------------------------------------------------------------------ the two loops


def _own_mapping(given: Mapping[str, Any]) -> MappingProxyType:
    """A read-only copy of `given`. WHY a copy even of a read-only view (TWO_LOOPS.md 3.1, "values inside
    immutable"): a view over the writer's live dict still changes when the writer replaces an entry, and the record is
    read on the other thread (Zach, 2026-12-02, ruling R18: two loops, one record each way, replaced whole)."""
    return MappingProxyType(dict(given))


def _freeze(record: Any, **containers: Any) -> None:
    """Set each named field of a frozen `record` to its own immutable copy: a mapping to a read-only copy, any other
    sequence to a tuple, so a later change by the writer never shows through to the other thread's reader."""
    for name, value in containers.items():
        own = _own_mapping(value) if isinstance(value, Mapping) else tuple(value)
        object.__setattr__(record, name, own)


@dataclass(frozen=True)
class Request:
    """One addressed call site in one planning tick: what the planning loop hands the control loop to run.

    `id` is the bundle id for ExecuteGraspMotion (re-staged every tick: the control loop ignores an id it holds), and
    `"<subtree>-<planning tick>-<n>"` for a one-shot (run once per id). `inputs` are the call site's handed-down
    ports only: the mapping is the request's own read-only copy, the values in it are the ports' values as they are."""

    subtree: str
    id: str
    inputs: Mapping[str, Any]

    def __post_init__(self) -> None:
        _freeze(self, inputs=self.inputs)


@dataclass(frozen=True)
class HandedDown:
    """DOWN: written by thread `planning` only, replaced whole once per planning tick (TWO_LOOPS.md 3.1)."""

    stamp_s: float  # loop time of the up record this planning tick read: also the planning loop's heartbeat
    tick: int  # the planning tick that wrote it
    execute: Request | None  # the newest ExecuteGraspMotion request staged this tick; None changes nothing
    one_shots: tuple[Request, ...]  # at most one per one-shot subtree
    stopping: bool  # winding down, recovering, or a fault open
    camera_trigger: PhotoRequest | None  # a photo the planning tree asked for (the camera is the control thread's)
    cleared_faults: tuple[str, ...]  # LoopFault ids the planning tree has cleared: the control side drops them

    def __post_init__(self) -> None:
        _freeze(self, one_shots=self.one_shots, cleared_faults=self.cleared_faults)


@dataclass(frozen=True)
class Answer:
    """What one addressed subtree answered the control loop's tick of one request: SUCCESS or FAILURE (for
    ExecuteGraspMotion SUCCESS = the attempt is open, FAILURE = it is over), and its submit's answer."""

    subtree: str
    id: str
    status: str
    period: int  # the control period it was given in
    submission: SubmitAnswer | None = None


@dataclass(frozen=True)
class LoopFault:
    """A fault of one loop that the planning tree must recover from (Zach, 2026-12-02, ruling R20: "you just deal
    with it, and then the behavior tree just keeps on ticking")."""

    kind: str  # "write_refused" | "control_tree_error" | "planning_tree_error" | "planning_stalled"
    reason: str
    detail: str
    stamp_s: float
    id: str  # "<side>-<count>": unique per fault, so a cleared fault is never raised again


@dataclass(frozen=True)
class ReportedUp:
    """UP: written by thread `control` only, replaced whole once per control period (TWO_LOOPS.md 3.1). It holds its
    own copies of `answers`, `faults` and `photos`: the control period goes on replacing entries of its own answers
    while the planning tick reads this record on the other thread."""

    period: int
    stamp_s: float
    state: Any  # JointState: measured this period
    grasp_status: Any  # GraspStatus
    jtc: JtcStatus  # with its frozen prediction
    executing: Executing
    outcome: PickOutcome | None
    attempt: PlanBundle | None
    answers: Mapping[str, Answer]  # per subtree, the NEWEST answer; kept until a newer request id of it runs
    faults: tuple[LoopFault, ...]  # control-side faults not yet acknowledged by HandedDown (oldest first, at most 8)
    writes_refused: bool
    stop_requested: bool
    stop_reason: str
    photos: tuple[Any, ...]  # the last 8 tagged frames the control period polled
    planning_stalled: bool

    def __post_init__(self) -> None:
        _freeze(self, answers=self.answers, faults=self.faults, photos=self.photos)


@dataclass(frozen=True)
class ClearVerdict:
    """The cell's answer to "clear this fault" (`clear(fault, jtc)`): the rig binds its in-session trip recovery, sim
    binds a function that always clears. A refusal ends the run with its reason (ruling R20)."""

    cleared: bool
    reason: str = ""


@dataclass(frozen=True)
class PickHistory:
    """The counts the trees decide on (never the ledger's)."""

    successes: int = 0
    failures: int = 0
    attempts: int = 0  # successes + failures + unplaced
    failed: tuple[FailedAttempt, ...] = ()  # misses of this perception cycle: emptied on a success and on a ready reaction
    attempts_by_object: Mapping[str, int] = field(default_factory=dict)  # failed tries per object: never reset
    tallied: str = ""  # the last bundle id counted
    tallied_attempts: int = 0  # how many of that bundle's scored attempts are counted (a pending bundle's too)
    unplaced: int = 0  # attempts the run ended with the object in the hand and no place: no verdict (R27)
    unplaced_bundle: str = ""  # the last bundle counted unplaced


__all__ = [
    "DECISION_POINTS",
    "PICK_RESULTS",
    "REACTION_KINDS",
    "SEGMENT_KINDS",
    "Answer",
    "AttemptOutcome",
    "ClearVerdict",
    "Executing",
    "HandedDown",
    "JtcStatus",
    "Leg",
    "LoopFault",
    "MotionSegment",
    "PhotoRequest",
    "PickHistory",
    "PickOutcome",
    "PickWaypoints",
    "PlanBundle",
    "PlanTiming",
    "PlannedMotion",
    "Proposals",
    "Reaction",
    "ReadyMotion",
    "ReportedUp",
    "Request",
    "Stage",
    "StartState",
    "SubmitAnswer",
    "SubmitRefusal",
    "SubmitRequest",
    "duration_of",
    "stamp_of",
]
