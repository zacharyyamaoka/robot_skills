"""Pick and place loop v1: keep the arm, the camera's view and perception busy at once.

The loop is pure orchestration over injected parts (contract C3): a branching joint-trajectory
controller (C1, never imported here), a planner, an async detector and a triggered camera (C2).
It learns outcomes only from controller events and signals, never from world truth.

Pipelined mode (v1):
- every plan carries a `clear_view` trigger: the controller fires it from its own clock the moment
  the arm leaves the camera's pick region, and the loop snapshots then (detection overlaps the carry);
- the next pick is spliced at the end of the current release when its grasps are ready, else as soon
  as they arrive, from `predicted_state(clock + splice_lead_s)`, so the arm only stops at ready when
  perception is the bottleneck;
- regrasp branches (`regrasp@bottom`, `regrasp@top`) are planned at plan time from the rerank and armed
  in the controller, which switches to one at the decision point when the jaw reads empty; after
  `max_attempts` the branches go to ready (`ready@bottom`, `ready@top`) for a fresh image.

Refine mode (`refine=True`, off by default; the END side of the two-way sync, docs/DESIGN.md sharpening #2):
- coarse-to-fine: a detector with `poll_coarse` publishes a rough result early (same image, larger error);
  when the arm would otherwise head back to ready (release end) or is waiting there, the loop splices a
  `toward` motion to the pre-grasp above the coarse target; when the refined grasps arrive it re-splices
  the full pick from `predicted_state(clock + splice_lead_s)` - before the descend, never over a decision
  point - and logs a `resplice` event with the end-point shift;
- moving goal (whatever `refine` says): a candidate with a velocity goes to the planner's `plan_moving_pick`
  with the loop time the plan starts at; the planner meets the object where it will be (pick_loop_agent does
  it with robot_trajectories' MovingTarget + moving_pick_and_place, the B1 conveyor's recipe).

Stopping (cancel and natural end; docs/DESIGN.md "Running inside the behaviour tree"):
- `cancel(now_s)` (the behaviour tree halted the PickLoop node) stops new picks and snapshots, swaps every armed regrasp
  branch for a ready branch, and sends the arm to ready: from `predicted_state(clock + splice_lead_s)` if nothing can be
  in the hand yet (before the close stage), else the place finishes first (an empty jaw at a decision point still goes
  to ready, never to the bin) and a pending splice of the next pick is replaced by a ready plan;
- a natural end does the same wind-down: `max_picks` successes, or `empty_detections_to_stop` empty images in a row
  (the tray is empty); both off by default, so a loop built without them runs exactly as before;
- `finished` is true once the arm is at rest at ready (or the controller aborted); `outcome` then says how it ended:
  "succeeded" (a natural end), "cancelled" or "aborted".

Drop at the lift (`place="drop_at_lift"`; the SPPM goal's pick -> lift -> open-at-top -> READY): every pick goes to the
planner's `DROP_AT_LIFT` place slot (the planner opens the jaw at the top of the lift, no carry, then heads for ready out of
view); the held check at the top decision point IS the pick (`branch_declined` there = success, `held_at_lift_top`),
a regrasp or ready branch there is the miss; the release trigger only logs the open. Regrasp branches and pipelining are
unchanged: the next pick splices at the end of the open dwell, else the arm returns to ready, whose clear_view takes the image.

Baseline mode (`pipelined=False, branches=False`): go to ready, wait to stop, snapshot, wait for the
detection, pick, carry regardless, back to ready. It exists so the KPI difference is measurable.

Planning off the control thread (`PickLoop(..., planning_executor=...)`, off by default; Dec 1 2026, for the rig's planner):
- every plan the loop asks for while it ticks (the next pick and its pre-armed branches, a toward move, the stop's ready
  plans) runs as one job on the injected `concurrent.futures.Executor`; `tick` only submits and polls, so the control
  period never waits on a plan. `start()` still plans in the caller's thread (nothing moves yet);
- a splice job starts from `predicted_state(t_s)` with `t_s = clock + measured plan latency + splice_lead_s` (the latency
  is the slowest of the last `plan_latency_window` jobs, measured on the loop clock from submit to the tick that sees the
  result; `plan_latency_s` until one is measured);
- a plan that comes back after its `t_s` (or after the arm stopped) is late: it is dropped, its grasps go back, and the
  next tick plans again from a later predicted state (the measured latency now includes the late one) - or, when no such
  state is left on the active plan, its tail takes the arm to ready and the pick loads from rest there;
- a plan whose start went stale meanwhile (a branch was taken, a new image, a stop) is dropped the same way;
- one job at a time: the loop owns the planner's thread, so a planner that is not thread-safe stays safe.
With no executor every plan runs inline in `tick`, exactly as before.

What the controller is handed (contract C6): by default every load and splice is one robot_msgs
`ConditionalJointTrajectory` (the plain plan plus its triggers and its regrasp / ready branches, the
empty-hand guard as `SignalCondition(empty_signal, "<", empty_below)`). A harness that still passes the
C3 factories `make_trigger` / `make_branch` gets the old call: a plain trajectory plus factory-made
triggers and branches with a callable guard.
"""

from __future__ import annotations

import itertools
import math
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import numpy as np
from robot_msgs.geometry import Pose
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

from .grasp_rank import FailedAttempt, GraspCandidate, RankContext, RankWeights, rank

# A refused plan moves on to the next candidate; after this many the arm goes to ready for a fresh image.
MAX_PLAN_REFUSALS = 3
# refine on a belt: a coarse move heads for where the object will be this far ahead (about one approach).
TOWARD_LEAD_S = 1.0
# How a finished loop ended (PickLoop.outcome), by stop reason.
_OUTCOME = {"cancelled": "cancelled", "max_picks": "succeeded", "tray_empty": "succeeded"}
# The place slot of the drop-at-lift mode (PickLoopConfig.place): the planner opens the jaw at the top of the lift.
DROP_AT_LIFT = "drop_at_lift"
PLACE_MODES = ("bin", DROP_AT_LIFT)
# Stage in which a failure was detected, by decision point.
_FAILED_STAGE = {"bottom": "close", "top": "lift"}
# Async mode: a plan loaded from rest at an idle / aborted controller (which holds the measured arm) still applies when the
# arm reads within this of where it was planned from (sensor noise); further, the plan is planned again from where it is.
REST_TOLERANCE_RAD = 1e-3


class BranchingController(Protocol):  # what C1 provides; the loop never imports robot_controllers
    status: str
    time_s: float
    clock_s: float
    active: str

    def load(self, trajectory, *, name="primary", triggers=(), branches=()) -> None: ...
    def splice(self, trajectory, *, at_s: float, name: str, triggers=(), branches=()) -> None: ...
    def predicted_state(self, at_s: float) -> JointState: ...
    def predicted_accel(self, at_s: float) -> np.ndarray: ...
    def arm_branch(self, branch) -> None: ...
    def disarm(self, name: str) -> bool: ...
    def drain_events(self) -> list: ...


@dataclass(frozen=True)
class PickPlan:
    trajectory: JointTrajectory  # start -> approach -> descend -> close dwell -> lift -> carry -> release dwell -> return
    grasp: GraspCandidate
    stages: tuple[tuple[str, float, float], ...]  # (stage, t0, t1) from the sppm-run/1 stage set
    bottom_s: float  # decision point after the close dwell
    top_s: float  # decision point after the lift
    release_s: float  # start of the release dwell
    clear_view_s: float | None  # first time after top_s the arm is out of the camera's pick region
    place: str  # place slot name


@dataclass(frozen=True)
class ReadyPlan:
    trajectory: JointTrajectory
    clear_view_s: float | None


class PickPlanner(Protocol):
    def plan_pick(self, start: JointState, start_accel, grasp: GraspCandidate, place: str) -> PickPlan | None: ...
    def plan_ready(self, start: JointState, start_accel) -> ReadyPlan: ...
    def tcp_xyz(self, q) -> tuple[float, float, float]: ...
    def reachable(self, grasp: GraspCandidate) -> bool: ...
    # Optional, used only with PickLoopConfig.refine: start -> the grasp's pre-grasp (open jaw), ending at rest
    # there; None when it cannot. def plan_toward(self, start, start_accel, grasp) -> ReadyPlan | None
    # Optional, for candidates with a nonzero velocity_xyz (a belt): the pick on the moving object, the plan's t=0
    # being `start_s` on the loop clock; None when it cannot be caught.
    # def plan_moving_pick(self, start, start_accel, grasp, place, *, start_s: float) -> PickPlan | None


class Detector(Protocol):  # async: results appear later on the loop's clock
    busy: bool

    def submit(self, tagged_frame, now_s: float) -> None: ...
    def poll(self, now_s: float) -> list[tuple[float, list[GraspCandidate]]]: ...
    # Optional, used only with PickLoopConfig.refine: early rough results for the image in work, same shape as
    # poll(). def poll_coarse(self, now_s: float) -> list[tuple[float, list[GraspCandidate]]]


class SnapshotCamera(Protocol):  # C2 TriggeredCamera, driven by the harness
    def trigger(self, stamp_s: float, tag: str): ...
    def poll(self) -> list: ...


@dataclass(frozen=True)
class PickLoopConfig:
    place_for_class: Mapping[str, str]  # class -> place slot ("" key = default)
    empty_signal: str = "gripper_width_m"
    empty_below: float = 0.004  # signal < this at a decision point = empty hand
    max_attempts: int = 2  # attempts per perception cycle (1 + regrasps)
    splice_lead_s: float = 0.05  # switch this far ahead of now (planning latency + margin)
    allowed_classes: frozenset[str] | None = None
    class_priority: Mapping[str, float] = field(default_factory=dict)
    weights: RankWeights = RankWeights()
    pipelined: bool = True  # False = baseline: stop at ready, snapshot, detect, then move
    branches: bool = True  # False = baseline: no regrasp; empty hand carried to the bin
    # True = coarse-to-fine: move toward a coarse target, re-splice when the refined grasps arrive (pipelined only).
    refine: bool = False
    downstream_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)  # belt direction, for the rank's FIFO term
    # Natural ends (None = never): stop after this many successful picks; stop after this many detections in a row that
    # found nothing (the tray is empty). WHY (Zach, Dec 1 2026): the loop runs as one behaviour-tree action, which must
    # be able to answer SUCCESS; a stop by either winds down like a cancel and ends "succeeded".
    max_picks: int | None = None
    empty_detections_to_stop: int | None = None
    # "bin" = carry to the class's place slot; "drop_at_lift" = open at the top of the lift, the held check there being
    # the pick. WHY (Zach / the SPPM goal, Dec 1 2026: "pick -> lift -> drop -> READY", counted as pick-and-lift
    # successes; SPPM e4 records it as pick_putback, putback=drop_at_lift): the loop's regrasps and pipelining stay.
    place: str = "bin"
    # Used only with a planning executor (PickLoop(planning_executor=...)): the plan latency assumed until one is measured,
    # and how many recent latencies the lead takes the slowest of. WHY the slowest, not a mean (Dec 1 2026): a splice planned
    # for a t_s the plan misses is dropped and planned again, so an optimistic lead costs a whole plan.
    plan_latency_s: float = 0.5
    plan_latency_window: int = 8

    def __post_init__(self) -> None:
        if self.place not in PLACE_MODES:
            raise ValueError(f"PickLoopConfig.place {self.place!r} is not one of {PLACE_MODES}")
        if self.plan_latency_s < 0.0 or self.plan_latency_window < 1:
            raise ValueError("PickLoopConfig.plan_latency_s must be >= 0 and plan_latency_window >= 1")


@dataclass(frozen=True)
class LoopEvent:  # everything the harness logs as lanes/events
    t_s: float
    lane: str  # arm | gripper | camera | detector | planner | loop | pick
    state: str  # lane state name, or an event name
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Segment:
    """One trajectory the loop handed (or pre-armed) to the controller, and what it is for."""

    name: str
    kind: Literal["pick", "ready", "toward"]
    plan: PickPlan | ReadyPlan
    attempt: int = 0  # 1 = first try in this perception cycle, 2 = first regrasp, ...; 0 for ready
    at_s: float = 0.0  # as a branch: decision time on the owner's clock
    children: tuple[_Segment, ...] = ()  # pre-armed branches on this segment's clock
    bottleneck: str | None = None  # for a cycle's first pick: which lane the arm waited on
    target: GraspCandidate | None = None  # a toward segment: the coarse candidate it heads for


@dataclass
class _Job:
    """One plan in flight on the planning executor (async mode): what it was planned from, and what to do with it."""

    kind: str  # pick | toward | stop
    future: Any  # concurrent.futures.Future (or anything with done() / result() / cancel())
    submitted_s: float  # loop clock
    apply: Callable[[Any, float], None]  # on the control thread, with the result and the loop time
    active: _Segment | None  # the segment the plan starts on (identity)
    pending: _Segment | None  # the pending splice when it was submitted (identity)
    at_s: float | None = None  # a splice's switch time on the active clock; None = a load from rest or an arming
    rest: np.ndarray | None = None  # a load from rest: the held position it planned from
    restore: list | None = None  # the grasp list it consumed, handed back when the plan is dropped
    stale: bool = False


class PickLoop:
    def __init__(
        self,
        controller: BranchingController,
        planner: PickPlanner,
        detector: Detector,
        camera: SnapshotCamera,
        config: PickLoopConfig,
        *,
        make_trigger: Callable[..., Any] | None = None,
        make_branch: Callable[..., Any] | None = None,
        sink: Callable[[LoopEvent], None] | None = None,
        planning_executor: Any | None = None,
    ) -> None:
        if (make_trigger is None) != (make_branch is None):
            raise TypeError(
                "pass both make_trigger and make_branch (the C3 factory path) or neither (the default: "
                "the controller gets robot_msgs ConditionalJointTrajectory messages)"
            )
        self.controller = controller
        self.planner = planner
        self.detector = detector
        self.camera = camera
        self.config = config
        self._make_trigger = make_trigger if make_trigger is not None else TrajectoryTrigger
        self._make_branch = make_branch
        # WHY the message is the default (Zach, Dec 1 2026, contract C6): guards are data so the plan can
        # cross a process boundary (like_keras / dora) and run on a C++ JTC later, and the message always
        # flattens back to the plain JointTrajectory a basic JTC runs. The factories stay so a harness that
        # still passes them keeps working unchanged.
        self._sends_messages = make_branch is None
        self._sink = sink
        self.picks: list[dict] = []
        self.stats: dict = {}
        self._names = itertools.count()
        self._snapshot_ids = itertools.count()
        self._active: _Segment | None = None
        self._pending_splice: _Segment | None = None
        self._splice_refused = False  # a refused splice waits for the arm to stop, then loads
        self._attempt: dict | None = None  # the open picks row
        self._grasps: list[GraspCandidate] | None = None
        self._grasps_stamp: float | None = None
        self._coarse: list[GraspCandidate] | None = None  # refine: the rough result for the image in work
        self._awaiting_tag: str | None = None
        self._detecting_stamp: float | None = None
        self._view_clear = False
        self._arm_stage: str | None = None
        self._detector_busy = False
        self._failed: tuple[FailedAttempt, ...] = ()  # misses in this perception cycle
        self._attempts_by_object: dict[str, int] = {}
        self._regrasp_started_s: float | None = None
        self._regrasp_times: list[float] = []
        self._start_s = 0.0
        self._last_s = 0.0
        self._counts = dict.fromkeys(
            (
                "attempts", "successes", "failures", "empty_carries", "regrasps", "snapshots", "loads", "splices",
                "towards", "resplices", "moving_picks",
            ),
            0,
        )
        self._endpoint_shifts: list[float] = []  # per resplice: coarse target -> refined grasp (m)
        self._target_switches = 0  # resplices whose refined pick is a different object than the coarse target
        self._arm_idle_s = 0.0
        self._busy_in_motion_s = 0.0
        self._bottlenecks: list[str] = []
        self._pending_at_s: float | None = None  # when the pending splice switches, on the active clock
        self._last_state: JointState | None = None
        self._stop_reason: str | None = None  # cancelled | max_picks | tray_empty, once stopping
        self._outcome: str | None = None  # set when finished: succeeded | cancelled | aborted
        self._empty_detections = 0  # detections in a row that found nothing
        # Planning off the control thread (module docstring); None = every plan inline in tick, as before.
        self._executor = planning_executor
        self._job: _Job | None = None
        self._latencies: deque[float] = deque(maxlen=config.plan_latency_window)
        self._worker = threading.local()  # .buffer: events / counts a job made, replayed on the control thread
        self._plan_counts = {"plan_jobs": 0, "late_plans": 0, "stale_plans": 0, "failed_plans": 0}
        self._latency_log: list[float] = []
        self._update_stats(0.0)

    # ---------------------------------------------------------------- public

    @property
    def stopping(self) -> bool:
        """True from a cancel or a natural end on: no new pick, no new snapshot."""
        return self._stop_reason is not None

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def finished(self) -> bool:
        """The arm is at rest at ready after a stop (or the controller aborted): nothing more will move."""
        return self._outcome is not None

    @property
    def outcome(self) -> str | None:
        """None while running or winding down; then "succeeded" (max_picks / tray empty), "cancelled" or "aborted"."""
        return self._outcome

    def cancel(self, now_s: float) -> None:
        """Stop: no new pick or snapshot; a held object is still placed; the arm ends at rest at ready (`finished`).

        Call it between two ticks, from the thread that ticks the loop (it talks to the controller at once).
        WHY the place finishes (the Dec 1 2026 brief for running the loop inside the behaviour tree): a cancelled loop must
        never drop or keep what it holds. From the close stage on the jaw may hold the object, so it goes to its bin;
        only an arm with nothing in hand turns back at once."""
        if self._stop_reason is None:
            self._begin_stop(now_s, "cancelled")
            self._settle(now_s)

    def start(self, now_s: float, state: JointState) -> None:
        """Plan to ready; the first snapshot fires as soon as the arm is clear of the view."""
        self._start_s = self._last_s = now_s
        ready = self.planner.plan_ready(state, np.zeros(len(state.position)))
        self._emit(now_s, "planner", "plan_ready", {"duration_s": _duration(ready.trajectory)})
        segment = _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=ready)
        self._load(now_s, segment)

    def tick(self, now_s: float, state: JointState, signals: Mapping[str, float]) -> None:
        """Call after controller.tick each control period."""
        controller = self.controller
        dt = max(now_s - self._last_s, 0.0)
        self._last_s = now_s
        self._last_state = state
        moving = controller.status == "running"
        if not moving:
            self._arm_idle_s += dt
        elif self.detector.busy:
            self._busy_in_motion_s += dt

        for event in controller.drain_events():
            self._on_controller_event(event, now_s, signals)
        for tagged in self.camera.poll() or ():
            self._on_tagged_frame(tagged, now_s)
        poll_coarse = getattr(self.detector, "poll_coarse", None) if self.config.refine else None
        for stamp, candidates in (poll_coarse(now_s) if poll_coarse is not None else ()) or ():
            self._on_coarse(stamp, candidates, now_s)
        for stamp, candidates in self.detector.poll(now_s) or ():
            self._on_detection(stamp, candidates, now_s)
        if self.detector.busy != self._detector_busy:
            self._detector_busy = bool(self.detector.busy)
            self._emit(now_s, "detector", "busy" if self._detector_busy else "idle")

        self._track_arm_stage(now_s)
        if self._executor is not None:
            self._poll_job(now_s)
        if self._stop_reason is None:
            reason = self._natural_end()
            if reason is not None:
                self._begin_stop(now_s, reason)
        if self._stop_reason is not None:
            if self._executor is not None:
                self._wind_down_async(now_s, state)
            else:
                self._wind_down(now_s, state)
        else:
            if self._grasps is not None:
                if self._executor is not None:
                    self._schedule_next_pick_async(now_s, state)
                else:
                    self._schedule_next_pick(now_s, state)
            elif self._coarse is not None:
                if self._executor is not None:
                    self._schedule_toward_async(now_s, state)
                else:
                    self._schedule_toward(now_s, state)
            if self._wants_fresh_image():
                self._snapshot(now_s)
        self._update_stats(now_s)
        self._settle(now_s)

    # ---------------------------------------------------------------- stopping

    def _natural_end(self) -> str | None:
        config = self.config
        if config.max_picks is not None and self._counts["successes"] >= config.max_picks:
            return "max_picks"
        if config.empty_detections_to_stop is not None and self._empty_detections >= config.empty_detections_to_stop:
            return "tray_empty"
        return None

    def _begin_stop(self, now_s: float, reason: str) -> None:
        self._stop_reason = reason
        self._grasps = None
        self._coarse = None
        self._awaiting_tag = None  # a frame still on its way is dropped, and so is its detection
        self._detecting_stamp = None
        self._emit(now_s, "loop", "stop", {"reason": reason, "segment": self._active.name if self._active else ""})
        if self._executor is not None:
            if self._job is not None and self._job.kind != "stop":
                self._job.stale = True  # a pick or toward plan in flight is never applied after a stop
            self._wind_down_async(now_s, self._last_state)
        else:
            self._wind_down(now_s, self._last_state)

    def _wind_down(self, now_s: float, state: JointState | None) -> None:
        """Every tick while stopping (idempotent): head for ready without new picks, finishing a place in hand."""
        controller = self.controller
        active = self._active
        if active is None or controller.status == "aborted":
            return
        pending = self._pending_splice
        if controller.status in ("done", "idle"):
            if pending is None and active.kind == "toward":
                # at rest over the tray (a refine coarse move): load ready from where the arm is
                start = self._rest_start(state)
                ready = self.planner.plan_ready(start, np.zeros(len(start.position)))
                self._emit(now_s, "planner", "plan_ready", {"branch": "stop"})
                self._load(now_s, _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=ready))
            return
        if pending is not None and pending.kind == "ready":
            return  # already on its way to ready
        clock = float(controller.clock_s)
        soonest = clock + self.config.splice_lead_s
        if active.kind == "pick":
            plan = active.plan
            if soonest < _stage_start(plan, "close", plan.bottom_s) - 1e-9:
                # Nothing in the hand yet: turn back now. The splice drops the regrasp branches; disarm them anyway so
                # no decision point can switch to one before it lands.
                for child in active.children:
                    controller.disarm(child.name)
                if self._splice_ready(soonest, now_s):
                    self._close_attempt(now_s, "cancelled", None)
                return
            self._regrasps_to_ready(now_s, active, clock)
            if pending is not None:
                self._splice_ready(self._splice_time(active, soonest), now_s)  # the next pick, replaced
            return
        if active.kind == "toward" or pending is not None:
            self._splice_ready(self._splice_time(active, soonest), now_s)
        # else a ready plan with nothing pending: it ends at rest at ready on its own

    def _splice_time(self, active: _Segment, soonest: float) -> float:
        """A ready splice that replaces a pending one: never before it (a place in hand finishes), never past the end."""
        at_s = max(soonest, self._pending_at_s if self._pending_at_s is not None else soonest)
        end = _duration(active.plan.trajectory)
        if at_s >= end - 1e-9 and self._pending_at_s is not None:
            at_s = self._pending_at_s
        return at_s

    def _splice_ready(self, at_s: float, now_s: float) -> bool:
        controller = self.controller
        ready = self.planner.plan_ready(controller.predicted_state(at_s), controller.predicted_accel(at_s))
        self._emit(now_s, "planner", "plan_ready", {"branch": "stop"})
        segment = _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=ready)
        return self._splice(segment, at_s, now_s, keep_grasps=None)

    def _regrasps_to_ready(self, now_s: float, active: _Segment, clock: float) -> None:
        """The jaw may hold something: keep the place, but an empty jaw at a decision still ahead goes to ready
        (never a regrasp, never an empty carry), whatever `branches` says."""
        children = list(active.children)
        plan = active.plan
        wanted = [(point, at_s) for point, at_s in (("bottom", plan.bottom_s), ("top", plan.top_s)) if at_s > clock + 1e-9]
        changed = False
        for point, at_s in wanted:
            current = next((c for c in children if c.name.partition("@")[2] == point), None)
            if current is not None and current.kind == "ready":
                continue
            if current is not None:
                self.controller.disarm(current.name)
                children.remove(current)
            start, accel = _state_on(plan.trajectory, at_s)
            ready = self.planner.plan_ready(start, accel)
            self._emit(now_s, "planner", "plan_ready", {"branch": f"ready@{point}"})
            child = _Segment(name=f"ready@{point}", kind="ready", plan=ready, at_s=at_s)
            branch = (
                TrajectoryBranch(child.name, child.at_s, self._empty_hand_condition(), self._message(child))
                if self._sends_messages else self._branch(child)
            )
            try:
                self.controller.arm_branch(branch)
            except ValueError as error:  # the decision point passed meanwhile
                self._emit(now_s, "planner", "arm_refused", {"branch": child.name, "reason": str(error)})
                continue
            children.append(child)
            changed = True
        if changed:
            self._active = replace(active, children=tuple(children))

    def _settle(self, now_s: float) -> None:
        """Latch the outcome once nothing more will move."""
        if self._outcome is not None:
            return
        controller = self.controller
        if controller.status == "aborted" and self._active is not None:
            self._outcome = "aborted"
        elif self._stop_reason is not None and self._active is None:
            self._outcome = _OUTCOME[self._stop_reason]  # stopped before start(): nothing ever moved
        elif (
            self._stop_reason is not None
            and self._job is None
            and self._pending_splice is None
            and controller.status in ("done", "idle")
            and self._active is not None
            and self._active.kind != "toward"
        ):
            self._outcome = _OUTCOME[self._stop_reason]
        else:
            return
        self._emit(now_s, "loop", "finished", {"outcome": self._outcome, "reason": self._stop_reason})

    # ---------------------------------------------------------------- controller events

    def _on_controller_event(self, event, now_s: float, signals: Mapping[str, float]) -> None:
        # Event time on the loop clock: the controller stamps its own time; map it back by the offset.
        event_s = now_s - (float(getattr(self.controller, "time_s", 0.0)) - float(getattr(event, "time_s", 0.0)))
        event_s = min(event_s, now_s)
        kind, name = event.kind, event.name
        if kind == "splice" and self._pending_splice is not None:
            segment, self._pending_splice = self._pending_splice, None
            self._emit(event_s, "loop", "spliced", {"segment": segment.name})
            self._enter(segment, event_s)
        elif kind == "branch_taken":
            self._on_branch_taken(name, event_s)
        elif kind == "branch_declined":
            self._emit(event_s, "gripper", "held", {"decision": name, "width": signals.get(self.config.empty_signal)})
            if self._drops_at_lift and name.partition("@")[2] == "top" and self._attempt is not None:
                # The held check at the top of the lift is the pick (drop-at-lift mode); the open that follows drops it.
                self._close_attempt(event_s, "success", None, held_at_lift_top=True)
                self._failed = ()  # the next image is a new scene: a new perception cycle
        elif kind == "trigger" and name == "clear_view":
            self._view_clear = True
            self._emit(event_s, "loop", "view_clear", {"segment": getattr(event, "segment", "")})
            self._snapshot(event_s)
        elif kind == "trigger" and name == "release":
            self._score_release(event_s, signals)
        elif kind == "done":
            if self._active is not None and self._active.kind == "toward":
                # A toward plan ends over the tray, in the view: wait there for the refined grasps.
                self._emit(event_s, "loop", "toward_reached", {"segment": self._active.name})
                return
            # Every other plan ends at rest at ready, which is out of the camera's view.
            self._view_clear = True

    def _on_branch_taken(self, name: str, event_s: float) -> None:
        active = self._active
        child = next((c for c in (active.children if active else ()) if c.name == name), None)
        if child is None:
            self._emit(event_s, "loop", "unknown_branch", {"branch": name})
            return
        point = name.partition("@")[2]
        self._emit(event_s, "gripper", "empty", {"decision": point})
        extra = {"held_at_lift_top": False} if self._drops_at_lift and point == "top" else {}
        self._close_attempt(event_s, "fail", _FAILED_STAGE.get(point, point), **extra)
        if child.kind == "pick":
            self._counts["regrasps"] += 1
            self._regrasp_started_s = event_s
            self._emit(event_s, "loop", "regrasp", {"branch": name, "object_id": child.plan.grasp.object_id})
        else:
            # Second failure: the list is spent; the ready branch's clear_view trigger takes a fresh image.
            self._grasps = None
            self._failed = ()
            self._emit(event_s, "loop", "to_ready", {"branch": name})
        self._enter(child, event_s)

    def _score_release(self, event_s: float, signals: Mapping[str, float]) -> None:
        held = not self._hand_is_empty(signals)
        self._emit(event_s, "gripper", "open", {"held_at_release": held})
        if self._drops_at_lift:
            # Scored at the top decision when there is one; without one (branches off) the open at the top is the check.
            if self._attempt is not None:
                self._close_attempt(event_s, "success" if held else "fail", None if held else "lift", held_at_lift_top=held)
                if held:
                    self._failed = ()
            return
        if held:
            self._close_attempt(event_s, "success", None)
            self._failed = ()  # the next image is a new scene: a new perception cycle
        else:
            self._counts["empty_carries"] += 1
            self._close_attempt(event_s, "fail", "carry")

    # ---------------------------------------------------------------- perception

    def _snapshot(self, now_s: float) -> None:
        if self._stop_reason is not None:
            return  # stopping: no new image (a clear_view trigger on the way to ready fires nothing)
        if self._job is not None:
            # The plan in flight still applies (inline it would already be spliced), but if it is dropped its list is not
            # handed back: a new image replaces it.
            self._job.restore = None
        tag = f"snapshot-{next(self._snapshot_ids)}"
        self._awaiting_tag = tag
        self._detecting_stamp = None
        self._grasps = None  # a new image replaces the old list (it was for the old scene)
        self._coarse = None
        self._counts["snapshots"] += 1
        self._emit(now_s, "camera", "trigger", {"tag": tag})
        tagged = self.camera.trigger(now_s, tag)
        if tagged is not None:  # on-demand cameras capture and tag at once
            self._on_tagged_frame(tagged, now_s)

    def _on_tagged_frame(self, tagged, now_s: float) -> None:
        if tagged.tag != self._awaiting_tag:
            return  # an older tag: its scene is already superseded
        self._awaiting_tag = None
        self._detecting_stamp = float(tagged.frame_stamp_s)
        self._emit(now_s, "camera", "tag", {"tag": tagged.tag, "frame_stamp_s": self._detecting_stamp,
                                            "stale": bool(getattr(tagged, "stale", False))})
        self.detector.submit(tagged, now_s)

    def _on_detection(self, stamp: float, candidates: Sequence[GraspCandidate], now_s: float) -> None:
        if self._detecting_stamp is None or abs(stamp - self._detecting_stamp) > 1e-9:
            return
        self._detecting_stamp = None
        self._empty_detections = 0 if candidates else self._empty_detections + 1
        self._grasps = list(candidates)
        self._grasps_stamp = stamp
        self._coarse = None  # the refined list supersedes the rough one
        self._emit(now_s, "detector", "result", {"image_stamp_s": stamp, "candidates": len(candidates)})

    def _on_coarse(self, stamp: float, candidates: Sequence[GraspCandidate], now_s: float) -> None:
        if self._detecting_stamp is None or abs(stamp - self._detecting_stamp) > 1e-9:
            return  # not the image in work (or its refined result is already in)
        self._coarse = list(candidates)
        self._emit(now_s, "detector", "coarse", {"image_stamp_s": stamp, "candidates": len(candidates)})

    def _wants_fresh_image(self) -> bool:
        return (
            self._view_clear
            and self._awaiting_tag is None
            and self._detecting_stamp is None
            and self._grasps is None
            and self._pending_splice is None
            and self._job is None
        )

    # ---------------------------------------------------------------- planning

    def _schedule_next_pick(self, now_s: float, state: JointState) -> None:
        controller = self.controller
        active = self._active
        limit = self.config.max_picks
        if limit is not None and self._counts["successes"] + (self._attempt is not None) >= limit:
            return  # the pick in hand may be the last one; schedule more only if it fails
        if controller.status in ("done", "idle", "aborted"):
            how, at_s = "load", None
            start = self._rest_start(state)
            accel = np.zeros(len(start.position))
            start_s = now_s
            bottleneck = "perception"  # the arm stopped and waited for grasps
        elif not self.config.pipelined or self._pending_splice is not None or self._splice_refused:
            return  # baseline waits for the arm to stop
        else:
            clock = float(controller.clock_s)
            soonest = clock + self.config.splice_lead_s
            if active is not None and active.kind == "pick":
                plan = active.plan
                if clock < plan.top_s:
                    return  # the decision points are still ahead; never splice over them
                release_end = _stage_end(plan, "release", plan.release_s)
                at_s = max(release_end, soonest)
                bottleneck = "arm" if release_end >= soonest else "perception"
            else:
                # A ready or toward plan: no decision points; switch as soon as the planner can.
                at_s, bottleneck = soonest, "perception"
            if active is not None and at_s >= _duration(active.plan.trajectory) - 1e-9:
                return  # the arm stops first; load from rest next tick
            how = "splice"
            start, accel = controller.predicted_state(at_s), controller.predicted_accel(at_s)
            start_s = now_s + (at_s - clock)

        toward = active if active is not None and active.kind == "toward" else None
        candidates = self._grasps or []
        chosen = None
        if toward is not None and toward.target is not None:
            # WHY the coarse target first: the arm is already on its way there, so the same object is the
            # smallest end-point shift; any other object only if that one cannot be planned now.
            same = [c for c in candidates if c.object_id == toward.target.object_id]
            chosen = self._choose(same, start, accel, now_s, self._failed, self._attempts_by_object, (), start_s)
        if chosen is None:
            chosen = self._choose(
                candidates, start, accel, now_s, self._failed, self._attempts_by_object, exclude=(), start_s=start_s
            )
        self._grasps = None  # consumed: the regrasp branches below carry what they need from it
        if chosen is None:
            self._emit(now_s, "loop", "no_grasp", {"candidates": len(candidates)})
            if toward is not None:
                # The arm heads for (or waits over) the tray: send it to ready, whose clear_view takes a new image.
                ready = self.planner.plan_ready(start, accel)
                self._emit(now_s, "planner", "plan_ready", {"branch": "toward->ready"})
                segment = _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=ready)
                if how == "load":
                    self._load(now_s, segment)
                else:
                    self._splice(segment, at_s, now_s, keep_grasps=None)
            return  # else the tail of the active plan goes to ready; a fresh image follows when clear
        plan, candidate = chosen
        children = self._branches_for(
            plan, candidate, 1, candidates, self._failed, self._attempts_by_object, (), now_s, start_s
        )
        segment = _Segment(
            name=f"pick-{next(self._names)}", kind="pick", plan=plan, attempt=1, children=children, bottleneck=bottleneck
        )
        if how == "load":
            self._load(now_s, segment)
        elif not self._splice(segment, at_s, now_s, keep_grasps=candidates):
            return
        if toward is not None:
            self._log_resplice(now_s, toward, segment, how, at_s)

    def _schedule_toward(self, now_s: float, state: JointState) -> None:
        """refine: head for the pre-grasp over the coarse target instead of back to ready (or out of a stop at ready).

        WHY only at the last moment (release end, or now when the arm idles at ready): a refined list that arrives
        before then gets the plain v1 splice of the whole pick, so the coarse move never costs a v1 cycle anything."""
        controller = self.controller
        active = self._active
        plan_toward = getattr(self.planner, "plan_toward", None)
        if (
            plan_toward is None
            or not self.config.pipelined
            or (active is not None and active.kind == "toward")
            or self._pending_splice is not None
            or self._splice_refused
        ):
            return
        if controller.status in ("done", "idle", "aborted"):
            how, at_s = "load", None
            start = self._rest_start(state)
            accel = np.zeros(len(start.position))
        else:
            clock = float(controller.clock_s)
            soonest = clock + self.config.splice_lead_s
            if active is not None and active.kind == "pick":
                plan = active.plan
                if clock < plan.top_s:
                    return  # never splice over the decision points
                release_end = _stage_end(plan, "release", plan.release_s)
                if release_end > soonest + self.config.splice_lead_s:
                    return  # the refined list may still arrive in time for the full splice
                at_s = max(release_end, soonest)
            else:
                at_s = soonest
            if active is not None and at_s >= _duration(active.plan.trajectory) - 1e-9:
                return
            how = "splice"
            start, accel = controller.predicted_state(at_s), controller.predicted_accel(at_s)
        coarse, self._coarse = self._coarse or [], None  # one try per rough result
        context = self._rank_context(now_s, start, self._failed, self._attempts_by_object)
        refusals = 0
        for row in rank(coarse, context, self.config.weights):
            if row.rejected is not None:
                continue
            target = row.candidate
            ready = plan_toward(start, accel, self._ahead(target, now_s))
            if ready is None:
                refusals += 1
                if refusals >= MAX_PLAN_REFUSALS:
                    break
                continue
            segment = _Segment(name=f"toward-{next(self._names)}", kind="toward", plan=ready, target=target)
            if how == "load":
                self._load(now_s, segment)
            elif not self._splice(segment, at_s, now_s, keep_grasps=None):
                return
            self._counts["towards"] += 1
            self._emit(now_s, "loop", "toward", {"segment": segment.name, "at_s": at_s, "how": how,
                                                 "object_id": target.object_id, "target_xyz": _grasp_xyz_at(target, now_s)})
            return
        self._emit(now_s, "loop", "no_toward", {"candidates": len(coarse)})

    def _rest_start(self, state: JointState | None) -> JointState:
        """Where a load from rest starts: the controller's hold.

        WHY (Dec 1 2026): after a segment ends ("done") the controller holds its last point, while a servoed arm under
        gravity sits a few mrad off it; a plan started from the measured state made the command jump by that sag in one
        tick (6.78 mrad on the five-bar's joint 1 in MuJoCo, a 3.4 rad/s step from rest: the splice-continuity miss).
        Idle or aborted, the controller holds where the arm is measured, so the plan starts there."""
        controller = self.controller
        if controller.status == "done" or state is None:
            held = controller.predicted_state(float(controller.clock_s))
            return JointState(name=held.name, position=np.asarray(held.position, dtype=float),
                              velocity=np.zeros(len(held.position)))
        return state

    def _splice(self, segment: _Segment, at_s: float, now_s: float, *, keep_grasps) -> bool:
        controller = self.controller
        try:
            if self._sends_messages:
                controller.splice(self._message(segment), at_s=at_s, name=segment.name)
            else:
                controller.splice(
                    segment.plan.trajectory,
                    at_s=at_s,
                    name=segment.name,
                    triggers=self._triggers_for(segment),
                    branches=tuple(self._branch(child) for child in segment.children),
                )
        except ValueError as error:  # SpliceError: continuity refused; wait for the stop and load instead
            self._splice_refused = True
            if keep_grasps is not None:
                self._grasps = keep_grasps
            self._emit(now_s, "planner", "splice_refused", {"reason": str(error), "segment": segment.name})
            return False
        self._pending_splice = segment
        self._pending_at_s = at_s
        self._counts["splices"] += 1
        fields = {"segment": segment.name, "at_s": at_s}
        if segment.kind == "pick":
            fields["object_id"] = segment.plan.grasp.object_id
        self._emit(now_s, "loop", "splice", fields)
        return True

    def _log_resplice(self, now_s: float, toward: _Segment, segment: _Segment, how: str, at_s) -> None:
        target = toward.target
        grasp = segment.plan.grasp
        # Both where they are now (a belt moves them; a static pair is unchanged).
        shift = math.dist(_grasp_xyz_at(target, now_s), _grasp_xyz_at(grasp, now_s)) if target is not None else math.nan
        switched = target is not None and target.object_id != grasp.object_id
        self._counts["resplices"] += 1
        self._endpoint_shifts.append(shift)
        self._target_switches += int(switched)
        self._emit(now_s, "loop", "resplice", {
            "segment": segment.name, "from": toward.name, "how": how, "at_s": at_s,
            "object_id": grasp.object_id, "target_object_id": target.object_id if target else None,
            "endpoint_shift_m": shift, "switched_object": switched,
        })

    def _rank_context(self, now_s, start, failed, attempts_by_object) -> RankContext:
        return RankContext(
            now_s=now_s,
            tcp_xyz=tuple(self.planner.tcp_xyz(start.position)),
            allowed_classes=self.config.allowed_classes,
            class_priority=self.config.class_priority,
            failed=tuple(failed),
            attempts_by_object=dict(attempts_by_object),
            reachable=self.planner.reachable,
            downstream_axis=tuple(self.config.downstream_axis),
        )

    def _ahead(self, candidate: GraspCandidate, now_s: float) -> GraspCandidate:
        """A moving coarse target, moved to where it will be TOWARD_LEAD_S from now (the refined pick meets it for real)."""
        if not _moving(candidate):
            return candidate
        age = now_s + TOWARD_LEAD_S - candidate.seen_s
        return _moved_to(candidate, tuple(p + v * age for p, v in zip(candidate.xyz, candidate.velocity_xyz)))

    def _choose(self, candidates, start, accel, now_s, failed, attempts_by_object, exclude, start_s=None):
        """Best plannable candidate: rerank, skip filtered rows, try up to MAX_PLAN_REFUSALS plans.

        `start_s` (loop clock) is when the plan starts; a moving candidate goes to planner.plan_moving_pick from then."""
        pool = [c for c in candidates if not any(c is used for used in exclude)]
        context = self._rank_context(now_s, start, failed, attempts_by_object)
        start_s = now_s if start_s is None else start_s
        refusals = 0
        for row in rank(pool, context, self.config.weights):
            if row.rejected is not None:
                self._emit(now_s, "planner", "filtered", {"object_id": row.candidate.object_id, "reason": row.rejected})
                continue
            place = self._place_for(row.candidate.class_id)
            plan_moving = getattr(self.planner, "plan_moving_pick", None)
            if _moving(row.candidate) and plan_moving is not None:
                plan = plan_moving(start, accel, row.candidate, place, start_s=start_s)
                if plan is not None:
                    self._bump("moving_picks")
            else:
                plan = self.planner.plan_pick(start, accel, row.candidate, place)
            if plan is not None:
                self._emit(now_s, "planner", "plan_pick", {"object_id": row.candidate.object_id, "total": row.total})
                # The list's own candidate (exclusion is by identity); a moving one's plan meets it where it will be.
                return plan, row.candidate
            refusals += 1
            self._emit(now_s, "planner", "refused", {"object_id": row.candidate.object_id, "refusals": refusals})
            if refusals >= MAX_PLAN_REFUSALS:
                break
        return None

    def _branches_for(self, plan, candidate, attempt, candidates, failed, attempts_by_object, used, now_s,
                      start_s=None):
        """Pre-plan what the controller switches to if the jaw reads empty at the bottom or the top.

        WHY at plan time (Zach, Dec 1 2026): the failure is seen inside the controller, which switches
        at once to a trajectory that starts at exactly that state; the regrasp is #2 of a rerank that
        assumes the chosen grasp missed (near-failure, same-object terms), since the arm still blocks
        the view and no new image is possible. `start_s` = when `plan` starts on the loop clock.
        """
        if not self.config.branches:
            return ()
        start_s = now_s if start_s is None else start_s
        used = (*used, candidate)
        missed = (*failed, FailedAttempt(xyz=candidate.xyz, object_id=candidate.object_id, t_s=now_s))
        tries = dict(attempts_by_object)
        tries[candidate.object_id] = tries.get(candidate.object_id, 0) + 1
        children = []
        for point, at_s in (("bottom", plan.bottom_s), ("top", plan.top_s)):
            start, accel = _state_on(plan.trajectory, at_s)
            child = None
            if attempt < self.config.max_attempts:
                chosen = self._choose(candidates, start, accel, now_s, missed, tries, used, start_s + at_s)
                if chosen is not None:
                    regrasp, regrasp_candidate = chosen
                    child = _Segment(
                        name=f"regrasp@{point}", kind="pick", plan=regrasp, attempt=attempt + 1, at_s=at_s,
                        children=self._branches_for(
                            regrasp, regrasp_candidate, attempt + 1, candidates, missed, tries, used, now_s,
                            start_s + at_s,
                        ),
                    )
            if child is None:
                ready = self.planner.plan_ready(start, accel)
                self._emit(now_s, "planner", "plan_ready", {"branch": f"ready@{point}"})
                child = _Segment(name=f"ready@{point}", kind="ready", plan=ready, at_s=at_s)
            children.append(child)
        return tuple(children)

    @property
    def _drops_at_lift(self) -> bool:
        return self.config.place == DROP_AT_LIFT

    def _place_for(self, class_id: str) -> str:
        if self._drops_at_lift:
            return DROP_AT_LIFT
        places = self.config.place_for_class
        return places.get(class_id, places.get("", ""))

    # ---------------------------------------------------------------- planning off the control thread (async mode)

    def _lead(self) -> float:
        """How far ahead of the active clock a splice is planned: the measured plan latency + splice_lead_s."""
        latency = max(self._latencies) if self._latencies else self.config.plan_latency_s
        return latency + self.config.splice_lead_s

    def _submit(self, kind: str, now_s: float, compute: Callable[[], Any], apply: Callable[[Any, float], None], *,
                at_s: float | None = None, rest: np.ndarray | None = None, restore: list | None = None) -> None:
        worker = self._worker

        def job():
            worker.buffer = buffer = []
            try:
                return compute(), buffer
            finally:
                worker.buffer = None

        self._job = _Job(kind=kind, future=self._executor.submit(job), submitted_s=now_s, apply=apply, active=self._active,
                         pending=self._pending_splice, at_s=at_s, rest=rest, restore=restore)
        self._plan_counts["plan_jobs"] += 1
        self._emit(now_s, "planner", "submit", {"kind": kind, "at_s": at_s, "lead_s": self._lead()})

    def _poll_job(self, now_s: float) -> None:
        """Take a finished plan: replay what it logged, then apply it, or drop it when it is stale or late."""
        job = self._job
        if job is None or not job.future.done():
            return
        self._job = None
        latency = max(now_s - job.submitted_s, 0.0)
        self._latencies.append(latency)
        self._latency_log.append(latency)
        try:
            result, buffer = job.future.result()
        except Exception as error:  # noqa: BLE001 - a planner that raised is a refused plan, never a dead loop
            self._plan_counts["failed_plans"] += 1
            self._emit(now_s, "planner", "plan_failed", {"kind": job.kind, "reason": f"{type(error).__name__}: {error}"})
            self._hand_back(job)
            return
        for entry in buffer:
            if entry[0] == "count":
                self._counts[entry[1]] += 1
            else:
                self._emit(*entry[1:])
        fields = {"kind": job.kind, "latency_s": latency, "at_s": job.at_s}
        why = self._job_stale(job)
        if why is not None:
            self._plan_counts["stale_plans"] += 1
            self._emit(now_s, "planner", "plan_stale", {**fields, "why": why})
            self._hand_back(job)
            return
        if job.at_s is not None and self._is_late(job.at_s):
            # WHY drop, not splice later (Dec 1 2026 brief): the plan starts at the state predicted for at_s; any other
            # switch time would jump. The next tick plans again from a later predicted state (the lead now includes this
            # latency), or the active plan's tail takes the arm to ready and the pick loads from rest.
            self._plan_counts["late_plans"] += 1
            self._emit(now_s, "planner", "plan_late", {**fields, "clock_s": float(self.controller.clock_s)})
            self._hand_back(job)
            return
        self._emit(now_s, "planner", "plan_ready_in", fields)
        job.apply(result, now_s)

    def _job_stale(self, job: _Job) -> str | None:
        controller = self.controller
        if job.stale:
            return "stopped"
        if job.active is not self._active:
            return "the active segment changed (a branch or a splice took effect)"
        if job.pending is not self._pending_splice:
            return "the pending splice changed"
        if job.rest is not None:
            if controller.status not in ("done", "idle", "aborted"):
                return "the arm is no longer at rest"
            held = np.asarray(self._rest_start(self._last_state).position, dtype=float)
            # "done" holds the last planned point exactly; idle / aborted hold the measured arm, which reads a little noise
            tolerance = 1e-9 if controller.status == "done" else REST_TOLERANCE_RAD
            if held.shape != job.rest.shape or not np.allclose(held, job.rest, rtol=0.0, atol=tolerance):
                return "the arm rests elsewhere"
        elif job.at_s is not None and controller.status != "running":
            return "the arm stopped before the splice"
        return None

    def _is_late(self, at_s: float) -> bool:
        clock = float(self.controller.clock_s)
        end = _duration(self._active.plan.trajectory) if self._active is not None else 0.0
        return at_s < clock + 1e-9 or at_s >= end - 1e-9

    def _hand_back(self, job: _Job) -> None:
        """A dropped pick plan gives its grasp list back, unless a newer image or a stop has superseded it."""
        if (
            job.restore is not None
            and self._stop_reason is None
            and self._grasps is None
            and self._awaiting_tag is None
            and self._detecting_stamp is None
        ):
            self._grasps = list(job.restore)

    def _schedule_next_pick_async(self, now_s: float, state: JointState) -> None:
        """_schedule_next_pick with the plan in a job: the switch time leads the clock by the measured latency."""
        if self._job is not None:
            return
        controller = self.controller
        active = self._active
        limit = self.config.max_picks
        if limit is not None and self._counts["successes"] + (self._attempt is not None) >= limit:
            return
        rest = None
        if controller.status in ("done", "idle", "aborted"):
            how, at_s = "load", None
            start = self._rest_start(state)
            accel = np.zeros(len(start.position))
            start_s = now_s
            bottleneck = "perception"
            rest = np.asarray(start.position, dtype=float).copy()
        elif not self.config.pipelined or self._pending_splice is not None or self._splice_refused:
            return
        else:
            clock = float(controller.clock_s)
            soonest = clock + self._lead()
            if active is not None and active.kind == "pick":
                plan = active.plan
                if clock < plan.top_s:
                    return  # never splice over the decision points
                release_end = _stage_end(plan, "release", plan.release_s)
                at_s = max(release_end, soonest)
                bottleneck = "arm" if release_end >= soonest else "perception"
            else:
                at_s, bottleneck = soonest, "perception"
            if active is not None and at_s >= _duration(active.plan.trajectory) - 1e-9:
                return  # the arm stops first; load from rest
            how = "splice"
            start, accel = controller.predicted_state(at_s), controller.predicted_accel(at_s)
            start_s = now_s + (at_s - clock)

        toward = active if active is not None and active.kind == "toward" else None
        candidates = list(self._grasps or [])
        self._grasps = None  # consumed by the job; handed back if its plan is dropped
        failed, tries = tuple(self._failed), dict(self._attempts_by_object)

        def compute():
            chosen = None
            if toward is not None and toward.target is not None:
                same = [c for c in candidates if c.object_id == toward.target.object_id]
                chosen = self._choose(same, start, accel, now_s, failed, tries, (), start_s)
            if chosen is None:
                chosen = self._choose(candidates, start, accel, now_s, failed, tries, exclude=(), start_s=start_s)
            if chosen is None:
                ready = None
                if toward is not None:
                    ready = self.planner.plan_ready(start, accel)
                    self._emit(now_s, "planner", "plan_ready", {"branch": "toward->ready"})
                return None, None, ready
            plan, candidate = chosen
            children = self._branches_for(plan, candidate, 1, candidates, failed, tries, (), now_s, start_s)
            return plan, candidate, children

        def apply(result, t_s):
            plan, candidate, extra = result
            if plan is None:
                self._emit(t_s, "loop", "no_grasp", {"candidates": len(candidates)})
                if extra is not None:
                    segment = _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=extra)
                    if how == "load":
                        self._load(t_s, segment)
                    else:
                        self._splice(segment, at_s, t_s, keep_grasps=None)
                return
            segment = _Segment(name=f"pick-{next(self._names)}", kind="pick", plan=plan, attempt=1, children=extra,
                               bottleneck=bottleneck)
            if how == "load":
                self._load(t_s, segment)
            elif not self._splice(segment, at_s, t_s, keep_grasps=candidates):
                return
            if toward is not None:
                self._log_resplice(t_s, toward, segment, how, at_s)

        self._submit("pick", now_s, compute, apply, at_s=at_s, rest=rest, restore=candidates)

    def _schedule_toward_async(self, now_s: float, state: JointState) -> None:
        """_schedule_toward with the plan in a job (same gating, the lead from the measured latency)."""
        if self._job is not None:
            return
        controller = self.controller
        active = self._active
        plan_toward = getattr(self.planner, "plan_toward", None)
        if (
            plan_toward is None
            or not self.config.pipelined
            or (active is not None and active.kind == "toward")
            or self._pending_splice is not None
            or self._splice_refused
        ):
            return
        rest = None
        if controller.status in ("done", "idle", "aborted"):
            how, at_s = "load", None
            start = self._rest_start(state)
            accel = np.zeros(len(start.position))
            rest = np.asarray(start.position, dtype=float).copy()
        else:
            clock = float(controller.clock_s)
            soonest = clock + self._lead()
            if active is not None and active.kind == "pick":
                plan = active.plan
                if clock < plan.top_s:
                    return
                release_end = _stage_end(plan, "release", plan.release_s)
                if release_end > soonest + self.config.splice_lead_s:
                    return
                at_s = max(release_end, soonest)
            else:
                at_s = soonest
            if active is not None and at_s >= _duration(active.plan.trajectory) - 1e-9:
                return
            how = "splice"
            start, accel = controller.predicted_state(at_s), controller.predicted_accel(at_s)
        coarse, self._coarse = self._coarse or [], None  # one try per rough result
        failed, tries = tuple(self._failed), dict(self._attempts_by_object)

        def compute():
            context = self._rank_context(now_s, start, failed, tries)
            refusals = 0
            for row in rank(coarse, context, self.config.weights):
                if row.rejected is not None:
                    continue
                target = row.candidate
                ready = plan_toward(start, accel, self._ahead(target, now_s))
                if ready is None:
                    refusals += 1
                    if refusals >= MAX_PLAN_REFUSALS:
                        break
                    continue
                return target, ready
            return None, None

        def apply(result, t_s):
            target, ready = result
            if target is None:
                self._emit(t_s, "loop", "no_toward", {"candidates": len(coarse)})
                return
            segment = _Segment(name=f"toward-{next(self._names)}", kind="toward", plan=ready, target=target)
            if how == "load":
                self._load(t_s, segment)
            elif not self._splice(segment, at_s, t_s, keep_grasps=None):
                return
            self._counts["towards"] += 1
            self._emit(t_s, "loop", "toward", {"segment": segment.name, "at_s": at_s, "how": how,
                                               "object_id": target.object_id, "target_xyz": _grasp_xyz_at(target, t_s)})

        self._submit("toward", now_s, compute, apply, at_s=at_s, rest=rest)

    def _wind_down_async(self, now_s: float, state: JointState | None) -> None:
        """_wind_down with every ready plan in a job; one step per job, re-judged every tick (idempotent)."""
        if self._job is not None:
            return  # one plan at a time; a stale pick plan finishes (and is dropped) first
        controller = self.controller
        active = self._active
        if active is None or controller.status == "aborted":
            return
        pending = self._pending_splice
        planner = self.planner
        if controller.status in ("done", "idle"):
            if pending is None and active.kind == "toward":
                start = self._rest_start(state)

                def compute_rest():
                    self._emit(now_s, "planner", "plan_ready", {"branch": "stop"})
                    return planner.plan_ready(start, np.zeros(len(start.position)))

                def apply_rest(ready, t_s):
                    self._load(t_s, _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=ready))

                self._submit("stop", now_s, compute_rest, apply_rest, rest=np.asarray(start.position, dtype=float).copy())
            return
        if pending is not None and pending.kind == "ready":
            return
        clock = float(controller.clock_s)
        soonest = clock + self._lead()
        if active.kind == "pick":
            plan = active.plan
            if soonest < _stage_start(plan, "close", plan.bottom_s) - 1e-9:
                # Nothing in the hand yet: turn back as soon as a plan can be in. The regrasp branches stay armed until the
                # ready splice replaces them (it drops them; disarmed in the same tick, as inline).
                self._submit_ready_splice(now_s, soonest, disarm=active.children, cancel_attempt=True)
                return
            wanted = [(point, at_s) for point, at_s in (("bottom", plan.bottom_s), ("top", plan.top_s)) if at_s > clock + 1e-9]
            missing = [(point, at_s) for point, at_s in wanted
                       if not any(c.name.partition("@")[2] == point and c.kind == "ready" for c in active.children)]
            if missing:
                trajectory = plan.trajectory

                def compute_branches():
                    out = []
                    for point, at_s in missing:
                        start, accel = _state_on(trajectory, at_s)
                        ready = planner.plan_ready(start, accel)
                        self._emit(now_s, "planner", "plan_ready", {"branch": f"ready@{point}"})
                        out.append((point, at_s, ready))
                    return out

                def apply_branches(readies, t_s):
                    self._arm_ready_branches(t_s, readies)

                self._submit("stop", now_s, compute_branches, apply_branches)
                return
            if pending is not None:
                self._submit_ready_splice(now_s, self._splice_time(active, soonest))
            return
        if active.kind == "toward" or pending is not None:
            self._submit_ready_splice(now_s, self._splice_time(active, soonest))

    def _submit_ready_splice(self, now_s: float, at_s: float, *, disarm: tuple = (), cancel_attempt: bool = False) -> None:
        controller = self.controller
        start, accel = controller.predicted_state(at_s), controller.predicted_accel(at_s)
        planner = self.planner

        def compute():
            ready = planner.plan_ready(start, accel)
            self._emit(now_s, "planner", "plan_ready", {"branch": "stop"})
            return ready

        def apply(ready, t_s):
            for child in disarm:
                controller.disarm(child.name)
            segment = _Segment(name=f"ready-{next(self._names)}", kind="ready", plan=ready)
            if self._splice(segment, at_s, t_s, keep_grasps=None) and cancel_attempt:
                self._close_attempt(t_s, "cancelled", None)

        self._submit("stop", now_s, compute, apply, at_s=at_s)

    def _arm_ready_branches(self, now_s: float, readies) -> None:
        """The second half of _regrasps_to_ready: swap each decision point's branch for its ready plan."""
        active = self._active
        children = list(active.children)
        changed = False
        for point, at_s, ready in readies:
            current = next((c for c in children if c.name.partition("@")[2] == point), None)
            if current is not None and current.kind == "ready":
                continue
            if current is not None:
                self.controller.disarm(current.name)
                children.remove(current)
            child = _Segment(name=f"ready@{point}", kind="ready", plan=ready, at_s=at_s)
            branch = (
                TrajectoryBranch(child.name, child.at_s, self._empty_hand_condition(), self._message(child))
                if self._sends_messages else self._branch(child)
            )
            try:
                self.controller.arm_branch(branch)
            except ValueError as error:  # the decision point passed meanwhile
                self._emit(now_s, "planner", "arm_refused", {"branch": child.name, "reason": str(error)})
                continue
            children.append(child)
            changed = True
        if changed:
            self._active = replace(active, children=tuple(children))

    # ---------------------------------------------------------------- controller handoff

    def _load(self, now_s: float, segment: _Segment) -> None:
        if self._sends_messages:
            self.controller.load(self._message(segment), name=segment.name)
        else:
            self.controller.load(
                segment.plan.trajectory,
                name=segment.name,
                triggers=self._triggers_for(segment),
                branches=tuple(self._branch(child) for child in segment.children),
            )
        self._splice_refused = False
        self._counts["loads"] += 1
        self._emit(now_s, "loop", "load", {"segment": segment.name})
        self._enter(segment, now_s)

    def _message(self, segment: _Segment) -> ConditionalJointTrajectory:
        """The segment's plan, its triggers and its pre-armed branches (recursively) as one robot_msgs message."""
        return ConditionalJointTrajectory(
            trajectory=segment.plan.trajectory,
            triggers=self._triggers_for(segment),
            branches=tuple(
                TrajectoryBranch(child.name, child.at_s, self._empty_hand_condition(), self._message(child))
                for child in segment.children
            ),
        )

    def _empty_hand_condition(self) -> SignalCondition:
        # WHY (Zach, Dec 1 2026): never carry an empty hand to the bin. The same rule as the factory path's
        # callable guard, as data: a missing signal never holds (no sensor: assume held).
        return SignalCondition(self.config.empty_signal, "<", self.config.empty_below)

    def _branch(self, segment: _Segment):
        return self._make_branch(
            name=segment.name,
            at_s=segment.at_s,
            guard=self._hand_is_empty_guard,
            trajectory=segment.plan.trajectory,
            triggers=self._triggers_for(segment),
            branches=tuple(self._branch(child) for child in segment.children),
        )

    def _triggers_for(self, segment: _Segment) -> tuple:
        plan = segment.plan
        triggers = []
        # A toward plan ends over the tray: no clear_view on it (the image for this pick is already in work).
        if self.config.pipelined and segment.kind != "toward":
            # WHY in the trajectory (Zach, Dec 1 2026): the camera trigger lives in the low-level
            # controller, fired from its own clock, so a slowed or spliced motion still fires at the
            # right place on the path. No clear point found: fire at the end (ready is out of view).
            clear_at = plan.clear_view_s if plan.clear_view_s is not None else _duration(plan.trajectory)
            triggers.append(self._make_trigger(at_s=clear_at, name="clear_view", payload={}))
        if isinstance(plan, PickPlan):
            triggers.append(
                self._make_trigger(at_s=plan.release_s, name="release", payload={"object_id": plan.grasp.object_id})
            )
        return tuple(sorted(triggers, key=lambda trigger: trigger.at_s))

    def _hand_is_empty_guard(self, state: JointState, signals: Mapping[str, float]) -> bool:
        # WHY (Zach, Dec 1 2026): never carry an empty hand to the bin. An empty jaw at the bottom or
        # the top switches the controller to the pre-armed regrasp / ready branch instead of the carry.
        return self._hand_is_empty(signals)

    def _hand_is_empty(self, signals: Mapping[str, float] | None) -> bool:
        value = (signals or {}).get(self.config.empty_signal)
        return value is not None and float(value) < self.config.empty_below  # no sensor: assume held

    # ---------------------------------------------------------------- bookkeeping

    def _enter(self, segment: _Segment, now_s: float) -> None:
        self._active = segment
        self._view_clear = False
        self._arm_stage = None
        if segment.kind != "pick":
            return
        grasp = segment.plan.grasp
        if segment.attempt == 1:
            self._bottlenecks.append(segment.bottleneck or "perception")
        self._counts["attempts"] += 1
        self._attempt = {
            "object_id": grasp.object_id,
            "class_id": grasp.class_id,
            "outcome": None,
            "attempt": segment.attempt,
            "t_start": now_s,
            "t_end": None,
            "stage_failed": None,
            "segment": segment.name,
            "image_stamp_s": grasp.seen_s,
            "bottleneck": segment.bottleneck if segment.attempt == 1 else None,
        }
        self._emit(now_s, "pick", "attempt", {"object_id": grasp.object_id, "attempt": segment.attempt})

    def _close_attempt(self, now_s: float, outcome: str, stage_failed: str | None, **extra: Any) -> None:
        row = self._attempt
        if row is None:
            return
        self._attempt = None
        row.update(outcome=outcome, t_end=now_s, stage_failed=stage_failed)
        if self._drops_at_lift:
            # WHY these two keys: SPPM ruler v2 counts a pick_putback cycle whose put-back is drop_at_lift by its
            # held-at-the-lift-top check (bam_robot_activity real_picks, the e4 reader); a sim run writes the same.
            row.update(putback=DROP_AT_LIFT, held_at_lift_top=extra.get("held_at_lift_top"))
        self.picks.append(row)
        if outcome in ("success", "fail"):  # a cancelled attempt is neither
            self._counts["successes" if outcome == "success" else "failures"] += 1
        if outcome == "fail":
            self._failed = (*self._failed, FailedAttempt(xyz=self._xyz_of(row), object_id=row["object_id"], t_s=now_s))
            self._attempts_by_object[row["object_id"]] = self._attempts_by_object.get(row["object_id"], 0) + 1
        self._emit(now_s, "pick", outcome, {k: row[k] for k in ("object_id", "attempt", "stage_failed")})

    def _xyz_of(self, row: dict) -> tuple[float, float, float]:
        active = self._active
        if active is not None and active.kind == "pick" and active.plan.grasp.object_id == row["object_id"]:
            return active.plan.grasp.xyz
        return (0.0, 0.0, 0.0)

    def _track_arm_stage(self, now_s: float) -> None:
        controller = self.controller
        active = self._active
        if controller.status != "running":
            stage = "idle"
        elif active is not None and active.kind == "pick":
            stage = _stage_at(active.plan.stages, float(controller.clock_s))
        elif active is not None and active.kind == "toward":
            stage = "approach"
        else:
            stage = "return"
        if stage == self._arm_stage:
            return
        self._arm_stage = stage
        self._emit(now_s, "arm", stage, {"segment": active.name if active else ""})
        if stage == "close":
            self._emit(now_s, "gripper", "close")
            if self._regrasp_started_s is not None:
                self._regrasp_times.append(now_s - self._regrasp_started_s)
                self._regrasp_started_s = None

    def _update_stats(self, now_s: float) -> None:
        elapsed = max(now_s - self._start_s, 0.0)
        counts = self._counts
        picks_done = max(len(self._bottlenecks), 1)
        self.stats = {
            **counts,
            "regrasp_time_s": (sum(self._regrasp_times) / len(self._regrasp_times)) if self._regrasp_times else None,
            "regrasp_times_s": list(self._regrasp_times),
            "endpoint_shift_m": list(self._endpoint_shifts),
            "target_switches": self._target_switches,

            "arm_idle_s": self._arm_idle_s,
            "arm_idle_s_per_pick": self._arm_idle_s / picks_done,
            "detector_busy_during_motion_s": self._busy_in_motion_s,
            "bottleneck": list(self._bottlenecks),
            "elapsed_s": elapsed,
            "sppm": counts["successes"] / (elapsed / 60.0) if elapsed > 0.0 else 0.0,
            "success_rate": counts["successes"] / counts["attempts"] if counts["attempts"] else None,
        }
        if self._executor is not None:
            latencies = self._latency_log
            self.stats.update(self._plan_counts, plan_latency_s=list(latencies),
                              plan_latency_max_s=max(latencies) if latencies else None, plan_lead_s=self._lead())

    def _bump(self, count: str) -> None:
        buffer = getattr(self._worker, "buffer", None)
        if buffer is not None:  # inside a planning job: counted on the control thread when its result is taken
            buffer.append(("count", count))
        else:
            self._counts[count] += 1

    def _emit(self, t_s: float, lane: str, state: str, fields: Mapping[str, Any] | None = None) -> None:
        buffer = getattr(self._worker, "buffer", None)
        if buffer is not None:  # inside a planning job: the sink is the control thread's, so the event waits for it
            buffer.append(("emit", t_s, lane, state, dict(fields or {})))
            return
        if self._sink is not None:
            self._sink(LoopEvent(t_s=t_s, lane=lane, state=state, fields=dict(fields or {})))


def _duration(trajectory: JointTrajectory) -> float:
    return float(trajectory.t[-1] - trajectory.t[0]) if len(trajectory) > 1 else 0.0


def _state_on(trajectory: JointTrajectory, at_s: float) -> tuple[JointState, np.ndarray]:
    """The planned state (and acceleration) at `at_s` on the trajectory's own clock (t=0 = first sample)."""
    time = float(trajectory.t[0]) + at_s
    point = trajectory.at(time, extrapolate="clamp")
    joints = len(trajectory.joint_names)
    velocity = point.velocities if point.velocities is not None else np.zeros(joints)
    accel = point.accelerations if point.accelerations is not None else np.zeros(joints)
    state = JointState(name=trajectory.joint_names, position=point.positions, velocity=velocity)
    return state, np.asarray(accel, dtype=float)


def _stage_at(stages: Sequence[tuple[str, float, float]], clock_s: float) -> str:
    current = stages[0][0] if stages else "return"
    for name, start, _ in stages:
        if clock_s + 1e-9 >= start:
            current = name
    return current


def _stage_start(plan: PickPlan, stage: str, default: float) -> float:
    return next((start for name, start, _ in plan.stages if name == stage), default)


def _stage_end(plan: PickPlan, stage: str, default: float) -> float:
    return next((end for name, _, end in plan.stages if name == stage), default)


def _moving(candidate: GraspCandidate) -> bool:
    return any(abs(float(v)) > 1e-9 for v in candidate.velocity_xyz)


def _grasp_xyz(candidate: GraspCandidate) -> tuple[float, float, float]:
    xyz = candidate.grasp.pose.to_matrix()[:3, 3]
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def _grasp_xyz_at(candidate: GraspCandidate, t_s: float) -> tuple[float, float, float]:
    """The grasp point where the object is at loop time `t_s` (it moves at velocity_xyz since seen_s)."""
    age = t_s - candidate.seen_s
    return tuple(p + v * age for p, v in zip(_grasp_xyz(candidate), candidate.velocity_xyz))  # type: ignore[return-value]


def _moved_to(candidate: GraspCandidate, xyz) -> GraspCandidate:
    """The candidate with its object centre at `xyz` and its grasp pose translated with it (orientation kept)."""
    shift = np.asarray(xyz, dtype=float) - np.asarray(candidate.xyz, dtype=float)
    matrix = candidate.grasp.pose.to_matrix().copy()
    matrix[:3, 3] += shift
    grasp = replace(candidate.grasp, pose=Pose.from_matrix(matrix))
    return replace(candidate, grasp=grasp, xyz=tuple(float(v) for v in xyz))


__all__ = [
    "DROP_AT_LIFT",
    "PLACE_MODES",
    "BranchingController",
    "Detector",
    "LoopEvent",
    "PickLoop",
    "PickLoopConfig",
    "PickPlan",
    "PickPlanner",
    "ReadyPlan",
    "SnapshotCamera",
]
