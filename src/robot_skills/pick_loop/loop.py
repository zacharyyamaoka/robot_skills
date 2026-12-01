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
- moving goal: a candidate with a velocity is planned to its intercept (intercept.solve_intercept: the
  arrival time sets the goal, the goal sets the arrival time; whatever `refine` says).

Baseline mode (`pipelined=False, branches=False`): go to ready, wait to stop, snapshot, wait for the
detection, pick, carry regardless, back to ready. It exists so the KPI difference is measurable.

What the controller is handed (contract C6): by default every load and splice is one robot_msgs
`ConditionalJointTrajectory` (the plain plan plus its triggers and its regrasp / ready branches, the
empty-hand guard as `SignalCondition(empty_signal, "<", empty_below)`). A harness that still passes the
C3 factories `make_trigger` / `make_branch` gets the old call: a plain trajectory plus factory-made
triggers and branches with a callable guard.
"""

from __future__ import annotations

import itertools
import math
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
from .intercept import constant_velocity, solve_intercept

# A refused plan moves on to the next candidate; after this many the arm goes to ready for a fresh image.
MAX_PLAN_REFUSALS = 3
# Stage in which a failure was detected, by decision point.
_FAILED_STAGE = {"bottom": "close", "top": "lift"}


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
    intercept_tolerance_s: float = 1e-3  # moving-goal fixed point: stop when the arrival time moves less than this
    intercept_max_iterations: int = 5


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
                "towards", "resplices", "intercepts",
            ),
            0,
        )
        self._endpoint_shifts: list[float] = []  # per resplice: coarse target -> refined grasp (m)
        self._target_switches = 0  # resplices whose refined pick is a different object than the coarse target
        self._intercept_iterations: list[int] = []
        self._arm_idle_s = 0.0
        self._busy_in_motion_s = 0.0
        self._bottlenecks: list[str] = []
        self._update_stats(0.0)

    # ---------------------------------------------------------------- public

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
        if self._grasps is not None:
            self._schedule_next_pick(now_s, state)
        elif self._coarse is not None:
            self._schedule_toward(now_s, state)
        if self._wants_fresh_image():
            self._snapshot(now_s)
        self._update_stats(now_s)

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
        self._close_attempt(event_s, "fail", _FAILED_STAGE.get(point, point))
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
        if held:
            self._close_attempt(event_s, "success", None)
            self._failed = ()  # the next image is a new scene: a new perception cycle
        else:
            self._counts["empty_carries"] += 1
            self._close_attempt(event_s, "fail", "carry")

    # ---------------------------------------------------------------- perception

    def _snapshot(self, now_s: float) -> None:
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
        )

    # ---------------------------------------------------------------- planning

    def _schedule_next_pick(self, now_s: float, state: JointState) -> None:
        controller = self.controller
        active = self._active
        if controller.status in ("done", "idle", "aborted"):
            how, at_s = "load", None
            start, accel = state, np.zeros(len(state.position))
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
            start, accel = state, np.zeros(len(state.position))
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
            target = self._at_intercept_guess(row.candidate, now_s)
            ready = plan_toward(start, accel, target)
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
                                                 "object_id": target.object_id, "target_xyz": _grasp_xyz(target)})
            return
        self._emit(now_s, "loop", "no_toward", {"candidates": len(coarse)})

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
        self._counts["splices"] += 1
        fields = {"segment": segment.name, "at_s": at_s}
        if segment.kind == "pick":
            fields["object_id"] = segment.plan.grasp.object_id
        self._emit(now_s, "loop", "splice", fields)
        return True

    def _log_resplice(self, now_s: float, toward: _Segment, segment: _Segment, how: str, at_s) -> None:
        target = toward.target
        grasp = segment.plan.grasp
        shift = math.dist(_grasp_xyz(target), _grasp_xyz(grasp)) if target is not None else math.nan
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
        )

    def _at_intercept_guess(self, candidate: GraspCandidate, now_s: float) -> GraspCandidate:
        """A moving coarse target, moved to where it is now (the refined pick solves the real intercept)."""
        if not _moving(candidate):
            return candidate
        return _moved_to(candidate, constant_velocity(candidate.xyz, candidate.velocity_xyz, candidate.seen_s)(now_s))

    def _choose(self, candidates, start, accel, now_s, failed, attempts_by_object, exclude, start_s=None):
        """Best plannable candidate: rerank, skip filtered rows, try up to MAX_PLAN_REFUSALS plans.

        `start_s` (loop clock) is when the plan starts; a moving candidate is planned to its intercept from then."""
        pool = [c for c in candidates if not any(c is used for used in exclude)]
        context = self._rank_context(now_s, start, failed, attempts_by_object)
        start_s = now_s if start_s is None else start_s
        refusals = 0
        for row in rank(pool, context, self.config.weights):
            if row.rejected is not None:
                self._emit(now_s, "planner", "filtered", {"object_id": row.candidate.object_id, "reason": row.rejected})
                continue
            place = self._place_for(row.candidate.class_id)
            if _moving(row.candidate):
                plan = self._plan_intercept(start, accel, row.candidate, place, start_s, now_s)
            else:
                plan = self.planner.plan_pick(start, accel, row.candidate, place)
            if plan is not None:
                self._emit(now_s, "planner", "plan_pick", {"object_id": row.candidate.object_id, "total": row.total})
                # The list's own candidate (exclusion is by identity); a moving one's plan aims at its intercept.
                return plan, row.candidate
            refusals += 1
            self._emit(now_s, "planner", "refused", {"object_id": row.candidate.object_id, "refusals": refusals})
            if refusals >= MAX_PLAN_REFUSALS:
                break
        return None

    def _plan_intercept(self, start, accel, candidate, place, start_s, now_s):
        """Plan a moving candidate to where it will be when the hand gets there (intercept.solve_intercept).

        WHY the descend's end is the arrival: that is when the jaw is around the object; it closes there."""

        def plan_to(goal):
            plan = self.planner.plan_pick(start, accel, _moved_to(candidate, goal), place)
            if plan is None:
                return None
            return plan, _stage_end(plan, "descend", plan.bottom_s)

        result = solve_intercept(
            plan_to,
            constant_velocity(candidate.xyz, candidate.velocity_xyz, candidate.seen_s),
            start_s,
            tolerance_s=self.config.intercept_tolerance_s,
            max_iterations=self.config.intercept_max_iterations,
        )
        if result is None:
            return None
        self._counts["intercepts"] += 1
        self._intercept_iterations.append(result.iterations)
        self._emit(now_s, "planner", "intercept", {
            "object_id": candidate.object_id, "iterations": result.iterations, "converged": result.converged,
            "arrival_s": result.arrival_s, "goal_shift_m": result.goal_shift_m, "goal": result.goal,
        })
        return result.plan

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

    def _place_for(self, class_id: str) -> str:
        places = self.config.place_for_class
        return places.get(class_id, places.get("", ""))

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

    def _close_attempt(self, now_s: float, outcome: str, stage_failed: str | None) -> None:
        row = self._attempt
        if row is None:
            return
        self._attempt = None
        row.update(outcome=outcome, t_end=now_s, stage_failed=stage_failed)
        self.picks.append(row)
        self._counts["successes" if outcome == "success" else "failures"] += 1
        if outcome != "success":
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
            "intercept_iterations": list(self._intercept_iterations),
            "arm_idle_s": self._arm_idle_s,
            "arm_idle_s_per_pick": self._arm_idle_s / picks_done,
            "detector_busy_during_motion_s": self._busy_in_motion_s,
            "bottleneck": list(self._bottlenecks),
            "elapsed_s": elapsed,
            "sppm": counts["successes"] / (elapsed / 60.0) if elapsed > 0.0 else 0.0,
            "success_rate": counts["successes"] / counts["attempts"] if counts["attempts"] else None,
        }

    def _emit(self, t_s: float, lane: str, state: str, fields: Mapping[str, Any] | None = None) -> None:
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


def _stage_end(plan: PickPlan, stage: str, default: float) -> float:
    return next((end for name, _, end in plan.stages if name == stage), default)


def _moving(candidate: GraspCandidate) -> bool:
    return any(abs(float(v)) > 1e-9 for v in candidate.velocity_xyz)


def _grasp_xyz(candidate: GraspCandidate) -> tuple[float, float, float]:
    xyz = candidate.grasp.pose.to_matrix()[:3, 3]
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def _moved_to(candidate: GraspCandidate, xyz) -> GraspCandidate:
    """The candidate with its object centre at `xyz` and its grasp pose translated with it (orientation kept)."""
    shift = np.asarray(xyz, dtype=float) - np.asarray(candidate.xyz, dtype=float)
    matrix = candidate.grasp.pose.to_matrix().copy()
    matrix[:3, 3] += shift
    grasp = replace(candidate.grasp, pose=Pose.from_matrix(matrix))
    return replace(candidate, grasp=grasp, xyz=tuple(float(v) for v in xyz))


__all__ = [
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
