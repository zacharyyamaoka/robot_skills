"""The rules of the pick trees as pure functions: values in, values out.

No device, no clock read, no module state. A leaf of the pick trees is one of these plus its ports, so every rule
can be tested without a cell and read without a tree. Types: `bt_types.py`. Where each rule comes from in the
hand-rolled loop (`loop.py`) is named on the function.

WHY functions and not leaves (Zach, 2026-12-02: "each component is just like Functional core with a component
wrapper"): the leaf is the wrapper; the decision lives here once, for whichever tree controller runs it.

The one argument that is not a plain value is `predicted_state` on the two start functions: the controller's own
query "what will you command at this time" (it changes nothing). It is passed in so the functions stay free of the
controller; the time to ask for is itself a pure result (`rest_at`, `switch_time`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from robot_msgs.manipulation import GRASP_FAILURES, GraspStatus, PlanFailure, PlanResult
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory, concatenate

from .bt_types import (
    AttemptOutcome,
    Executing,
    JtcStatus,
    MotionSegment,
    PickHistory,
    PickOutcome,
    PlanBundle,
    PlannedMotion,
    PlanTiming,
    Proposals,
    Reaction,
    ReadyMotion,
    Stage,
    StartState,
    SubmitRefusal,
    SubmitRequest,
    duration_of,
    stamp_of,
)
from .grasp_rank import FailedAttempt, GraspCandidate, RankedGrasp
from .loop import DROP_AT_LIFT

# A time this close ahead of the controller's clock counts as reached. WHY this number: it is the controller's own
# crossing tolerance (robot_controllers `_switching.CROSSING_TOLERANCE_S`), so "the next controller step crosses this
# time" is decided here on the same tick the controller will switch on.
CROSSING_TOLERANCE_S = 1e-9
# The fastest a primary's last sample may move and still count as "ends at rest at the top of the lift": the
# controller's velocity continuity tolerance (ruling R3: continuity_tol_rad_s = 2e-2, the branching controller's value).
REST_TOLERANCE_RAD_S = 2e-2
# Stage in which a failure was detected, by decision point (loop.py `_FAILED_STAGE`).
FAILED_STAGE = {"bottom": "close", "top": "lift"}
START_TIMES = ("never", "end", "handover", "release_or_rest", "now")
# How long a flown top's stop tail slows the arm to rest when nothing is handed over at the top (`make_bundle`'s
# `fly_top`). WHY 0.3 s: the tail's peak deceleration is 1.5 x speed / length (stop_tail.slow_down), so a joint lifting
# at 3 rad/s brakes at 15 rad/s^2, well under the 40 rad/s^2 the sim envelopes allow; the arm coasts ~0.15 s of path.
FLY_TOP_TAIL_S = 0.3
# Plan refusals that are about the grasp, not the planner: the tree tries the next ranked candidate on these.
GRASP_REFUSALS = (PlanFailure.NO_IK_SOLUTION, PlanFailure.TRAJECTORY_INFEASIBLE, PlanFailure.INVALID_REQUEST,
                  PlanFailure.PLANNING_FAILED)

PredictedStateQuery = Callable[[float], Any]  # jtc.predicted_state: at_s -> (position, velocity, acceleration)


# ------------------------------------------------------------------------------------------------ port literals


def truthy(value: Any) -> bool:
    """A port value as a bool. A literal in the XML reaches a leaf as text in robot_bt and as a number or bool in
    BehaviorTree.CPP, so every leaf parses it the same way here."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def number(value: Any, default: float) -> float:
    """A port value as a float ("inf" included); `default` when unset or empty."""
    if value is None or value == "":
        return default
    return float(value)


def names(value: Any) -> tuple[str, ...]:
    """A comma list on a port ("running,done") as its names."""
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(str(part) for part in value)


# ------------------------------------------------------------------------------------------------ segment names


def start_label(start: StartState) -> str:
    """The label every segment planned from `start` carries: its stamp in whole milliseconds ("4150")."""
    return str(int(round(start.stamp_s * 1000.0)))


def segment_name(role: str, label: str) -> str:
    """`pick-4150`, `place-4150`, `regrasp-4150@bottom`, `ready-4150@top`, `ready-12114`: a pure function of the plan,
    unique per run."""
    return f"{role}-{label}"


def label_of(name: str) -> str:
    """The label of a segment name: `regrasp-4150@bottom` -> `4150@bottom`."""
    return name.partition("-")[2]


def is_reaction_segment(name: str) -> bool:
    """True for a segment a reaction row submits (a place, a re-attempt, a ready at a decision point), false for one
    a plan submits (a pick, a plain ready). The name is the only thing that reaches the controller with the
    trajectory, so the role is read from it, as the hand-rolled loop read `regrasp@bottom`."""
    role = name.partition("-")[0]
    return role in ("place", "regrasp") or "@" in name


# ------------------------------------------------------------------------------------------------ small predicates


def is_held(grasp_status: GraspStatus | None) -> bool:
    """The grasp verdict as held / not held: every state outside robot_msgs `GRASP_FAILURES` is held.

    WHY no status is held (loop.py:1380, Zach, 2026-12-01: never carry an empty hand; "no sensor: assume held"):
    a cell without a jaw signal must still place what it picked."""
    return grasp_status is None or grasp_status.state not in GRASP_FAILURES


def jtc_is(jtc: JtcStatus | None, statuses: Any) -> bool:
    return jtc is not None and jtc.status in names(statuses)


def outcome_is(outcome: PickOutcome | None, results: Any) -> bool:
    return outcome is not None and outcome.result in names(results)


def decided(outcome: PickOutcome | None, plan: PlanBundle | None, point: str) -> bool:
    """This decision point of this bundle is already decided. `point="start"` is the latch against handing a bundle
    over twice."""
    return outcome is not None and plan is not None and (plan.id, point) in outcome.decided


def count_reached(value: Any, limit: Any, offset: Any = 0) -> bool:
    """`value + offset >= limit`; a limit of 0 or less is no limit and is never reached (loop.py:415-421, :675)."""
    if value is None or limit is None:
        return False
    limit = number(limit, 0.0)
    return limit > 0 and number(value, 0.0) + number(offset, 0.0) >= limit


def is_fresh(value: Any, max_age_s: Any, *, now_s: float) -> bool:
    """`value` carries a stamp and is strictly younger than `max_age_s`. Unset, or unstamped, is not fresh."""
    stamp = stamp_of(value)
    return stamp is not None and now_s - stamp < number(max_age_s, math.inf)


def plan_failed_with(plan_result: PlanResult | None, codes: Any) -> bool:
    """The planner refused with one of `codes` (PlanFailure names or values, a comma list)."""
    if plan_result is None or plan_result.failure is None:
        return False
    wanted = {code.lower() for code in names(codes)}
    return plan_result.failure.value in wanted or plan_result.failure.name.lower() in wanted


def heading_to_ready(executing: Executing | None) -> bool:
    """The pending segment, else the active one, ends at ready (loop.py:452, :472)."""
    if executing is None:
        return False
    last = executing.pending or executing.active
    return last is not None and last.ends_at == "ready"


# ------------------------------------------------------------------------------------------------ the controller's segments


def named_by(jtc: JtcStatus, previous: Executing | None) -> Executing:
    """`{executing}` for this tick: the segments the controller itself names as active and pending, looked up in
    the previous value. A pending trajectory the controller replaced or dropped is therefore gone from the port."""
    known = {segment.name: segment for segment in ((previous.active, previous.pending) if previous else ())
             if segment is not None}
    pending = known.get(jtc.pending[0]) if jtc.pending is not None else None
    return Executing(active=known.get(jtc.active), pending=pending)


def after_submit(executing: Executing | None, segment: MotionSegment) -> Executing:
    """`{executing}` right after the controller accepted `segment`: it is what is pending now. WHY inside the tick:
    the controller's status on the blackboard was read before the tick and cannot show a submit made in it."""
    return Executing(active=executing.active if executing else None, pending=segment)


def after_cancel(executing: Executing | None) -> Executing:
    return Executing(active=executing.active if executing else None, pending=None)


def view_is_clear(jtc: JtcStatus | None, executing: Executing | None) -> bool:
    """The arm is out of the camera's view and will stay out: the hand-rolled loop's `_view_clear` flag as a present
    tense reading (set by the trajectory's own clear time or by "done at ready", loop.py:563, :574; cleared by every
    new segment, :1388; held back while a switch is pending, :665)."""
    if jtc is None or executing is None or executing.active is None or executing.pending is not None:
        return False
    if jtc.pending is not None:
        return False
    active = executing.active
    if active.view_clear_s is not None and jtc.clock_s + CROSSING_TOLERANCE_S >= active.view_clear_s:
        return True
    return jtc.status == "done" and active.ends_at == "ready"


def view_clear_at_s(jtc: JtcStatus | None, executing: Executing | None) -> float | None:
    """The loop time from which the arm is out of the camera's view and stays out, on the active segment: its own
    clear time read on the loop clock (`jtc.stamp_s + view_clear_s - jtc.clock_s`), or now when the controller is done
    on a segment that ends at ready; None when there is none, and while a switch is pending (the arm moves again).

    WHY a time and not a yes/no (Zach, 2026-12-02: "the most accurate thing is like the JTC sending a trigger to the
    camera when it knows its passing a certain point"; TWO_LOOPS.md 3.4): a planning loop that ticks slower than the
    control loop arms the photo for that instant ahead of it. At a lead of 0 it answers what `view_is_clear` answers
    (refusing every pending switch, as `view_is_clear` does, keeps the one-thread photo instant unchanged)."""
    if jtc is None or executing is None or executing.active is None or executing.pending is not None:
        return None
    if jtc.pending is not None:
        return None
    active = executing.active
    times = []
    if active.view_clear_s is not None:
        times.append(jtc.stamp_s + (active.view_clear_s - jtc.clock_s))  # in the past once it has cleared
    if jtc.status == "done" and active.ends_at == "ready":
        times.append(jtc.stamp_s)
    return min(times) if times else None


def plan_active(plan: PlanBundle | None, executing: Executing | None, *, ran: bool = False) -> bool:
    """The controller's active or pending segment is this bundle's primary or its place.

    `ran=True` asks whether the controller ran this bundle: False only when it names another active segment and not
    this bundle's (the bundle was at most queued behind it); with no active segment named it cannot tell, and says
    True. WHY (dispatcher ruling R27, 2026-12-03): a pick only queued when a fault comes is no attempt (the ledger opens
    a row when a primary is active), so ControlTree's CloseOnFault closes it lost, not at the fault."""
    if plan is None or executing is None:
        return False
    place = plan.place_segment
    ours = {plan.primary.name} | ({place.name} if place is not None else set())
    if ran:
        return executing.active is None or executing.active.name in ours
    return any(segment is not None and segment.name in ours for segment in (executing.active, executing.pending))


def stage_start(stages: Iterable[Stage], stage: str) -> float | None:
    return next((start for name, start, _ in stages if name == stage), None)


def stage_end(stages: Iterable[Stage], stage: str) -> float | None:
    return next((end for name, _, end in stages if name == stage), None)


def stage_at(stages: Sequence[Stage], clock_s: float) -> str:
    """The stage a segment is in at `clock_s` (loop.py `_stage_at`)."""
    current = stages[0][0] if stages else "return"
    for name, start, _ in stages:
        if clock_s + 1e-9 >= start:
            current = name
    return current


def starts_before(start: StartState | None, plan: PlanBundle | None, point: str) -> bool:
    """`start` lies on the plan's primary, before its stage `point` begins (loop.py:458: a stop turns back only
    while nothing can be in the hand, i.e. while the SWITCH time is before the close)."""
    if start is None or plan is None or start.at_s is None or start.owner != plan.primary.name:
        return False
    begins = stage_start(plan.primary.stages, point)
    if begins is None and point == "close":
        begins = plan.bottom_s  # loop.py:458's default: no close stage on the table, the decision time stands in
    return begins is not None and start.at_s < begins - 1e-9


def decision_due(plan: PlanBundle | None, point: str, jtc: JtcStatus | None, lead_ticks: Any = 1) -> bool:
    """The segment that owns `point` is the controller's ACTIVE one and its clock reaches the decision time within
    `lead_ticks` control periods. Level, not edge: an overdue decision is still due; `decided` makes it fire once.

    WHY `lead_ticks=1` decides on the tick before the crossing (Zach, 2026-12-02: a decision never costs a tick of
    timing error): the trajectory submitted on this tick for exactly that time is switched to by this period's
    controller step, on the same state sample the branching controller's own guard read."""
    if plan is None or jtc is None:
        return False
    if point == "release":
        place = plan.place_segment
        owner, at_s = (place.name, place.release_s) if place is not None else (None, None)
    elif point == "bottom":
        owner, at_s = plan.primary.name, plan.bottom_s
    elif point == "top":
        owner, at_s = plan.primary.name, plan.top_s
    else:
        return False
    if owner is None or at_s is None or jtc.active != owner:
        return False
    return jtc.clock_s + int(number(lead_ticks, 1)) * jtc.dt_s + CROSSING_TOLERANCE_S >= at_s


def proposals_unused(proposals: Proposals | None, spent_stamp: Any, pending_plan: PlanBundle | None,
                     executing: Executing | None, *, max_age_s: Any = math.inf, now_s: float) -> bool:
    """There are proposals nobody has used yet: they exist, are younger than `max_age_s`, and their image is newer
    than `spent_stamp`, than the image of a plan waiting to be handed over, and than that of every segment the
    controller holds. WHY stamps and not "take" (one writer per key): a plan that is dropped hands its proposals
    back without any code, because nothing with their stamp is executing (loop.py:716, :1045-1054)."""
    if proposals is None:
        return False
    stamp = proposals.stamp_s
    if not now_s - stamp < number(max_age_s, math.inf):
        return False
    used = [number(spent_stamp, -math.inf)]
    if pending_plan is not None:
        used.append(pending_plan.grasp.seen_s)
    if executing is not None:
        used.extend(segment.image_stamp_s for segment in (executing.active, executing.pending)
                    if segment is not None and segment.image_stamp_s is not None)
    return all(stamp > other for other in used)


# ------------------------------------------------------------------------------------------------ where the next plan starts


def at_rest(jtc: JtcStatus | None, executing: Executing | None, after_abort: Any = False) -> bool:
    """The controller holds a finished trajectory and nothing is waiting to start. Never true after an abort, unless
    `after_abort`: then the abort hold counts as a rest too (the JTC latched it at the measured pose and takes a
    from-rest submit there, joint_trajectory.py `submit`: "the one form taken after an abort")."""
    holding = ("done", "aborted") if truthy(after_abort) else ("done",)
    return (jtc is not None and jtc.status in holding and jtc.pending is None
            and (executing is None or executing.pending is None))


def start_state(jtc: JtcStatus, predicted: Any, joint_names: Sequence[str], *, at_s: float | None,
                bottleneck: str) -> StartState:
    """A `StartState` from what the controller says it will command (`predicted`: position, velocity, acceleration)."""
    position, velocity, acceleration = predicted
    position = np.asarray(position, dtype=float)
    if at_s is None:
        # From rest the controller holds its last point: zero velocity and acceleration whatever the samples said.
        velocity = np.zeros(len(position))
        acceleration = np.zeros(len(position))
        start_s = jtc.stamp_s
    else:
        start_s = jtc.stamp_s + (at_s - jtc.clock_s)
    state = JointState(name=tuple(joint_names), position=position, velocity=np.asarray(velocity, dtype=float))
    return StartState(state=state, accel=np.asarray(acceleration, dtype=float), owner=jtc.active, at_s=at_s,
                      start_s=float(start_s), bottleneck=bottleneck, stamp_s=jtc.stamp_s)


def _joint_names(joint_names: Sequence[str] | None, executing: Executing | None) -> tuple[str, ...]:
    if joint_names is not None:
        return tuple(joint_names)
    if executing is not None and executing.active is not None:
        return tuple(executing.active.trajectory.joint_names)
    raise ValueError("joint_names is needed: the controller's active segment is not on the executing port")


def start_from_rest(jtc: JtcStatus | None, executing: Executing | None, *, predicted_state: PredictedStateQuery,
                    joint_names: Sequence[str] | None = None, after_abort: Any = False) -> StartState | None:
    """The controller's hold, from the next tick; None unless it is at rest with nothing pending (`after_abort`: the
    abort hold counts, for Recover's moves; TWO_LOOPS.md 4.4).

    WHY the hold and not the measured arm (loop.py:804-816, 2026-12-01): a servoed arm under gravity sits a few mrad
    off the point the controller holds; a plan started from the measured state made the command jump by that sag."""
    if not at_rest(jtc, executing, after_abort):
        return None
    predicted = predicted_state(jtc.clock_s)
    return start_state(jtc, predicted, _joint_names(joint_names, executing), at_s=None, bottleneck="perception")


def switch_time(jtc: JtcStatus | None, executing: Executing | None, plan_timing: PlanTiming | None, *, at: str,
                lead_margin_s: Any = 0.05) -> tuple[float, str] | None:
    """(the time on the running segment's clock the next plan may start at, the bottleneck), or None for "not now".

    The running arm of the hand-rolled `_schedule_next_pick` (loop.py:685-702), with the policy as `at`:
    - "never": never on the move (the sequential tree: plans start from rest only);
    - "end": where the active segment ends, while more than the lead remains;
    - "handover": the mid-return splice. Never on a pick (its decision points are ahead, loop.py:688); on a place
      `max(release end, clock + lead)`; on a ready `clock + lead`;
    - "release_or_rest": a place's release end when the plan lead fits before it (the next pick blends in at the lift's top),
      else not on the move at all (the arm carries on to READY and the next pick starts from rest there); never on a pick or a
      ready. WHY (Zach, 2026-12-05 11:21: "go toward READY after the lift, but queue the next trajectory and blend into it at the top
      of the lift. If it isn't ready by then, carrying on to READY is fine. No flying out and turning back"): "handover" spliced the
      next pick into the return as soon as the lead allowed, so the arm flew toward READY and turned back;
    - "now": `clock + lead` on whatever is running (a stop's turn-back).
    None too when the time is at or past the segment's end: the arm stops first, then it starts from rest
    (loop.py:698). `lead` = the slowest recent plan + `lead_margin_s`."""
    if at not in START_TIMES:
        raise ValueError(f"at {at!r} is not one of {START_TIMES}")
    if at == "never" or jtc is None or jtc.status != "running" or jtc.pending is not None:
        return None
    if executing is not None and executing.pending is not None:
        return None
    active = executing.active if executing is not None else None
    clock = jtc.clock_s
    lead = (plan_timing or PlanTiming()).lead_s(number(lead_margin_s, 0.05))
    soonest = clock + lead
    end = active.duration_s if active is not None else clock + jtc.time_remaining_s
    if at == "end":
        return (end, "arm") if soonest < end - 1e-9 else None
    if at == "release_or_rest":
        if active is None or active.kind != "place" or active.release_end_s is None or active.release_end_s < soonest:
            return None
        at_s, bottleneck = float(active.release_end_s), "arm"
    elif at == "handover":
        if active is None or active.kind == "pick":
            return None
        if active.kind == "place" and active.release_end_s is not None:
            at_s = max(active.release_end_s, soonest)
            bottleneck = "arm" if active.release_end_s >= soonest else "perception"
        else:
            at_s, bottleneck = soonest, "perception"
    else:  # now
        at_s, bottleneck = soonest, "perception"
    if at_s >= end - 1e-9:
        return None
    return at_s, bottleneck


def start_on_the_move(jtc: JtcStatus | None, executing: Executing | None, plan_timing: PlanTiming | None, *, at: str,
                      lead_margin_s: Any = 0.05, predicted_state: PredictedStateQuery,
                      joint_names: Sequence[str] | None = None) -> StartState | None:
    """The state the controller will be commanding at `switch_time(...)`, or None when there is no such time."""
    when = switch_time(jtc, executing, plan_timing, at=at, lead_margin_s=lead_margin_s)
    if when is None:
        return None
    at_s, bottleneck = when
    return start_state(jtc, predicted_state(at_s), _joint_names(joint_names, executing), at_s=at_s,
                       bottleneck=bottleneck)


def trajectory_state_at(trajectory: JointTrajectory, at_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(position, velocity, acceleration) a joint trajectory controller commands at `at_s` on `trajectory`'s own clock
    (0 = its first sample), switched to exactly (no blend): linear between samples, held at rest from its end on, the
    acceleration its own samples' (else its velocities' slope). The same rule as robot_controllers' `sample_held` and
    `acceleration_at`, written here so this module still never imports the controller."""
    times = np.asarray(trajectory.t, dtype=float)
    time = float(times[0]) + float(at_s)
    state = trajectory.joint_state_at(time, extrapolate="clamp")
    position = np.array(state.position, dtype=float)
    velocity = np.array(state.velocity, dtype=float) if state.velocity is not None else np.zeros(len(position))
    zero = np.zeros(len(position))
    if len(times) < 2 or time + CROSSING_TOLERANCE_S >= float(times[-1]):
        return position, zero, zero.copy()  # the hold after the end is at rest
    if time < float(times[0]):
        return position, velocity, zero
    lower = min(max(int(np.searchsorted(times, time, side="right")) - 1, 0), len(times) - 2)
    span = float(times[lower + 1] - times[lower])
    if trajectory.accelerations is not None:
        weight = (time - float(times[lower])) / span
        accelerations = np.asarray(trajectory.accelerations, dtype=float)
        return position, velocity, (1.0 - weight) * accelerations[lower] + weight * accelerations[lower + 1]
    if trajectory.velocities is not None:
        velocities = np.asarray(trajectory.velocities, dtype=float)
        return position, velocity, (velocities[lower + 1] - velocities[lower]) / span
    return position, velocity, zero


def close_switch_time(jtc: JtcStatus | None, executing: Executing | None, plan_timing: PlanTiming | None,
                      attempt: PlanBundle | None, outcome: PickOutcome | None, *,
                      lead_margin_s: Any = 0.05, at: str = "handover") -> tuple[float, str] | None:
    """(the time on the open attempt's PLACE clock the next plan may start at, the bottleneck), or None for "not now":
    the "handover" rule (`switch_time`) answered at the claw's close instead of once the place runs.

    Due only while the open attempt's primary is the controller's active segment, nothing is pending, its bottom
    decision is taken with the attempt still open (the jaw closed on something) and its top is not decided yet. The
    time is the place's `max(release end, the plan lead from now)`, None when that is at or past the place's end
    (the arm stops first, then the plan starts from rest). The plan made from it starts on a segment the controller
    does not hold yet: it is good only if the top hands the place over (`start_gone`).

    WHY (the overlap-lift switch; pick20 five-bar sim, 2026-12-04: ~15 attempts/min, the arm waiting on a plan begun
    only at the lift's top): the plan for the next pick runs while the arm lifts, not after."""
    if jtc is None or jtc.status != "running" or jtc.pending is not None:
        return None
    if executing is not None and executing.pending is not None:
        return None
    if attempt is None or outcome is None or outcome.result != "pending":
        return None
    if jtc.active != attempt.primary.name or (attempt.id, "bottom") not in outcome.decided:
        return None
    if (attempt.id, "top") in outcome.decided:
        return None
    place = attempt.place_segment
    if place is None or place.release_end_s is None:
        return None
    lead = (plan_timing or PlanTiming()).lead_s(number(lead_margin_s, 0.05))
    soonest = jtc.clock_s + lead - float(attempt.top_s)  # on the place's clock, which starts at the top
    if at == "release_or_rest" and float(place.release_end_s) < soonest:
        return None  # switch_time's "release_or_rest": a plan that cannot be ready at the lift's top is not made on the move
    at_s = max(float(place.release_end_s), soonest)
    bottleneck = "arm" if float(place.release_end_s) >= soonest else "perception"
    if at_s >= place.duration_s - 1e-9:
        return None
    return at_s, bottleneck


def start_at_the_close(jtc: JtcStatus | None, executing: Executing | None, plan_timing: PlanTiming | None,
                       attempt: PlanBundle | None, outcome: PickOutcome | None, *,
                       lead_margin_s: Any = 0.05, at: str = "handover") -> StartState | None:
    """The state the controller will command at `close_switch_time(...)` on the open attempt's place, as a start the
    controller checks at the hand-over: owned by the place, timed on its clock. None when there is no such time."""
    when = close_switch_time(jtc, executing, plan_timing, attempt, outcome, lead_margin_s=lead_margin_s, at=at)
    if when is None:
        return None
    at_s, bottleneck = when
    place = attempt.place_segment
    position, velocity, acceleration = trajectory_state_at(place.trajectory, at_s)
    state = JointState(name=tuple(place.trajectory.joint_names), position=position, velocity=velocity)
    start_s = jtc.stamp_s + (float(attempt.top_s) - jtc.clock_s) + at_s
    return StartState(state=state, accel=acceleration, owner=place.name, at_s=float(at_s), start_s=float(start_s),
                      bottleneck=bottleneck, stamp_s=jtc.stamp_s)


def start_gone(plan: Any, executing: Executing | None, attempt: PlanBundle | None, outcome: PickOutcome | None) -> bool:
    """`plan` (a bundle or a move waiting to be handed over) starts on a segment the arm will no longer run: a timed
    start whose owner is neither the controller's active nor its pending segment, nor the open attempt's place while
    its top is still undecided. A start from rest, or no plan, is never gone.

    WHY (the overlap-lift switch): a plan made at the close starts on the place that a HELD top hands over. A miss at
    the top switches to the ready (or a re-attempt) instead, so that start will never be run: handed over it would
    only be refused `owner_changed` and the next plan made from rest. Dropped at once, the next plan starts on the
    move from the arm's new segment, ranked with the miss counted."""
    start = getattr(plan, "valid_for", None)
    if start is None or start.at_s is None:
        return False
    running = {segment.name for segment in (getattr(executing, "active", None), getattr(executing, "pending", None))
               if segment is not None}
    if start.owner in running:
        return False
    if attempt is not None and outcome is not None and outcome.result == "pending":
        place = attempt.place_segment
        if place is not None and place.name == start.owner and (attempt.id, "top") not in outcome.decided:
            return False
    return True


def note_latency(start: StartState | None, plan_timing: PlanTiming | None, *, now_s: float) -> PlanTiming:
    """`plan_timing` with the latency of the plan made from `start`: now - the loop time the start was fixed
    (loop.py:986-988), keeping the last `window`."""
    timing = plan_timing or PlanTiming()
    if start is None:
        return timing
    recent = (*timing.recent_s, max(now_s - start.stamp_s, 0.0))
    return replace(timing, recent_s=recent[-timing.window:])


# ------------------------------------------------------------------------------------------------ choosing a grasp


def first_ranked(ranked: Sequence[RankedGrasp] | None) -> GraspCandidate | None:
    """The first row the hard filters did not reject (loop.py:888-891)."""
    return next((row.candidate for row in ranked or () if row.rejected is None), None)


def next_ranked(ranked: Sequence[RankedGrasp] | None, grasp: GraspCandidate | None) -> GraspCandidate | None:
    """The next row not rejected after `grasp`'s; None when the list is exhausted. `grasp` is found by identity
    (the list's own candidate), else by value."""
    rows = list(ranked or ())
    if grasp is None:
        return first_ranked(rows)
    index = next((position for position, row in enumerate(rows) if row.candidate is grasp), None)
    if index is None:
        index = next((position for position, row in enumerate(rows) if row.candidate == grasp), None)
    if index is None:
        return None
    return first_ranked(rows[index + 1:])


def mark_spent(ranked: Sequence[RankedGrasp] | None, spent_stamp: Any = None) -> float:
    """`spent_stamp` moved up to the image stamp of the ranked list: its proposals were tried and found unusable."""
    stamps = [row.candidate.seen_s for row in ranked or ()]
    return max([number(spent_stamp, -math.inf), *stamps])


# ------------------------------------------------------------------------------------------------ building a bundle


def cut_at(trajectory: JointTrajectory, at_s: float, *, tolerance_s: float = 1e-9) -> tuple[JointTrajectory, JointTrajectory]:
    """`trajectory` cut at `at_s` on its own clock (0 = its first sample): (head, tail). Both hold the sample at the
    cut; the tail's clock starts at 0 there. A cut between two samples gets an interpolated one.

    Raises ValueError when `at_s` is not strictly inside the trajectory."""
    times = np.asarray(trajectory.t, dtype=float) - float(trajectory.t[0])
    if len(times) < 2 or not tolerance_s < at_s < float(times[-1]) - tolerance_s:
        raise ValueError(f"cannot cut a {duration_of(trajectory):.4f} s trajectory at {at_s!r} s: not inside it")
    index = int(np.searchsorted(times, at_s - tolerance_s, side="left"))
    if abs(float(times[index]) - at_s) <= tolerance_s:
        head, tail = trajectory[: index + 1], trajectory[index:]
    else:
        boundary = trajectory.resample([float(trajectory.t[0]) + at_s])
        head, tail = concatenate([trajectory[:index], boundary]), concatenate([boundary, trajectory[index:]])
    return head, tail.replace(t=np.asarray(tail.t, dtype=float) - float(tail.t[0]))


def _split_stages(stages: Iterable[Stage], at_s: float) -> tuple[tuple[Stage, ...], tuple[Stage, ...]]:
    before, after = [], []
    for name, begin, end in stages:
        if end <= at_s + 1e-9:
            before.append((name, begin, end))
        elif begin >= at_s - 1e-9:
            after.append((name, begin - at_s, end - at_s))
        else:  # a stage across the cut is on both sides
            before.append((name, begin, at_s))
            after.append((name, 0.0, end - at_s))
    return tuple(before), tuple(after)


def _end_speed(trajectory: JointTrajectory) -> float:
    if trajectory.velocities is not None:
        return float(np.max(np.abs(trajectory.velocities[-1])))
    step = float(trajectory.t[-1] - trajectory.t[-2])
    return float(np.max(np.abs(trajectory.positions[-1] - trajectory.positions[-2])) / step)


def make_bundle(grasp: GraspCandidate, motion: PlannedMotion, start: StartState, *, parent: PlanBundle | None = None,
                point: str | None = None, rest_tolerance_rad_s: float = REST_TOLERANCE_RAD_S,
                fly_top: Any = False) -> tuple[PlanBundle | None, PlanResult]:
    """A whole pick motion as a bundle: the primary cut at rest at the top of the lift, and the rest of the motion
    as the place, the reaction to "held" there.

    WHY the cut (Zach, 2026-12-02: report and wait is safe by construction): a pick trajectory that runs through to
    the bin carries an empty hand there when nobody reacts. Cut at the top, "submit nothing" always leaves the arm
    stopped over the tray and the level above decides.

    `fly_top` or the motion's own `fly_top` (the overlap-lift switch, default off): a motion that flies through the top is cut there with a stop tail
    (`stop_tail.with_stop_tail`, `FLY_TOP_TAIL_S`) instead of being refused. The primary is the motion up to the top
    and then the tail, so it still ends at rest and "submit nothing" is still safe; a held hand-over at exactly the
    top replaces the tail and the arm flies the planner's motion. A motion at rest at the top is cut as without it.
    WHY (pick20 five-bar sim, 2026-12-04: ~15 attempts/min capped by the lift's rest at the top): held is decided from
    the jaw's own signal sampled through the lift, so the top no longer needs the arm to stop for it.

    `parent` and `point` make it a re-attempt's bundle: the one its parent switches to at that decision point.
    A refusal is a value, never an exception: (None, why)."""
    if (parent is None) != (point is None):
        raise TypeError("a re-attempt's bundle needs both its parent and the decision point it starts at")
    try:
        primary_trajectory, place_trajectory = cut_at(motion.trajectory, motion.top_s)
    except ValueError as error:
        return None, PlanResult(failure=PlanFailure.INVALID_MOTION_PLAN, message=str(error), stage="lift")
    speed = _end_speed(primary_trajectory)
    if speed > rest_tolerance_rad_s and (truthy(fly_top) or bool(getattr(motion, "fly_top", False))):
        try:
            primary_trajectory, place_trajectory = _cut_flying(motion.trajectory, float(motion.top_s))
        except ValueError as error:
            return None, PlanResult(failure=PlanFailure.TRAJECTORY_INFEASIBLE, message=str(error), stage="lift")
        speed = _end_speed(primary_trajectory)
    if speed > rest_tolerance_rad_s:
        return None, PlanResult(
            failure=PlanFailure.TRAJECTORY_INFEASIBLE, stage="lift", margin=rest_tolerance_rad_s - speed, unit="rad/s",
            message=f"the pick does not stop at the top of the lift (a joint still moves at {speed:.4f} rad/s there), "
                    f"so it cannot be cut into a primary that is safe to finish",
        )
    top_s = float(motion.top_s)
    pick_stages, place_stages = _split_stages(motion.stages, top_s)
    if parent is None:
        label, bundle_id, attempt = start_label(start), f"{start_label(start)}-{grasp.object_id}", 1
    else:
        label, bundle_id, attempt = f"{label_of(parent.primary.name)}@{point}", f"{parent.id}@{point}", parent.attempt + 1
    common = {"image_stamp_s": grasp.seen_s, "object_id": grasp.object_id, "class_id": grasp.class_id}
    primary = MotionSegment(
        name=segment_name("pick" if parent is None else "regrasp", label), kind="pick",
        trajectory=primary_trajectory, stages=pick_stages, ends_at="lift_top", attempt=attempt,
        bottleneck=start.bottleneck if attempt == 1 else None, view_clear_s=motion.pick_view_clear_s, **common,
    )
    view_clear_s = None if motion.view_clear_s is None else max(float(motion.view_clear_s) - top_s, 0.0)
    place = MotionSegment(
        name=segment_name("place", label), kind="place", trajectory=place_trajectory, stages=place_stages,
        ends_at="ready", view_clear_s=view_clear_s, release_s=float(motion.release_s) - top_s,
        release_end_s=float(motion.release_end_s) - top_s, **common,
    )
    held = Reaction(point="top", on=("held",), kind="place", segment=place, at_s=top_s)
    bundle = PlanBundle(id=bundle_id, primary=primary, grasp=grasp, attempt=attempt, place=motion.place,
                        bottom_s=float(motion.bottom_s), top_s=top_s, reactions=(held,), valid_for=start)
    return bundle, bundle.result


def _cut_flying(trajectory: JointTrajectory, top_s: float) -> tuple[JointTrajectory, JointTrajectory]:
    """(the motion up to `top_s` and then its stop tail, the motion from `top_s` on with its clock 0 there): `make_bundle`'s
    `fly_top` cut. The tail's period is the motion's own first sample spacing, so a motion on the control grid keeps
    the controller's clock bit for bit (stop_tail.with_stop_tail's WHY)."""
    from .stop_tail import with_stop_tail

    times = np.asarray(trajectory.t, dtype=float)
    if len(times) < 2:
        raise ValueError("a motion of one sample cannot be cut")
    dt_s = float(times[1] - times[0])
    periods = max(int(math.ceil(FLY_TOP_TAIL_S / dt_s - 1e-9)), 1)
    cut = with_stop_tail(trajectory, top_s, periods=periods, dt_s=dt_s)
    if abs(cut.at_s - top_s) > 1e-6:  # off the grid the parts keep their own times; on it they count the controller's
        raise ValueError(f"the flown top's cut landed at {cut.at_s:.6f} s, not at the top {top_s:.6f} s")
    return cut.primary, cut.remainder


def ready_segment(trajectory: JointTrajectory, name: str, *, view_clear_s: float | None = None,
                  image_stamp_s: float | None = None) -> MotionSegment:
    """A trajectory to ready as a segment (its one stage is "return")."""
    return MotionSegment(name=name, kind="ready", trajectory=trajectory,
                         stages=(("return", 0.0, duration_of(trajectory)),), ends_at="ready", view_clear_s=view_clear_s,
                         image_stamp_s=image_stamp_s)


def ready_motion(trajectory: JointTrajectory, start: StartState, *, view_clear_s: float | None = None) -> ReadyMotion:
    """A plan-level move to ready from `start`: `ready-<start stamp in ms>`."""
    name = segment_name("ready", start_label(start))
    return ReadyMotion(segment=ready_segment(trajectory, name, view_clear_s=view_clear_s), valid_for=start)


def ready_reaction(plan: PlanBundle, point: str, trajectory: JointTrajectory, *,
                   view_clear_s: float | None = None, on: tuple[str, ...] = GRASP_FAILURES) -> Reaction:
    """The pre-planned "empty hand at `point` -> go to ready": `ready-<label>@<point>`, switched to at the decision
    time. It keeps the bundle's image stamp, so its proposals still count as used while it flies."""
    name = segment_name("ready", f"{label_of(plan.primary.name)}@{point}")
    segment = ready_segment(trajectory, name, view_clear_s=view_clear_s, image_stamp_s=plan.grasp.seen_s)
    return Reaction(point=point, on=tuple(on), kind="ready", segment=segment, at_s=decision_time(plan, point))


def reattempt_reaction(plan: PlanBundle, point: str, bundle: PlanBundle, *, alternative: MotionSegment | None = None,
                       on: tuple[str, ...] = GRASP_FAILURES) -> Reaction:
    """The pre-planned "empty hand at `point` -> try `bundle`'s grasp at once", with the ready trajectory from the
    same state beside it (what a stop answers the miss with instead)."""
    return Reaction(point=point, on=tuple(on), kind="reattempt", segment=bundle.primary,
                    at_s=decision_time(plan, point), bundle=bundle, alternative=alternative)


def with_reactions(plan: PlanBundle, reactions: Iterable[Reaction]) -> PlanBundle:
    """`plan` with more reactions (the place it was built with stays first)."""
    return replace(plan, reactions=(*plan.reactions, *reactions))


def decision_time(plan: PlanBundle, point: str) -> float:
    return {"bottom": plan.bottom_s, "top": plan.top_s}[point]


# ------------------------------------------------------------------------------------------------ the reaction table


def reaction_for(plan: PlanBundle | None, point: str, grasp_status: GraspStatus | None,
                 stopping: Any = False) -> Reaction | None:
    """The bundle's pre-planned answer at `point` to this grasp verdict, or None when nobody planned one ("you can
    check if someone has given you a traj for this yet", Zach, 2026-12-02). A lookup: it reads no clock and writes
    no latch. While stopping a re-attempt is answered by its ready alternative (loop.py:489: never a new pick)."""
    if plan is None:
        return None
    verdict = "held" if is_held(grasp_status) else grasp_status.state
    hit = next((reaction for reaction in plan.reactions if reaction.point == point and verdict in reaction.on), None)
    if hit is None or hit.kind != "reattempt" or not truthy(stopping):
        return hit
    if hit.alternative is None:
        return None
    return Reaction(point=hit.point, on=hit.on, kind="ready", segment=hit.alternative, at_s=hit.at_s)


def submit_request(motion: Any, jtc: JtcStatus | None, executing: Executing | None,
                   from_rest: Any = False, after_abort: Any = False) -> SubmitRequest | SubmitRefusal | None:
    """What a submit of `motion` (a PlanBundle, a ReadyMotion or a Reaction) sends, or why it is not sent.

    None: nothing to send (`motion` unset). A timed start goes as it is, checked by the controller for continuity
    against what it will be commanding then, with NO measured state (the pose now says nothing about a start in the
    future). A start from rest (the motion's own `at_s` is None, or `from_rest`) goes with the measured state, and
    only when the controller is at rest with nothing pending. WHY refused here otherwise: the controller skips the
    continuity check for a start "on the next tick", so on a running arm it would command a position step.

    `after_abort`: a start from rest is also sent to an aborted controller with nothing pending (its one accepted
    form after an abort; Recover's moves, TWO_LOOPS.md 4.4). A timed start planned on another segment than the one
    now active is refused `owner_changed` (TWO_LOOPS.md 3.3, critique 8): the active clock restarts at every switch,
    so a time on the old clock could read as a future time on the new one. A reaction is timed on its own bundle's
    segment (its decision point is checked active by the row that picks it) and carries no start to check."""
    if motion is None:
        return None
    at_s = None if truthy(from_rest) else motion.at_s
    if at_s is not None:
        start = getattr(motion, "valid_for", None)
        if start is not None and jtc is not None and start.owner != jtc.active:
            return SubmitRefusal(reason="owner_changed", at_s=float(at_s),
                                 detail=f"{motion.segment.name!r} starts at {float(at_s):.4f} s on {start.owner!r}'s "
                                        f"clock, but the controller is now on {jtc.active!r}")
        return SubmitRequest(segment=motion.segment, at_s=float(at_s), with_measured=False)
    if not at_rest(jtc, executing, after_abort):
        status = jtc.status if jtc is not None else "unknown"
        return SubmitRefusal(reason="not_at_rest", at_s=None,
                             detail=f"{motion.segment.name!r} starts from rest, but the controller is {status}"
                                    f"{' with a trajectory pending' if status == 'done' else ''}")
    return SubmitRequest(segment=motion.segment, at_s=None, with_measured=True)


def cancels_pending(plan: PlanBundle | None, jtc: JtcStatus | None, executing: Executing | None) -> bool:
    """The controller's pending trajectory is this bundle's primary, by name: the only one a stop may drop (a pending
    re-attempt has another name and is left alone)."""
    if plan is None:
        return False
    waiting = executing.pending.name if executing is not None and executing.pending is not None else None
    if waiting is None and jtc is not None and jtc.pending is not None:
        waiting = jtc.pending[0]
    return waiting == plan.primary.name


def score_attempt(plan: PlanBundle, point: str, grasp_status: GraspStatus | None, reaction: Reaction | None,
                  submission: Any, outcome: PickOutcome | None, attempt: PlanBundle | None, *,
                  now_s: float) -> tuple[PickOutcome, PlanBundle | None]:
    """The latch after decision `point` of `plan`: (outcome, the bundle of the attempt now open).

    The scoring half of the hand-rolled loop's controller events as one function (loop.py:556-561 held, :576-595 a
    branch taken, :597-612 the release). It marks (plan.id, point) decided, and by `point`:
    - start: the controller accepted the primary -> a new outcome, pending, and `plan` is the open attempt; refused
      -> a new outcome, closed "refused" (not an attempt);
    - bottom, held: the pick goes on. Not held: the attempt failed at "close";
    - top, held: the pick goes on with the place the controller accepted (drop at lift: the attempt is a success
      here, as loop.py:558-560); with nothing accepted the object is "stranded". Not held: failed at "lift";
    - a miss with a re-attempt accepted: that bundle becomes the open attempt and its start is decided; with a
      ready reaction or nothing: the pick is closed "fail";
    - release: held -> success; not held -> failed at "carry" (an empty carry);
    - cancel, lost: closed "cancelled";
    - aborted, tripped (a controller abort, a plant trip; TWO_LOOPS.md 4.3): an open attempt is closed. "stranded"
      when the hand holds what it closed on (the bottom verdict was taken and the monitor still says held), else
      "fail" with the fault as `stage_failed`. WHY the bottom verdict (Zach, 2026-12-02, ruling R20: every failure is
      a FAILURE with its reason, the loop ticks on): before it nothing is known to be in the jaw, and a stranded pick
      sends the arm to settle a hand that may be empty;
    - settled: a stranded pick whose object Recover has placed is closed "fail" at stage "fault".
    A reaction counts only when the controller accepted it. Deciding the same point twice changes nothing."""
    accepted = submission is not None and bool(getattr(submission, "accepted", False))
    if point == "start":
        if decided(outcome, plan, "start"):
            return outcome, attempt
        opened = ((plan.id, "start"),)
        if accepted:
            return PickOutcome(bundle_id=plan.id, result="pending", decided=opened), plan
        return PickOutcome(bundle_id=plan.id, result="refused", decided=opened), attempt
    if outcome is None:
        outcome = PickOutcome(bundle_id=plan.id)
    if (plan.id, point) in outcome.decided:
        return outcome, attempt
    marks = (*outcome.decided, (plan.id, point))
    if point == "settled" and outcome.result == "stranded":
        settled = AttemptOutcome(segment=plan.primary.name, object_id=plan.grasp.object_id, attempt=plan.attempt,
                                 result="fail", stage_failed="fault", reaction="", held_at_lift_top=None,
                                 xyz=tuple(plan.grasp.xyz), t_s=now_s)
        return PickOutcome(bundle_id=outcome.bundle_id, result="fail", decided=marks,
                           attempts=(*outcome.attempts, settled)), attempt
    if outcome.result != "pending":
        return replace(outcome, decided=marks), attempt

    held = is_held(grasp_status)
    took = reaction if reaction is not None and accepted else None
    drops = plan.place == DROP_AT_LIFT
    scored = outcome.attempts
    result = "pending"

    def score(verdict: str, stage_failed: str | None, held_at_lift_top: bool | None = None) -> tuple[AttemptOutcome, ...]:
        return (*scored, AttemptOutcome(
            segment=plan.primary.name, object_id=plan.grasp.object_id, attempt=plan.attempt, result=verdict,
            stage_failed=stage_failed, reaction=took.kind if took is not None else "",
            held_at_lift_top=held_at_lift_top, xyz=tuple(plan.grasp.xyz), t_s=now_s))

    if point in ("cancel", "lost"):
        result = "cancelled"
    elif point in ("aborted", "tripped"):
        if held and (plan.id, "bottom") in outcome.decided:
            result = "stranded"
        else:
            scored, result = score("fail", point), "fail"
    elif point == "settled":
        pass  # an open attempt is not settled: only a stranded one is (above)
    elif point == "release":
        if drops and (plan.id, "top") in outcome.decided:
            result = "success"  # scored at the top; the open only ends the pick
        elif drops:  # no top decision was made: the open at the top is the check (loop.py:600-606)
            scored = score("success" if held else "fail", None if held else "lift", held_at_lift_top=held)
            result = "success" if held else "fail"
        elif held:
            scored, result = score("success", None), "success"
        else:
            scored, result = score("fail", "carry"), "fail"
    elif held:
        if point == "top":
            if drops:
                scored = score("success", None, held_at_lift_top=True)
            if took is None:
                result = "stranded"
    else:
        scored = score("fail", FAILED_STAGE.get(point, point), held_at_lift_top=False if drops and point == "top" else None)
        if took is not None and took.kind == "reattempt" and took.bundle is not None:
            attempt = took.bundle
            marks = (*marks, (took.bundle.id, "start"))
        else:
            result = "fail"
    return PickOutcome(bundle_id=outcome.bundle_id, result=result, decided=marks, attempts=scored), attempt


def tally(outcome: PickOutcome | None, history: PickHistory | None, *,
          unplaced: bool = False) -> tuple[PickHistory, int]:
    """(history with an outcome's scored attempts counted in, picks done = successes so far).

    Each scored attempt is counted once, as soon as it is scored, also while its bundle is still pending (a miss
    whose regrasp still runs). Nothing changes for no outcome, one with nothing new scored, or one already counted:
    calling it every tick is safe. WHY as they are scored (exposed by stage 4's PickLoopConcurrent parity run,
    2026-12-03; Zach, 2026-12-02, ruling R18: N = 1 "must reproduce the single-loop behaviour exactly"): the hand-rolled
    loop counts a miss the moment it is decided (loop.py `_close_attempt`), and the next pick ranked while the regrasp
    still runs must see it. The two reset rules are the hand-rolled loop's: the misses of a perception cycle are
    forgotten on a success and when the arm goes to ready for a fresh image (loop.py:561, :593, :609); the failed
    tries per object never are (:1425). A pick that was refused, cancelled or lost adds no attempt of its own; a closed
    bundle is still marked as counted.

    `unplaced=True` (only Recover's NoPlaceForWhatIsHeld asks): a stranded outcome is the attempt the run ends with, the
    object in the hand and no place. It is counted once as an attempt with no verdict, neither a success nor a failure,
    as the ledger leaves it. WHY (dispatcher ruling R27, 2026-12-03: "ledger and {history} must agree on every run";
    independent check 1 of stage 4): only on that path, so no tally ticked before Recover settles the hand counts it."""
    history = history or PickHistory()
    if outcome is None:
        return history, history.successes
    if unplaced:
        if outcome.result != "stranded" or history.unplaced_bundle == outcome.bundle_id:
            return history, history.successes
        return replace(history, unplaced=history.unplaced + 1, attempts=history.attempts + 1,
                       unplaced_bundle=outcome.bundle_id), history.successes
    counted = history.tallied_attempts if outcome.bundle_id == history.tallied else 0
    new = outcome.attempts[counted:]
    if not new and (outcome.result == "pending" or outcome.bundle_id == history.tallied):
        return history, history.successes
    successes, failures, failed = history.successes, history.failures, history.failed
    tries = dict(history.attempts_by_object)
    for attempt in new:
        if attempt.result == "success":
            successes += 1
            failed = ()
            continue
        failures += 1
        failed = (*failed, FailedAttempt(xyz=attempt.xyz, object_id=attempt.object_id, t_s=attempt.t_s))
        tries[attempt.object_id] = tries.get(attempt.object_id, 0) + 1
        if attempt.reaction == "ready":
            failed = ()
    counted_history = replace(history, successes=successes, failures=failures,
                              attempts=successes + failures + history.unplaced, failed=failed,
                              attempts_by_object=tries, tallied=outcome.bundle_id,
                              tallied_attempts=len(outcome.attempts))
    return counted_history, successes


def stop_reason_of(reason: Any, picks_done: Any, empty_looks: Any, outcome: PickOutcome | None, *,
                   max_picks: Any = 0, empty_looks_to_stop: Any = 0) -> str:
    """Why the loop is stopping, in the hand-rolled loop's words: the reason it was told (a stop request), else
    "object_in_hand" (a held object with no place), else which natural end was reached (loop.py:415-421)."""
    if reason:
        return str(reason)
    if outcome is not None and outcome.result == "stranded":
        return "object_in_hand"
    if count_reached(picks_done, max_picks):
        return "max_picks"
    if count_reached(empty_looks, empty_looks_to_stop):
        return "tray_empty"
    # No limit was given to compare with: an empty look in hand means the tray ran out, else the pick count did.
    return "tray_empty" if number(empty_looks, 0.0) > 0 else "max_picks"


__all__ = [
    "CROSSING_TOLERANCE_S",
    "FAILED_STAGE",
    "GRASP_REFUSALS",
    "REST_TOLERANCE_RAD_S",
    "START_TIMES",
    "after_cancel",
    "after_submit",
    "at_rest",
    "cancels_pending",
    "count_reached",
    "cut_at",
    "decided",
    "decision_due",
    "decision_time",
    "first_ranked",
    "heading_to_ready",
    "is_fresh",
    "is_held",
    "is_reaction_segment",
    "jtc_is",
    "label_of",
    "make_bundle",
    "mark_spent",
    "named_by",
    "names",
    "next_ranked",
    "note_latency",
    "number",
    "outcome_is",
    "plan_active",
    "plan_failed_with",
    "proposals_unused",
    "reaction_for",
    "ready_motion",
    "ready_reaction",
    "ready_segment",
    "reattempt_reaction",
    "score_attempt",
    "segment_name",
    "stage_at",
    "stage_end",
    "stage_start",
    "start_from_rest",
    "start_label",
    "start_on_the_move",
    "start_at_the_close",
    "start_gone",
    "close_switch_time",
    "trajectory_state_at",
    "start_state",
    "starts_before",
    "stop_reason_of",
    "submit_request",
    "switch_time",
    "tally",
    "truthy",
    "view_clear_at_s",
    "view_is_clear",
    "with_reactions",
]
