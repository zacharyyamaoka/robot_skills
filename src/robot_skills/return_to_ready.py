"""Make a READY recovery plan and verify its sensor recording."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .recover import Recover

if TYPE_CHECKING:
    from robot_models.results import ReadyResult
    from robot_msgs.control import JointCommandSequence, SequenceRun
    from robot_msgs.sensor import JointState

_ARRIVAL_TOLERANCE = math.radians(1.5)
_READY_TOLERANCE = math.radians(2.0)
_ARRIVAL_SPEED = math.radians(2.0)
_ARRIVAL_DWELL = 0.1
_FIRST_WAYPOINT = math.radians(1.9)
_SETTLE_TIMEOUT_S = 10.0
_START_GATE_S = 0.001
_HOLD_EFFORT_FRACTION = 0.4
_HOLD_DAMPING_S = 0.03
_RECORD_PREFIX = "ready-target/"


def _stop_bounds(rd: Any, joint: str) -> tuple[float, float] | None:
    spec = getattr(rd, "joints", {}).get(joint)
    lower, upper = getattr(spec, "lower", None), getattr(spec, "upper", None)
    if lower is None or upper is None or not all(map(math.isfinite, (lower, upper))):
        return None
    return float(lower), float(upper)


def _clearance(position: float, bounds: tuple[float, float]) -> float:
    lower, upper = bounds
    return min(position - lower, upper - position)


@dataclass(frozen=True)
class ReturnToReady(Recover):
    """Move the named READY group towards its declared joint-space pose."""

    speed_rad_s: float = math.radians(20.0)

    @classmethod
    def fits(cls, rd: Any, config: Any, parameters: Any = None) -> bool:
        from robot_msgs.manipulation import NamedPose

        try:
            pose = config.components.get("ready_to_pick")
            return (
                isinstance(pose, NamedPose)
                and pose.tool_pose is None
                and set(pose.joint_names) <= set(config.joints.names)
            )
        except (AttributeError, KeyError, TypeError):
            return False

    def __call__(
        self, rd: Any, config: Any, params: Any, start: JointState
    ) -> JointCommandSequence:
        from robot_msgs.control import JointCommand, JointCommandSequence
        from robot_msgs.control.joint_command import Elapsed, Reached, Settled
        from robot_msgs.control.primitives import Command, Condition, FailWhen, FollowEnded, Record, TrackingError
        from robot_msgs.trajectory import JointTrajectory

        if not self.fits(rd, config, params):
            raise ValueError("return to READY requires a joint-space ready_to_pick NamedPose")
        if not math.isfinite(self.speed_rad_s) or self.speed_rad_s <= 0.0:
            raise ValueError("return to READY speed must be finite and positive")
        ready = config["ready_to_pick"]
        joints = ready.joint_names
        initial = tuple(float(start.position_of(joint)) for joint in joints)
        target = tuple(float(angle) for angle in ready.positions)
        if not all(map(math.isfinite, initial)):
            raise ValueError("return to READY requires finite starting positions")

        for joint, here, there in zip(joints, initial, target, strict=True):
            bounds = _stop_bounds(rd, joint)
            if bounds is not None and (
                _clearance(here, bounds) < 0.0
                or _clearance(there, bounds) < _clearance(here, bounds)
            ):
                raise ValueError(f"{joint}: READY cannot preserve the starting stop clearance")

        # WHY lead by one donor-sized waypoint: a ramp whose first setpoint
        # equals the measured start supplies no position effort on its first tick.
        # An inward lead resists outward drift while the synchronized segment
        # stays inside each joint's starting clearance interval.
        travel = tuple(there - here for here, there in zip(initial, target, strict=True))
        first = tuple(
            here + math.copysign(min(abs(delta), _FIRST_WAYPOINT), delta)
            for here, delta in zip(initial, travel, strict=True)
        )
        specs = getattr(rd, "joints", {})
        speeds = tuple(
            min(self.speed_rad_s, getattr(specs.get(joint), "velocity", None) or self.speed_rad_s)
            for joint in joints
        )
        duration = max(_ARRIVAL_DWELL, max(
            abs(there - here) / speed
            for here, there, speed in zip(first, target, speeds, strict=True)
        ))
        rate = tuple((there - here) / duration for here, there in zip(first, target, strict=True))
        path = JointTrajectory(
            joint_names=joints, t=[0.0, duration], positions=[first, target], velocities=[rate, rate]
        )
        # WHY put the target in the record tag: READY belongs to the copy's
        # config and the verifier receives only the description and run.
        records = tuple(
            Record(joint=joint, tag=_RECORD_PREFIX + angle.hex())
            for joint, angle in zip(joints, target, strict=True)
        )
        steps = [
            Command(tuple(JointCommand.follow(joint, path) for joint in joints), name="return to READY"),
            # WHY gate on the first sensor reading: the plan's observed start may be stale.
            Condition(
                Elapsed(duration=_START_GATE_S),
                fail=(FailWhen(
                    TrackingError(joints=joints, max=_FIRST_WAYPOINT + _READY_TOLERANCE, dwell=0.0),
                    "starting state disagrees with the READY plan",
                ),),
                name="check the starting state",
            ),
        ]
        efforts = tuple(getattr(specs.get(joint), "effort", None) for joint in joints)
        if all(effort is not None and math.isfinite(effort) and effort > 0.0 for effort in efforts):
            # WHY stiffen only at the end: approach on board defaults. Size the
            # holding stiffness from the effort budget at the permitted sag and
            # scale damping with stiffness across differently sized joints.
            holds = []
            for joint, angle, speed, effort in zip(joints, target, speeds, efforts, strict=True):
                stiffness = effort * _HOLD_EFFORT_FRACTION / _READY_TOLERANCE
                holds.append(JointCommand.to(
                    joint, angle, speed=speed, max_effort=effort,
                    stiffness=stiffness, damping=_HOLD_DAMPING_S * stiffness,
                ))
            steps.extend((
                Condition(Elapsed(duration=duration), name="finish the READY approach"),
                Command(tuple(holds), name="hold READY"),
            ))
            arrival = (Reached(
                joints=joints, tolerance=_ARRIVAL_TOLERANCE,
                speed=_ARRIVAL_SPEED, dwell=_ARRIVAL_DWELL,
            ),)
        else:
            arrival = (
                FollowEnded(tolerance=_ARRIVAL_TOLERANCE),
                Settled(joints=joints, speed=_ARRIVAL_SPEED, dwell=_ARRIVAL_DWELL),
            )
        steps.append(Condition(
            arrival, timeout=duration + _SETTLE_TIMEOUT_S, record=records, name="verify READY",
        ))
        return JointCommandSequence(joint_names=joints, steps=steps, name="return to READY")


def at_ready(rd: Any, run: SequenceRun) -> ReadyResult:
    """Check the final measured positions and report sampled joint-stop clearance."""
    from robot_models.results import ReadyResult

    if run.result is None or len(run.states) < 2:
        return ReadyResult(detail="missing READY recording")
    if run.status != "done" or run.result.status != "done":
        return ReadyResult(detail=run.result.reason or f"READY run ended with {run.status}")

    targets = {}
    try:
        for tag, records in run.result.records.items():
            if tag.startswith(_RECORD_PREFIX):
                angle = float.fromhex(tag.removeprefix(_RECORD_PREFIX))
                for _, joint, channel, _ in records:
                    if channel == "position":
                        if joint in targets:
                            return ReadyResult(detail=f"multiple READY reference records for {joint}")
                        targets[joint] = angle
    except (ValueError, OverflowError):
        return ReadyResult(detail="invalid READY reference in the recording")
    if not targets:
        return ReadyResult(detail="the recording does not identify its READY target")

    errors, initial_clearance, minimum_clearance = {}, {}, {}
    for joint, angle in targets.items():
        try:
            positions = [float(state.position[state.name.index(joint)]) for state in run.states]
        except ValueError:
            return ReadyResult(detail=f"missing recorded positions for {joint}")
        if not math.isfinite(angle) or not all(map(math.isfinite, positions)):
            return ReadyResult(detail=f"non-finite READY evidence for {joint}")
        errors[joint] = positions[-1] - angle
        bounds = _stop_bounds(rd, joint)
        if bounds is not None:
            initial_clearance[joint] = _clearance(positions[0], bounds)
            minimum_clearance[joint] = min(_clearance(position, bounds) for position in positions)

    ok = (
        all(abs(error) <= _READY_TOLERANCE for error in errors.values())
        and all(margin >= initial_clearance[joint] >= 0.0 for joint, margin in minimum_clearance.items())
    )
    return ReadyResult(
        ok=ok,
        detail="READY verified" if ok else "READY position or stop clearance failed",
        joint_error_rad=errors,
        min_stop_clearance_rad=minimum_clearance,
        evidence={"initial_stop_clearance_rad": initial_clearance},
    )


__all__ = ["ReturnToReady", "at_ready"]
