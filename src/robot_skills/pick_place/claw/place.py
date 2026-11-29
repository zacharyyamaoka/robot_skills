"""Admit one solved placement target and check release on a joint-driven claw."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import ReleaseResult
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.manipulation import GraspPose, NamedPose
    from robot_msgs.robot import RobotConfig


_OPEN_BAND_RAD = tuple(map(math.radians, (-16.0, -9.0)))
_OPEN_CLEARANCE_M = 0.010
_OPEN_CLOSING_EFFORT_NM = 0.15
_PROBE_CAP_NM = 0.08
_PROBE_CONTACT_NM = _PROBE_CAP_NM / 2
_JAW_TOLERANCE_RAD = 0.006
_OPEN = "release:opened"
_PROBE = "release:probe"
_REOPEN = "release:reopened"


def choose_spot(
    rd: Any, config: RobotConfig, grasp: GraspPose, spots: Iterable[NamedPose],
) -> NamedPose:
    """Return the first admissible solved target, preserving the caller's order."""
    failures = []
    for spot in spots:
        try:
            _plan_steps(rd, config, grasp, spot)
        except ValueError as error:
            failures.append(str(error))
        else:
            return spot
    detail = "; ".join(failures) or "no placement targets offered"
    raise ValueError(f"no admissible place spot: {detail}")


def place_sequence(rd: Any, config: RobotConfig, grasp: GraspPose, spot: NamedPose) -> JointCommandSequence:
    """Plan one placement without fallback, on arm, claw, or a combined copy.

    A joint-space NamedPose supplies a caller-admitted place target. The caller
    has the initial pose and scene, and owns carry-path clearance and admission.
    The claw geometry comes from the copy's calibrated stops, pads, and reach.
    A probe fault needs the caller's recovery. Incomplete runs prove no release.
    """
    from robot_msgs.control import JointCommandSequence

    steps = _plan_steps(rd, config, grasp, spot)
    return JointCommandSequence(name="place and release", joint_names=config.joints.names, steps=steps)


def _plan_steps(rd, config, grasp, spot):
    from robot_msgs.manipulation import NamedPose

    if not isinstance(spot, NamedPose) or spot.kind != "joint":
        raise ValueError("place requires a solved joint-space NamedPose")
    names = tuple(config.joints.names)
    targets = {name: spot.position_of(name) for name in spot.joint_names}
    unknown = targets.keys() - set(names)
    if unknown:
        raise ValueError(f"{spot.name}: joints outside the configured copy: {sorted(unknown)}")

    claw = getattr(rd, "claw_joint", None)
    if claw is None:
        claw = next((name for name in ("claw", "revolute_5") if name in names), None)
    if claw is None and spot.group == "claw" and len(spot.joint_names) == 1:
        claw = spot.joint_names[0]
    arm = tuple(name for name in names if name != claw)
    arm_targets = {name: targets[name] for name in arm if name in targets}
    if arm_targets and arm_targets.keys() != set(arm):
        raise ValueError(f"{spot.name}: the arm placement must name all configured arm joints")

    steps = _arm_steps(rd, config, spot, arm_targets) if arm_targets else ()
    if claw in targets or (arm_targets and claw in names):
        steps += _claw_steps(rd, config, claw, grasp, targets.get(claw))
    return steps


def _arm_steps(rd, config, spot, targets):
    from robot_msgs.control import JointCommand
    from robot_msgs.control.primitives import Command, Condition, Reached

    j1 = getattr(rd, "place_j1_joint", None)
    if j1 is None and getattr(rd, "name", "").startswith("bam_fb"):
        j1 = "revolute_3"
    if j1 is not None and j1 not in targets:
        raise ValueError(f"{spot.name}: place target lacks the declared J1 joint {j1!r}")
    if j1 is not None and not _OPEN_BAND_RAD[0] <= targets[j1] <= _OPEN_BAND_RAD[1]:
        raise ValueError(f"{spot.name}: J1 is outside the proven opening band of -16° to -9°")

    gravity = getattr(rd, "gravity_effort", None)
    efforts = gravity(targets) if callable(gravity) else {}
    commands = []
    for name, target in targets.items():
        speed, cap = _command_bounds(rd, config, name, target, 0.12)
        effort = float(efforts.get(name, 0.0))
        if not math.isfinite(effort) or abs(effort) >= cap:
            raise ValueError(f"{name}: placement gravity effort leaves no tracking headroom")
        commands.append(JointCommand.to(name, target, speed=speed, max_effort=cap, feedforward_effort=effort))

    # WHY verify the endpoint before opening: a valid planned target does not
    # establish that the loaded arm actually reached it.
    tolerance = 0.022
    if j1 is not None:
        tolerance = min(tolerance, targets[j1] - _OPEN_BAND_RAD[0], _OPEN_BAND_RAD[1] - targets[j1])
    if tolerance <= 0:
        raise ValueError(f"{spot.name}: J1 has no tracking margin inside the opening band")
    return (
        Command(tuple(commands), name="move to place"),
        Condition((Reached(joints=tuple(targets), tolerance=tolerance, speed=0.035, dwell=0.10),),
                  name="verify place before opening"),
    )


def _jaw_geometry(rd):
    calibration = getattr(rd, "claw_calibration", None)
    values = (
        getattr(calibration, "closed_stop_rad", None), getattr(calibration, "open_stop_rad", None),
        getattr(calibration, "pad_mm", None), getattr(rd, "jaw_reach_m", None),
    )
    if not getattr(calibration, "ok", False) or None in values:
        raise ValueError("release requires measured claw stops, pads, and jaw reach")
    closed, opened, pad_mm, reach = map(float, values)
    pads = 0.002 * pad_mm
    if not all(map(math.isfinite, (closed, opened, pads, reach))) or not (
        0 < opened - closed <= math.pi / 2 and 0 <= pads < reach * math.sin(opened - closed)
    ):
        raise ValueError("claw calibration has no monotonic usable opening")
    return closed, opened, pads, reach


def _claw_steps(rd, config, joint, grasp, angle):
    from robot_msgs.control import JointCommand
    from robot_msgs.control.primitives import Command, Condition, EffortStall, Reached, Record

    closed, opened, pads, reach = _jaw_geometry(rd)
    width = float(grasp.width)
    clear_gap = width + _OPEN_CLEARANCE_M
    if not math.isfinite(width) or width <= 0 or clear_gap + pads >= reach:
        raise ValueError("release requires a positive item width with room for opening clearance")
    clear_angle = closed + math.asin((clear_gap + pads) / reach)
    if angle is None:
        angle = clear_angle + 2 * _JAW_TOLERANCE_RAD
    if not clear_angle + _JAW_TOLERANCE_RAD <= angle <= opened:
        raise ValueError("release target has insufficient opening clearance in the calibrated span")

    # WHY re-touch below the expected width: jaws can open wide while an item
    # stays in their closing path. Stop short of pad-to-pad closure, limit the
    # touch effort, and require the jaw to reopen before accepting the check.
    probe = closed + math.asin((width / 2 + pads) / reach)
    open_speed, open_cap = _command_bounds(rd, config, joint, angle, 0.70, 0.24)
    probe_speed, probe_cap = _command_bounds(rd, config, joint, probe, 0.50, _PROBE_CAP_NM)
    if probe_cap <= _PROBE_CONTACT_NM:
        raise ValueError("claw effort limit cannot support a release contact check")
    opening = JointCommand.to(joint, angle, speed=open_speed, max_effort=open_cap)
    closing = JointCommand.to(joint, probe, speed=probe_speed, max_effort=probe_cap)
    reached = Reached(joints=(joint,), tolerance=_JAW_TOLERANCE_RAD, speed=0.025, dwell=0.08)
    stalled = EffortStall(joint=joint, effort=_PROBE_CONTACT_NM, speed=0.025, dwell=0.08)

    def reading(tag):
        return (Record(joint, tag + ":angle"), Record(joint, tag + ":effort", channel="effort"))

    return (
        Command((opening,), name="open to release"),
        Condition((reached,), record=reading(_OPEN), name="verify release opening"),
        Command((closing,), name="probe released item clearance"),
        Condition((reached, stalled), mode="any", record=reading(_PROBE), name="measure release clearance"),
        Command((opening,), name="reopen after release check"),
        Condition((reached,), record=reading(_REOPEN), name="verify final release opening"),
    )


def _command_bounds(rd, config, name, position, speed, cap=math.inf):
    joint = rd.joints.get(name)
    lower = getattr(joint, "lower", -math.inf)
    upper = getattr(joint, "upper", math.inf)
    speed = min(speed, getattr(joint, "velocity", math.inf))
    cap = min(cap, getattr(joint, "effort", math.inf))
    limits = config.components.get("limits")
    if limits is not None:
        axis = limits.select((name,))
        if axis.min_position is not None:
            lower = max(lower, float(axis.min_position[0]))
        if axis.max_position is not None:
            upper = min(upper, float(axis.max_position[0]))
        if axis.max_velocity is not None:
            speed = min(speed, float(axis.max_velocity[0]))
        if axis.max_effort is not None:
            cap = min(cap, float(axis.max_effort[0]))
    if not lower <= position <= upper:
        raise ValueError(f"{name}: place target is outside its joint limits")
    if not all(math.isfinite(value) and value > 0 for value in (speed, cap)):
        raise ValueError(f"{name}: place requires finite positive speed and effort bounds")
    return speed, cap


def identify_release(rd: Any, run: SequenceRun) -> ReleaseResult:
    """Identify clearance from measured jaw records of a completed opening and probe."""
    from robot_models.results import ReleaseResult

    result = run.result
    if run.status != "done" or result is None or result.status != "done":
        return ReleaseResult(detail=getattr(result, "reason", "") or "release did not finish")
    try:
        closed, opened, pads, reach = _jaw_geometry(rd)
    except ValueError as error:
        return ReleaseResult(detail=str(error))

    def read(tag):
        angle = result.records.get(tag + ":angle", ())
        effort = result.records.get(tag + ":effort", ())
        if len(angle) != 1 or len(effort) != 1:
            return None
        stamp, joint, channel, position = angle[0]
        if angle[0][:2] != effort[0][:2] or channel != "position" or effort[0][2] != "effort":
            return None
        torque = effort[0][3]
        if not all(map(math.isfinite, (stamp, position, torque))):
            return None
        if not closed - _JAW_TOLERANCE_RAD <= position <= opened + _JAW_TOLERANCE_RAD:
            return None
        return stamp, joint, position, torque

    first, probe, final = (read(tag) for tag in (_OPEN, _PROBE, _REOPEN))
    if first is None or probe is None or final is None:
        return ReleaseResult(detail="release lacks measured opening, clearance touch, or reopening")
    if not first[1] == probe[1] == final[1] or not first[0] < probe[0] < final[0]:
        return ReleaseResult(detail="release readings disagree on joint or acquisition order")
    if (abs(first[2] - final[2]) > 2 * _JAW_TOLERANCE_RAD
            or probe[2] >= min(first[2], final[2]) - _JAW_TOLERANCE_RAD):
        return ReleaseResult(detail="release records do not show a clearance touch followed by reopening")

    def gap_mm(record):
        return 1000 * max(0.0, reach * math.sin(record[2] - closed) - pads)

    evidence = {"claw_joint": probe[1], "initial_open_gap_mm": gap_mm(first), "probe_gap_mm": gap_mm(probe),
                "probe_effort_nm": probe[3], "final_gap_mm": gap_mm(final),
                "final_effort_nm": final[3]}
    clear = probe[3] > -_PROBE_CONTACT_NM and min(first[3], final[3]) >= -_OPEN_CLOSING_EFFORT_NM
    return ReleaseResult(ok=clear, claw_empty=clear, evidence=evidence,
                         detail="claw clearance verified" if clear else "claw still contacted an obstruction")


__all__ = ["choose_spot", "identify_release", "place_sequence"]
