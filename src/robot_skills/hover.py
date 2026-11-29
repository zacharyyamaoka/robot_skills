"""Plan one hover capture, score its geometry and optionally aim a lifting J2."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import DetentMap, HoverResult
    from robot_msgs.control import HwCommandSequence, JointCommandSequence
    from robot_msgs.control.recording import Recording
    from robot_msgs.robot import RobotConfig
    from robot_msgs.vision import Sighting


_CAPTURE_PREFIX = "hover:"
_MOVE_SPEED = 0.09
_HOVER_HOLD_S = 1.2
_SETTLE_SPEED = 0.025
_SETTLE_DWELL_S = 0.20
_BAM_EFFORT_NM = {
    "revolute_3": 9.0, "revolute_6": 9.0, "revolute_7": 9.0,
    "revolute_11": 0.8, "revolute_14": 0.8, "revolute_17": 0.8,
}
# The donor's 9472ffca3 detent mode scales its at-target resistance into aim.
_AIM_AT_PEAK = math.radians(0.62)
_MIN_RISE = math.radians(1.0)


def hover_sequence(rd: Any, config: RobotConfig, sighting: Sighting, camera: str) -> HwCommandSequence:
    """Approach the first ranked observation in a copy's base frame, settle, and capture.

    The copy supplies the surveyed belt plane, hover clearance and orientation,
    Cartesian gate tolerances, pure IK and measured-joint FK. An optional
    gravity model returns feed-forward efforts. The caller owns the initial
    reference, swept clearance and sighting age.
    """
    import numpy as np

    from robot_msgs.control import (
        Capture, Command, Condition, Elapsed, HwCommandSequence, HwStep, JointCommand, JointCommandSequence,
        Reached, Settled, check,
    )
    from robot_msgs.geometry import Point, Pose

    arm = getattr(rd, "arm_address", "arm")
    if not isinstance(camera, str) or not camera.strip() or camera == arm:
        raise ValueError("hover needs distinct arm and camera addresses")
    if sighting.base_frame != rd.base_frame or not sighting.items:
        raise ValueError("hover needs a sighted item in the copy's base frame")
    target = sighting.items[0]
    center = np.asarray(target.get("centre_arm_base_m"), dtype=float)
    marker_id, dictionary = target.get("fiducial_id"), target.get("fiducial_dictionary")
    clearance = float(rd.hover_clearance_m)
    if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("hover needs a finite item centre and positive clearance")
    if type(marker_id) is not int or marker_id < 0 or not isinstance(dictionary, str) or not dictionary.strip():
        raise ValueError("hover needs the sighted item's fiducial dictionary and ID")

    normal = rd.belt_plane.normal.as_array()
    pose = Pose(position=Point.from_array(center + clearance * normal), orientation=rd.hover_orientation)
    axes = tuple(config.joints.names)
    limits = rd.joint_limits().select(axes)
    positions = rd.solve_ik(pose)
    gravity_effort = getattr(rd, "gravity_effort", None)
    efforts = gravity_effort(positions) if gravity_effort is not None else {}
    commands = []
    for index, joint in enumerate(axes):
        upper_speed = math.inf if limits.max_velocity is None else float(limits.max_velocity[index])
        upper_effort = math.inf if limits.max_effort is None else float(limits.max_effort[index])
        effort_cap = min(upper_effort, _BAM_EFFORT_NM.get(joint, math.inf))
        effort = float(efforts.get(joint, 0.0))
        if not math.isfinite(effort_cap) or not abs(effort) <= effort_cap:
            raise ValueError(f"{joint}: hover needs a finite drive cap admitting its gravity effort")
        commands.append(JointCommand.to(
            joint, positions[joint], speed=min(_MOVE_SPEED, upper_speed), max_effort=effort_cap,
            feedforward_effort=effort, stiffness=80.0, damping=2.0,
        ))

    # WHY wait for target arrival as well as stillness: a joint stuck during
    # a slow ramp can be stationary before it gets anywhere near the hover.
    settled = Condition((
        Elapsed(duration=_HOVER_HOLD_S),
        Reached(joints=axes, tolerance=math.radians(2.0), speed=_SETTLE_SPEED, dwell=_SETTLE_DWELL_S),
        Settled(joints=axes, speed=_SETTLE_SPEED, dwell=_SETTLE_DWELL_S),
    ), name="reach and settle hover")
    joints = JointCommandSequence(joint_names=axes, steps=(Command(tuple(commands), name="approach hover"), settled))
    # WHY retain this public context in the capture tag: Recording owns the
    # synchronized observation but carries neither the input sighting nor the plan.
    tag = _CAPTURE_PREFIX + json.dumps((sighting.base_frame, center.tolist(), clearance, dictionary, marker_id),
                                       separators=(",", ":"), allow_nan=False)
    plan = HwCommandSequence(devices={arm: "joints", camera: "camera"}, name="hover probe",
                             steps=(HwStep(arm, joints), HwStep(camera, Capture(tag))))
    problems = check(plan, limits)
    if problems:
        raise ValueError("; ".join(detail for _, detail in problems))
    return plan


def identify_hover(rd: Any, recording: Recording) -> HoverResult:
    """Judge the original target using encoder FK at exposure and the intended tag."""
    import numpy as np

    from robot_models.results import HoverResult
    from robot_msgs.fiducial import FiducialArray

    gates = dict.fromkeys(("LATERAL", "VERTICAL", "SEEN"), False)
    captures = [(tag, data) for tag, data in recording.captures.items() if tag.startswith(_CAPTURE_PREFIX)]
    if recording.status != "done" or not captures:
        return HoverResult(detail=recording.reason or "no completed hover capture", gates=gates)

    tag, capture = captures[-1]
    try:
        frame, center, clearance, dictionary, marker_id = json.loads(tag.removeprefix(_CAPTURE_PREFIX))
        center = np.asarray(center, dtype=float)
        if frame != rd.base_frame or center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("invalid hover target frame or geometry")
        if (not math.isfinite(clearance) or clearance <= 0 or type(marker_id) is not int or marker_id < 0
                or not isinstance(dictionary, str) or not dictionary.strip()):
            raise ValueError("invalid hover clearance or fiducial")
        state = capture.joint_state
        residual = capture.settle_residual
        if (state is None or not math.isfinite(capture.stamp) or capture.stamp != state.header.stamp
                or residual is None or not math.isfinite(residual)):
            raise ValueError("no settled encoder sample synchronized with the hover capture")
        delta = rd.tool_pose(state).position.as_array() - center
        if not np.isfinite(delta).all():
            raise ValueError("hover encoder geometry is non-finite")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return HoverResult(detail=str(error), gates=gates)

    normal = rd.belt_plane.normal.as_array()
    height = float(delta @ normal)
    lateral = float(np.linalg.norm(delta - height * normal))
    vertical = height - clearance
    gates["LATERAL"] = lateral <= rd.lateral_limit_m
    gates["VERTICAL"] = abs(vertical) <= rd.vertical_limit_m
    gates["SEEN"] = isinstance(capture.frame, FiducialArray) and (dictionary, marker_id) in capture.frame.keys
    failed = [name for name, met in gates.items() if not met]
    return HoverResult(ok=not failed, gates=gates, lateral_error_m=lateral, vertical_error_m=vertical,
                       detail="hover gates met" if not failed else f"hover gates unmet: {', '.join(failed)}")


def aim_j2_detent(
    rd: Any, plan: HwCommandSequence | JointCommandSequence, detents: DetentMap,
) -> HwCommandSequence | JointCommandSequence:
    """Offset the final lifting J2 target of a hover approach with a declared start.

    A previous explicit J2 position establishes the approach direction. Keep
    other commands, capture context and later descent steps byte-identical.
    """
    from robot_msgs.control import Capture, JointCommandSequence

    joint = getattr(rd, "j2_joint", None)
    cycles, phase, amplitude = detents.cycles_per_rev, detents.phase_rad, detents.amplitude_nm
    if (not detents.ok or joint is None or joint != detents.joint or not cycles or cycles <= 0
            or phase is None or not math.isfinite(phase) or amplitude is None or not math.isfinite(amplitude)
            or amplitude <= 0):
        return plan

    joint_limits = getattr(rd, "joint_limits", None)
    limits = joint_limits().select((joint,)) if callable(joint_limits) else None
    upper = math.inf if limits is None or limits.max_position is None else float(limits.max_position[0])

    if isinstance(plan, JointCommandSequence):
        edited, _ = _aim_lane(plan, joint, None, cycles, phase, upper, apply=True)
        return edited

    address = getattr(rd, "arm_address", "arm")
    steps = list(plan.steps)
    previous = None
    changed = False
    for index, step in enumerate(plan.steps):
        if step.address != address or plan.devices.get(step.address) != "joints":
            continue
        if not isinstance(step.message, JointCommandSequence):
            continue
        successor = plan.steps[index + 1] if index + 1 < len(plan.steps) else None
        capture = successor.message if successor is not None else None
        hovering = isinstance(capture, Capture) and (capture.tag == "hover" or capture.tag.startswith(_CAPTURE_PREFIX))
        edited, previous = _aim_lane(step.message, joint, previous, cycles, phase, upper, apply=hovering)
        if edited is not step.message:
            steps[index] = step.replace(message=edited)
            changed = True
    return plan.replace(steps=tuple(steps)) if changed else plan


def _aim_lane(lane, joint, previous, cycles, phase, upper, *, apply):
    from robot_msgs.control import Command, JointCommandStep
    from robot_msgs.control.joint_command import ALL_JOINTS

    approach = None
    for step_index, step in enumerate(lane.steps):
        if not isinstance(step, (Command, JointCommandStep)):
            continue
        for command_index, command in enumerate(step.commands):
            if command.joint not in (joint, ALL_JOINTS):
                continue
            target = command.position if command.mode == "position" else None
            approach = (step_index, command_index, previous, target)
            previous = target
        if isinstance(step, JointCommandStep) and (
            joint in step.define_position or all(command.joint != joint for command in step.commands)
        ):
            previous = None
            approach = None
    if not apply or approach is None:
        return lane, previous
    step_index, command_index, start, target = approach
    if start is None or target is None or target - start < _MIN_RISE:
        return lane, previous

    # WHY measure the resistance at the original target: the donor's look-back
    # window over-aimed past peaks. The model's amplitude divides out at peak.
    new_target = min(upper, target + _AIM_AT_PEAK * max(0.0, math.cos((target - phase) * cycles)))
    if new_target <= target:
        return lane, previous
    steps = list(lane.steps)
    commands = list(steps[step_index].commands)
    commands[command_index] = commands[command_index].replace(position=new_target)
    steps[step_index] = steps[step_index].replace(commands=tuple(commands))
    return lane.replace(steps=tuple(steps)), previous


__all__ = ["hover_sequence", "identify_hover", "aim_j2_detent"]
