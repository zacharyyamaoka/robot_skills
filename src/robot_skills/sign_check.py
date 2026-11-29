"""Identify a joint's board sign from a held torque and two settled images.

The description supplies joint limits, a survey of the physical angle at board
zero, tool FK, holding gravity effort, and the calibrated camera and tool mounts.
The copy supplies `sign_settle_pose` and `sign_probe_pose` in command coordinates.
Start at the admitted capture pose or on a cleared approach to it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import SignVerdict
    from robot_msgs.control import HwCommandSequence
    from robot_msgs.control.recording import Recording
    from robot_msgs.robot import RobotConfig


# Nudge speed and optical criteria from the donor j1_nudge.py at ec82801ea.
_NUDGE_SPEED_RAD_S = 0.005 * math.tau
_MIN_SHIFT_PX = 3.0
_MIN_DIRECTION_COSINE = math.cos(math.radians(30))
_MAGNITUDE_TOLERANCE = 0.30
# The donor's fullarm_stops.py settle settings at the same commit.
_SETTLE_SPEED_RAD_S = math.radians(0.5)
_SETTLE_DWELL_S = 1.0
_SETTLE_TIMEOUT_S = 20.0
# Holding-effort observability floors from the donor j1_sign_check.py at 063b2b810.
_MIN_PREDICTED_NM = 0.5
_MIN_MEASURED_NM = 0.1


def sign_check_sequence(rd: Any, config: RobotConfig, joint: str, camera: str) -> HwCommandSequence:
    """Hold and photograph the reference pose, then nudge one axis and photograph again."""
    from robot_msgs.control import (
        Capture, Command, Condition, Elapsed, HwCommandSequence, HwStep,
        JointCommand, JointCommandSequence, Settled,
    )
    from robot_msgs.manipulation import NamedPose

    names = tuple(config.joints.names)
    if joint != rd.sign_joint or joint not in names:
        raise ValueError(f"No sign survey for configured joint {joint!r}")
    if not camera:
        raise ValueError("Sign check needs an addressed camera")
    arm = "joints" if camera == "arm" else "arm"
    poses = [config.components.get(key) for key in ("sign_settle_pose", "sign_probe_pose")]
    if any(not isinstance(pose, NamedPose) or pose.kind != "joint" or set(pose.joint_names) != set(names)
           for pose in poses):
        raise ValueError("Sign check requires two joint-space poses covering the configured joints")
    settle, probe = (tuple(float(pose.position_of(name)) for name in names) for pose in poses)
    joint_index = names.index(joint)
    changed = [name for name, start, end in zip(names, settle, probe, strict=True) if start != end]
    if changed != [joint]:
        raise ValueError(f"The two poses must differ only at {joint!r}")

    limits = rd.joint_limits().select(names)
    if limits.max_effort is None:
        raise ValueError("Sign check needs a finite positive effort limit for every held joint")
    speeds, caps = [], []
    for index, axis in enumerate(names):
        low = -math.inf if limits.min_position is None else limits.min_position[index]
        high = math.inf if limits.max_position is None else limits.max_position[index]
        targets = (settle[index], probe[index])
        if not all(low <= target <= high for target in targets):
            raise ValueError(f"{axis!r} sign-check target lies outside joint travel")
        if axis == joint:
            origin = rd.sign_reference_pose.position_of(joint)
            if not all(low <= origin + sign * target <= high for sign in (-1, 1) for target in targets):
                raise ValueError(f"{axis!r} sign-check target exceeds travel under a possible physical sign")
        speed = min(_NUDGE_SPEED_RAD_S, limits.max_velocity[index]) if limits.max_velocity is not None else _NUDGE_SPEED_RAD_S
        cap = float(limits.max_effort[index])
        if not math.isfinite(cap) or cap <= 0 or speed <= 0:
            raise ValueError(f"{axis!r} sign check needs positive speed and finite effort bounds")
        speeds.append(float(speed))
        caps.append(cap)

    settled = Settled(joints=names, speed=_SETTLE_SPEED_RAD_S, dwell=_SETTLE_DWELL_S)
    travel_s = abs(probe[joint_index] - settle[joint_index]) / speeds[joint_index]

    def phase(name, targets, minimum_time_s=0.0):
        commands = tuple(JointCommand.to(axis, target, speed=speed, max_effort=cap)
                         for axis, target, speed, cap in zip(names, targets, speeds, caps, strict=True))
        # WHY also wait out the nudge ramp: very slow motion can satisfy a speed-only settle.
        until = (Elapsed(duration=minimum_time_s), settled) if minimum_time_s else (settled,)
        return JointCommandSequence(
            name=name, joint_names=names,
            steps=(Command(commands), Condition(until, timeout=minimum_time_s + _SETTLE_TIMEOUT_S)),
        )

    return HwCommandSequence({arm: "joints", camera: "camera"}, (
        HwStep(arm, phase("hold sign reference", settle)),
        HwStep(camera, Capture("before")),
        HwStep(arm, phase(f"nudge {joint}", probe, travel_s)),
        HwStep(camera, Capture("after")),
    ), name=f"{joint} sign check")


def identify_sign(rd: Any, recording: Recording) -> SignVerdict:
    """Report a sign only when load direction and observed optical motion agree."""
    from robot_models.results import SignVerdict
    from robot_msgs.fiducial import FiducialArray

    joint = rd.sign_joint
    evidence = {}
    if recording.status != "done":
        return SignVerdict(joint=joint, detail=recording.reason or "Sign check did not finish")

    try:
        before, after = (recording.captures[tag] for tag in ("before", "after"))
        names = tuple(rd.sign_reference_pose.joint_names)
        origin = float(rd.sign_reference_pose.position_of(joint))
        if not math.isfinite(origin):
            raise ValueError("Physical zero-angle survey is unavailable")
        for capture in (before, after):
            state = capture.joint_state
            if (not isinstance(capture.frame, FiducialArray) or state is None
                    or set(state.name) != set(names)
                    or not all(math.isfinite(value) for value in state.position)):
                raise ValueError("Sign check needs a frame and complete finite joint observations")
            if (capture.settle_residual is None or not 0 <= capture.settle_residual <= _SETTLE_SPEED_RAD_S
                    or not math.isfinite(capture.stamp) or capture.stamp != state.header.stamp
                    or capture.stamp != capture.frame.header.stamp):
                raise ValueError("Sign check needs settled camera and encoder observations at the same timestamp")
        if after.stamp <= before.stamp:
            raise ValueError("The after capture must follow the before capture")

        states = {
            sign: tuple(_physical_state(capture.joint_state, names, joint, origin, sign) for capture in (before, after))
            for sign in (1, -1)
        }
        torque_sign, torque_evidence = _holding_sign(rd, joint, before.joint_state, states)
        evidence.update(torque_evidence)
        camera_sign, camera_evidence = _visual_sign(rd, before, after, states)
        evidence.update(camera_evidence)
    except (KeyError, TypeError, ValueError) as error:
        return SignVerdict(joint=joint, detail=str(error), evidence=evidence)

    if torque_sign is None or camera_sign is None:
        return SignVerdict(joint=joint, detail="Holding torque or camera motion does not resolve the sign", evidence=evidence)
    if torque_sign != camera_sign:
        return SignVerdict(joint=joint, verdict="disagree",
                           detail="Holding torque and camera motion give opposite signs", evidence=evidence)
    return SignVerdict(joint=joint, ok=True, verdict="agree", sign=camera_sign,
                       detail="Holding torque and camera motion agree", evidence=evidence)


def _physical_state(state, names, joint, origin, sign):
    from robot_msgs.sensor import JointState

    angles = state.as_dict()
    angles[joint] = origin + sign * angles[joint]
    return JointState(name=names, position=[angles[axis] for axis in names], header=state.header)


def _holding_sign(rd, joint, before, states):
    if before.effort is None:
        return None, {"holding_effort": "missing"}
    measured = float(before.effort[before.index_of(joint)])
    predicted = {sign: float(rd.gravity_effort(poses[0])[joint]) for sign, poses in states.items()}
    if not all(math.isfinite(effort) for effort in (measured, *predicted.values())):
        return None, {"holding_effort": "non-finite"}
    evidence = {"measured_holding_effort_nm": measured,
                "predicted_holding_effort_nm": {f"{sign:+d}": effort for sign, effort in predicted.items()}}
    if abs(measured) < _MIN_MEASURED_NM or min(map(abs, predicted.values())) <= _MIN_PREDICTED_NM:
        return None, evidence
    # WHY predict both physical poses: a torque sign derived using the camera's
    # preferred pose would stop being an independent cross-check near a gravity zero.
    if predicted[1] * predicted[-1] <= 0:
        return None, evidence
    return 1 if measured * predicted[1] > 0 else -1, evidence


def _visual_sign(rd, before, after, states):
    import numpy as np

    optical_frame = rd.intrinsics.header.frame_id
    if not optical_frame or any(capture.frame.header.frame_id != optical_frame for capture in (before, after)):
        raise ValueError("Sign-check images do not match the calibrated optical frame")
    mounts = [mount for mount in rd.fiducials if mount.key in before.frame.keys and mount.key in after.frame.keys]
    if not mounts:
        return None, {"camera_motion": "no surveyed tool marker in both captures"}
    if len({mount.key for mount in mounts}) != len(mounts):
        raise ValueError("Sign check has duplicate surveyed tool markers")
    frames = (before.frame, after.frame)
    camera_from_base = rd.camera_pose.inverse()
    views = {sign: [camera_from_base @ rd.tool_pose(pose) for pose in poses] for sign, poses in states.items()}

    measured_shifts, predicted_shifts = [], {1: [], -1: []}
    for mount in mounts:
        if any(frame.keys.count(mount.key) != 1 for frame in frames):
            raise ValueError(f"Duplicate detection for surveyed marker {mount.key}")
        measured_before, measured_after = (
            frame.detection_of(mount.id, mount.dictionary).corners for frame in frames
        )
        measured_shifts.append(measured_after - measured_before)
        for sign, camera_poses in views.items():
            points = [mount.transformed(view, optical_frame).corners_in_parent() for view in camera_poses]
            if any(not np.isfinite(point).all() or np.any(point[:, 2] <= 0) for point in points):
                raise ValueError("The nominal tool marker projection is invalid")
            predicted_before, predicted_after = (rd.intrinsics.project(point) for point in points)
            predicted_shifts[sign].append(predicted_after - predicted_before)

    # WHY use displacements: common absolute registration error should not decide
    # which way the marker moved. Include all corners of each matched mount.
    measured = np.concatenate(measured_shifts)
    if not np.isfinite(measured).all():
        raise ValueError("The measured marker displacement is not finite")
    magnitude = float(np.linalg.norm(measured))
    rms_shift = magnitude / math.sqrt(len(measured))
    scores, directions, scales = {}, {}, {}
    for sign in (1, -1):
        expected = np.concatenate(predicted_shifts[sign])
        if not np.isfinite(expected).all():
            raise ValueError("The nominal marker displacement is not finite")
        scores[sign] = float(np.linalg.norm(measured - expected) / math.sqrt(len(measured)))
        expected_magnitude = float(np.linalg.norm(expected))
        if magnitude > 0 and expected_magnitude > 0:
            directions[sign] = float(np.sum(measured * expected) / (magnitude * expected_magnitude))
            scales[sign] = magnitude / expected_magnitude

    evidence = {"camera_shift_rms_px": rms_shift, "camera_error_rms_px": {f"{sign:+d}": error for sign, error in scores.items()}}
    if rms_shift < _MIN_SHIFT_PX or len(directions) != 2:
        return None, evidence
    winner = next((sign for sign in (1, -1)
                   if directions[sign] >= _MIN_DIRECTION_COSINE and directions[-sign] < 0
                   and abs(scales[sign] - 1) <= _MAGNITUDE_TOLERANCE), None)
    return winner, evidence


__all__ = ["sign_check_sequence", "identify_sign"]
