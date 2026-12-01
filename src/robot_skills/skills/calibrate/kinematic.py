"""Plan named calibration poses and estimate link translations from measured tag corners.

The description supplies joint limits, a nominal tool_pose(state, parameters),
the camera pose in the arm base, intrinsics for rectified captures, surveyed
tool-relative fiducial mounts, and the metre-valued link parameter names.
The config supplies joint NamedPoses in the kinematic_calibration group.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import KinematicCalibration
    from robot_msgs.control import HwCommandSequence, JointCommandSequence, Recording
    from robot_msgs.robot import RobotConfig


_CAMERA_ROUTE = "camera-tag"
_ENCODER_ROUTES = ("touch", "hard-stops")
_SLEW_RAD_S = 0.5  # UR5e calibration limit in the donor trajectory.
_SETTLE_RAD_S = 0.09
_SETTLE_DWELL_S = 0.20
_WAYPOINT_TOLERANCE_RAD = math.radians(2)
_WAYPOINT_TIMEOUT_S = 5.0
_LINK_SCALE_M = 0.001
_DIFFERENCE_STEP = 0.001  # 1 µm in the metre-valued link model.
# WHY check conditioning before promotion: an almost-parallel pair of link
# directions amplifies corner noise into large and opposing link corrections.
_MIN_OBSERVABILITY = 0.015


def kinematic_calibration_sequence(
    rd: Any, config: RobotConfig, routine: str,
) -> JointCommandSequence | HwCommandSequence:
    """Visit admitted waypoints in order, recording encoders or capturing a frame at each stop."""
    from robot_msgs.control import Capture, HwCommandSequence, HwStep, JointCommandSequence

    if routine not in (_CAMERA_ROUTE, *_ENCODER_ROUTES):
        raise ValueError(f"unknown kinematic calibration routine {routine!r}")
    joints, waypoints = _waypoints(config)
    limits = rd.joint_limits().select(joints)
    moves = []
    previous = None
    for waypoint, positions in waypoints:
        moves.append(_settled_move(rd, limits, waypoint, positions, routine, previous))
        previous = positions
    name = f"kinematic calibration: {routine}"
    if routine != _CAMERA_ROUTE:
        return JointCommandSequence(
            name=name, joint_names=joints, steps=tuple(primitive for move in moves for primitive in move),
        )
    steps = []
    for (waypoint, _), move in zip(waypoints, moves, strict=True):
        arm_leg = JointCommandSequence(name=f"settle at {waypoint}", joint_names=joints, steps=move)
        steps.extend((HwStep("arm", arm_leg), HwStep("camera", Capture(waypoint))))
    return HwCommandSequence(name=name, devices={"arm": "joints", "camera": "camera"}, steps=tuple(steps))


def _waypoints(config: RobotConfig):
    from robot_msgs.manipulation import NamedPose

    poses = [pose for pose in config.components.values()
             if isinstance(pose, NamedPose) and pose.group == "kinematic_calibration"]
    if not poses or len({pose.name for pose in poses}) != len(poses):
        raise ValueError("kinematic calibration needs uniquely named waypoints")

    def route_order(pose):
        prefix, _, index = pose.name.rpartition("_")
        return (0, int(index), pose.name) if prefix == "pose" and index.isdecimal() else (1, 0, pose.name)

    planned_names = set(poses[0].joint_names)
    joints = tuple(joint for joint in config.joints.names if joint in planned_names)
    if set(joints) != planned_names or any(set(pose.joint_names) != planned_names for pose in poses):
        raise ValueError("every calibration waypoint must specify the same configured joints")
    waypoints = tuple((pose.name, tuple(float(pose.position_of(joint)) for joint in joints))
                      for pose in sorted(poses, key=route_order))
    return joints, waypoints


def _settled_move(rd, limits, name, positions, routine, previous):
    from robot_msgs.control import Command, Condition, JointCommand, Reached, Record, Settled

    joints = limits.joint_names
    if limits.max_effort is None:
        raise ValueError("kinematic calibration requires nominal effort bounds")
    gravity_effort = getattr(rd, "gravity_effort", None)
    compensation = gravity_effort(positions) if callable(gravity_effort) else (0.0,) * len(joints)
    commands = []
    travel_s = 0.0
    for index, (joint, target, effort) in enumerate(zip(joints, positions, compensation, strict=True)):
        low = -math.inf if limits.min_position is None else limits.min_position[index]
        high = math.inf if limits.max_position is None else limits.max_position[index]
        if not low <= target <= high:
            raise ValueError(f"{name}: {joint} exceeds the nominal joint travel")
        nominal_speed = _SLEW_RAD_S if limits.max_velocity is None else limits.max_velocity[index]
        speed = min(_SLEW_RAD_S, float(nominal_speed))
        cap = float(limits.max_effort[index])
        if speed <= 0 or not math.isfinite(cap) or cap <= 0 or not math.isfinite(effort) or abs(effort) > cap:
            raise ValueError(f"{name}: {joint} needs positive speed and enough finite effort to hold")
        commands.append(JointCommand.to(joint, target, speed=speed, max_effort=cap, feedforward_effort=float(effort)))
        if previous is not None:
            travel_s = max(travel_s, abs(target - previous[index]) / speed)
    records = tuple(Record(joint, name) for joint in joints) if routine in _ENCODER_ROUTES else ()
    return (
        Command(tuple(commands), name=f"move to {name}"),
        Condition((
            Reached(joints=joints, tolerance=_WAYPOINT_TOLERANCE_RAD, speed=_SETTLE_RAD_S, dwell=_SETTLE_DWELL_S),
            Settled(joints=joints, speed=_SETTLE_RAD_S, dwell=_SETTLE_DWELL_S),
        ), timeout=travel_s + _WAYPOINT_TIMEOUT_S, record=records, name=f"settle at {name}"),
    )


def identify_kinematics(rd: Any, recording_or_runs: Any) -> KinematicCalibration:
    """Fit the nominal link corrections against a completed camera-tag recording."""
    from robot_models.results import KinematicCalibration
    from robot_msgs.control import Recording

    if not isinstance(recording_or_runs, Recording):
        return KinematicCalibration(detail="encoder waypoints alone lack surveyed contact or stop references")
    recording = recording_or_runs
    if recording.status != "done":
        return KinematicCalibration(routine=_CAMERA_ROUTE, detail=recording.reason or "calibration capture aborted")

    try:
        parameters, evidence = _fit_corners(rd, recording)
    except ValueError as error:
        return KinematicCalibration(routine=_CAMERA_ROUTE, detail=str(error))
    return KinematicCalibration(
        ok=True, routine=_CAMERA_ROUTE, parameters=parameters,
        detail="link translations fitted against measured corner pixels", evidence=evidence,
    )


def _fit_corners(rd, recording):
    import numpy as np
    from scipy.optimize import least_squares

    names = tuple(rd.parameter_names)
    if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("calibration needs unique nominal link parameter names")
    if np.any(rd.intrinsics.d):
        raise ValueError("kinematic calibration needs rectified tag corners")
    observations = _corner_observations(rd, recording)
    camera_from_base = rd.camera_pose.inverse()

    def reprojection(parameters):
        overlay = dict(zip(names, parameters * _LINK_SCALE_M, strict=True))
        errors = []
        for state, corners, pixels in observations:
            camera_from_tool = (camera_from_base @ rd.tool_pose(state, overlay)).to_matrix()
            optical_points = corners @ camera_from_tool[:3, :3].T + camera_from_tool[:3, 3]
            if not np.isfinite(optical_points).all() or np.any(optical_points[:, 2] <= 0.0):
                raise ValueError("surveyed fiducial point is outside the front of the camera")
            errors.append((rd.intrinsics.project(optical_points) - pixels).ravel())
        return np.concatenate(errors)

    zero = np.zeros(len(names), dtype=float)
    directions = np.eye(len(names)) * _DIFFERENCE_STEP

    def jacobian(parameters):
        return np.column_stack([
            (reprojection(parameters + step) - reprojection(parameters - step)) / (2 * _DIFFERENCE_STEP)
            for step in directions
        ])

    singular = np.linalg.svd(jacobian(zero), compute_uv=False)
    if len(singular) < len(names) or singular[0] <= 0.0 or singular[-1] / singular[0] < _MIN_OBSERVABILITY:
        raise ValueError("unobservable link directions in the captured pose set")
    # WHY fit the recorded corners directly: individual tag poses can trade off
    # depth and tilt under pixel noise. A shared link correction uses all views.
    fit = least_squares(reprojection, zero, jac=jacobian)
    if not fit.success:
        raise ValueError(f"kinematic fit did not converge: {fit.message}")
    evidence = {
        "captures": len(observations), "corners": int(fit.fun.size // 2),
        "corner_rms_px": float(np.sqrt(np.mean(np.sum(fit.fun.reshape(-1, 2)**2, axis=1)))),
        "weakest_to_strongest": float(singular[-1] / singular[0]),
    }
    return dict(zip(names, map(float, fit.x * _LINK_SCALE_M), strict=True)), evidence


def _corner_observations(rd, recording):
    import numpy as np
    from robot_msgs.fiducial import FiducialArray
    from robot_msgs.sensor import JointState

    mounts = {mount.key: mount.corners_in_parent() for mount in rd.fiducials}
    if not mounts or len(mounts) != len(rd.fiducials):
        raise ValueError("calibration needs unique surveyed tool mounts")
    if len({mount.frame_id for mount in rd.fiducials}) != 1:
        raise ValueError("surveyed mounts must share one tool frame")
    frame_id = rd.intrinsics.header.frame_id
    observations = []
    for tag, capture in recording.captures.items():
        frame, state = capture.frame, capture.joint_state
        if not isinstance(frame, FiducialArray) or not isinstance(state, JointState):
            raise ValueError(f"{tag}: missing a settled joint sample or tag frame")
        if (capture.settle_residual is None or not math.isfinite(capture.settle_residual)
                or not np.all(np.isfinite(state.position))):
            raise ValueError(f"{tag}: invalid settled joint evidence")
        if frame_id and frame.header.frame_id != frame_id:
            raise ValueError(f"{tag}: tag image does not match the surveyed camera frame")
        detected = {}
        for detection in frame.detections:
            if detection.key not in mounts:
                continue
            if detection.key in detected:
                raise ValueError(f"{tag}: duplicate tag identity {detection.key} in one frame")
            detected[detection.key] = detection.corners
        keys = sorted(detected)
        if keys:
            corners = np.concatenate([mounts[key] for key in keys])
            pixels = np.concatenate([detected[key] for key in keys])
            observations.append((state, corners, pixels))
    if len(observations) < 2:
        raise ValueError("unobservable link directions: fewer than two captures of surveyed tool mounts")
    return observations


__all__ = ["kinematic_calibration_sequence", "identify_kinematics"]
