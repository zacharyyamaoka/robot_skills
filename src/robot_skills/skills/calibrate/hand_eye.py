"""Settled overhead camera views and a pure base-from-camera pose estimate."""

from __future__ import annotations

import math
from typing import Any

MAX_HELD_OUT_RMS_PX = 0.5
MOVE_SPEED = 0.45  # rad/s (m/s on a prismatic axis), capped by the description
SETTLE_SPEED = 0.04
SETTLE_DWELL_S = 0.12
MIN_SETTLE_WINDOW_S = 0.8
SETTLE_TIMEOUT_S = 5.0


def move_speeds(limits: Any) -> tuple[list[float], tuple[float, ...]]:
    """Per joint: the move speed (MOVE_SPEED, capped by the limits) and the finite positive effort limit."""
    if limits.max_effort is None or not all(
        math.isfinite(effort) and effort > 0 for effort in limits.max_effort
    ):
        raise ValueError("hand-eye requires a finite positive effort limit for every driven joint")
    speeds = [MOVE_SPEED] * len(limits.joint_names)
    if limits.max_velocity is not None:
        speeds = [min(MOVE_SPEED, limit) for limit in limits.max_velocity]
    return speeds, tuple(limits.max_effort)


def settle_steps(tag: str, positions: dict, previous: dict | None, joints: tuple, speeds, efforts,
                 tolerance=None, camera: str | None = None) -> list:
    """One move to `positions`, held until the encoders read settled, then a capture tagged `tag` when `camera` is
    given: the step pair every hand-eye stop is made of. `tolerance`: (joint, tolerance) pairs for a Reached check."""
    from robot_msgs.control import (
        Capture, Command, Condition, Elapsed, HwStep, JointCommand, JointCommandSequence, Reached, Settled,
    )

    commands = tuple(
        JointCommand.to(joint, positions[joint], speed=speed, max_effort=effort)
        for joint, speed, effort in zip(joints, speeds, efforts, strict=True)
    )
    travel_s = 0.0 if previous is None else max(
        abs(positions[joint] - previous[joint]) / speed
        for joint, speed in zip(joints, speeds, strict=True)
    )
    settle_s = travel_s + MIN_SETTLE_WINDOW_S
    # WHY measure at rest from encoder FK: static load can keep the arm off its
    # commanded angles. Use a pose's reach tolerance when the deployment supplied one.
    predicates = [
        Elapsed(duration=settle_s),
        Settled(joints=joints, speed=SETTLE_SPEED, dwell=SETTLE_DWELL_S),
    ]
    if tolerance is not None:
        predicates.extend(
            Reached(joints=(joint,), tolerance=value, speed=SETTLE_SPEED, dwell=SETTLE_DWELL_S)
            for joint, value in tolerance
        )
    move = JointCommandSequence(
        name=f"Settle at {tag}", joint_names=joints, guard_policy="abort",
        steps=(
            Command(commands, name=tag),
            Condition(tuple(predicates), mode="all", timeout=travel_s + SETTLE_TIMEOUT_S, name=tag),
        ),
    )
    steps = [HwStep("arm", move)]
    if camera is not None:
        steps.append(HwStep(camera, Capture(tag)))
    return steps


def hand_eye_sequence(rd: Any, config: Any, camera: str) -> Any:
    """Visit configured joint-space `pose_N` targets and capture at rest after each move."""
    from robot_msgs.control import HwCommandSequence, check
    from robot_msgs.manipulation import NamedPose

    if camera == "arm":
        raise ValueError("the camera address must differ from the arm address")
    poses = sorted(
        (int(key.removeprefix("pose_")), key, value)
        for key, value in config.components.items()
        if key.startswith("pose_") and key.removeprefix("pose_").isdigit()
    )
    if len(poses) < 3:
        raise ValueError("hand-eye requires at least three configured pose_N stops")

    joints = config.joints.names
    limits = rd.joint_limits().select(joints)
    speeds, efforts = move_speeds(limits)

    steps = []
    previous = None
    for _, tag, pose in poses:
        if not isinstance(pose, NamedPose) or pose.tool_pose is not None or set(pose.joint_names) != set(joints):
            raise ValueError(f"hand-eye stop {tag!r} must be a joint NamedPose for the driven joints")
        positions = dict(zip(pose.joint_names, pose.positions, strict=True))
        tolerance = None if pose.tolerance is None else tuple(zip(pose.joint_names, pose.tolerance, strict=True))
        steps.extend(settle_steps(tag, positions, previous, joints, speeds, efforts, tolerance, camera=camera))
        previous = positions
    plan = HwCommandSequence({"arm": "joints", camera: "camera"}, tuple(steps), name="Overhead hand-eye")
    problems = check(plan, rd)
    if problems:
        raise ValueError(f"inadmissible hand-eye plan: {problems}")
    return plan


def identify_hand_eye(rd: Any, recording: Any) -> Any:
    """Fit a static camera from recorded corners and encoder FK, holding out each stop in turn.

    The description supplies rectified `intrinsics`, surveyed `fiducials` in the
    tool frame, `tool_pose(joint_state)` returning base-from-tool, and `base_frame`.
    """
    import cv2
    import numpy as np
    from robot_models.results import CameraPose
    from robot_msgs.fiducial import FiducialArray
    from robot_msgs.geometry import Pose, PoseStamped
    from robot_msgs.std import Header

    if recording.status != "done":
        return CameraPose(detail=f"capture sequence {recording.status}: {recording.reason}")

    intrinsics = rd.intrinsics
    mounts = {mount.key: mount.corners_in_parent() for mount in rd.fiducials}
    views = []
    for tag, capture in sorted(recording.captures.items()):
        frame = capture.frame
        if not isinstance(frame, FiducialArray) or capture.joint_state is None:
            return CameraPose(detail=f"{tag}: expected fiducial corners and measured joint state")
        if frame.header.frame_id != intrinsics.header.frame_id:
            return CameraPose(detail=f"{tag}: capture and intrinsics name different camera frames")
        if not math.isfinite(capture.stamp):
            return CameraPose(detail=f"{tag}: capture time is not finite")
        detections = [detection for detection in frame.detections if detection.key in mounts]
        if not detections:
            continue
        tool_corners = np.vstack([mounts[detection.key] for detection in detections])
        points = rd.tool_pose(capture.joint_state).transform_point(tool_corners)
        pixels = np.vstack([detection.corners for detection in detections])
        views.append((tag, capture.stamp, points, pixels))

    evidence = {"stops": len(views), "corners": sum(len(view[2]) for view in views)}
    if len(views) < 3:
        return CameraPose(detail="hand-eye requires known corners at three or more stops", evidence=evidence)

    # WHY hold out entire stops: splitting corners from the same image leaks its
    # encoder and mount errors into both fit and grade (overhead hand-eye study, Nov. 13).
    held_out = {}
    squared_error = 0.0
    try:
        for index, (tag, _, points, pixels) in enumerate(views):
            rotation, translation = _fit_camera(views[:index] + views[index + 1 :], intrinsics.k)
            _require_positive_depth(points, rotation, translation)
            projected, _ = cv2.projectPoints(points, rotation, translation, intrinsics.k, None)
            error = float(np.sum(np.square(projected.reshape(-1, 2) - pixels)))
            held_out[tag] = math.sqrt(error / len(points))
            squared_error += error
        rotation, translation = _fit_camera(views, intrinsics.k)
    except (cv2.error, ValueError) as error:
        return CameraPose(detail=f"could not fit camera pose: {error}", evidence=evidence)

    rms = math.sqrt(squared_error / evidence["corners"])
    if not math.isfinite(rms):
        return CameraPose(detail="non-finite held-out reprojection error", evidence=evidence)
    camera_from_base = np.eye(4)
    camera_from_base[:3, :3] = cv2.Rodrigues(rotation)[0]
    camera_from_base[:3, 3] = translation.ravel()
    pose = PoseStamped(
        pose=Pose.from_matrix(camera_from_base).inverse(),
        header=Header(stamp=max(view[1] for view in views), frame_id=rd.base_frame),
    )
    evidence["held_out_by_stop_px"] = held_out
    accepted = rms <= MAX_HELD_OUT_RMS_PX
    return CameraPose(
        ok=accepted, pose=pose, held_out_rms_px=rms, evidence=evidence,
        detail=f"held-out reprojection {'within' if accepted else 'exceeds'} {MAX_HELD_OUT_RMS_PX:g} px",
    )


def _fit_camera(views, camera_matrix):
    """Fit known base-frame 3-D points to observed camera pixels (PnP then pixel refinement)."""
    import cv2
    import numpy as np

    points = np.vstack([view[2] for view in views])
    pixels = np.vstack([view[3] for view in views])
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("fiducial points do not span a plane")
    found, rotation, translation = cv2.solvePnP(points, pixels, camera_matrix, None, flags=cv2.SOLVEPNP_SQPNP)
    if not found:
        raise ValueError("PnP found no pose for the measured corners")
    rotation, translation = cv2.solvePnPRefineLM(points, pixels, camera_matrix, None, rotation, translation)
    _require_positive_depth(points, rotation, translation)
    return rotation, translation


def _require_positive_depth(points, rotation, translation):
    import cv2
    import numpy as np

    depth = points @ cv2.Rodrigues(rotation)[0][2] + translation.ravel()[2]
    if not np.all(np.isfinite(depth) & (depth > 0.0)):
        raise ValueError("PnP placed measured corners behind the camera")
