"""Plan an ArUco survey and fit encoder zeros and sticker mounts from its captures.

The description supplies a known base-from-camera Pose, calibrated intrinsics,
nominal fiducial mounts, and the keys of independently surveyed mounts. Supply
pure `link_pose(frame_id, state)` returning base-from-link for multi-link mounts,
or `tool_pose(state)` when all mounts share the surveyed tool frame.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import AsBuilt
    from robot_msgs.control import HwCommandSequence, Recording
    from robot_msgs.robot import RobotConfig


# Clock and speed of the device-free C3 stationary sweep. Position, effort,
# and any lower speed limit still come from the saved robot copy.
_SWEEP_SPEED_RAD_S = 0.4
_SETTLE_ALLOWANCE_S = 0.75
_SETTLE_TIMEOUT_S = 4.0
_SETTLE_SPEED_RAD_S = 0.025
_SETTLE_DWELL_S = 0.10
_ROBUST_PIXELS = 1.0  # Soft-L1 scale used by the stock ArUco bundle fit.


def _pose_order(item: tuple[str, Any]) -> tuple[bool, int, str]:
    tag, _ = item
    prefix, _, suffix = tag.rpartition("_")
    if prefix == "pose" and suffix.isdecimal():
        return False, int(suffix), tag
    return True, 0, tag


def aruco_check_sequence(rd: Any, config: RobotConfig, camera: str) -> HwCommandSequence:
    """Move through saved `as_built` joint poses and capture after each real settle.

    The caller supplies clearance for the saved sweep and starts near its first
    pose. The planner uses nominal gravity effort when the description has it.
    """
    from robot_msgs.control import (
        Capture, Command, Condition, Elapsed, HwCommandSequence, HwStep,
        JointCommand, JointCommandSequence, Settled, check,
    )
    from robot_msgs.manipulation import NamedPose

    if not isinstance(camera, str) or not camera.strip() or camera == "arm":
        raise ValueError("the as-built survey needs a camera address distinct from 'arm'")
    names = config.joints.names
    limits = rd.joint_limits().select(names)
    caps = limits.max_effort
    if not names or caps is None or any(not math.isfinite(cap) or cap <= 0 for cap in caps):
        raise ValueError("the as-built survey requires positive, finite joint effort limits")
    speeds = tuple(
        min(_SWEEP_SPEED_RAD_S, limit) for limit in
        (limits.max_velocity if limits.max_velocity is not None else (_SWEEP_SPEED_RAD_S,) * len(names))
    )
    if any(speed <= 0 or not math.isfinite(speed) for speed in speeds):
        raise ValueError("the as-built survey requires positive joint speed limits")
    poses = sorted(
        ((tag, pose) for tag, pose in config.components.items()
         if isinstance(pose, NamedPose) and pose.group == "as_built"),
        key=_pose_order,
    )
    if not poses:
        raise ValueError("the as-built survey needs saved joint poses in the as_built group")

    gravity = getattr(rd, "gravity_effort", None)
    steps = []
    previous = None
    for tag, pose in poses:
        if pose.kind != "joint" or set(pose.joint_names) != set(names):
            raise ValueError(f"{tag!r} must be a joint pose for the configured arm")
        positions = {name: pose.position_of(name) for name in names}
        efforts = gravity(positions) if callable(gravity) else dict.fromkeys(names, 0.0)
        travel = 0.0 if previous is None else max(
            abs(positions[name] - previous[name]) / speed for name, speed in zip(names, speeds, strict=True)
        )
        commands = []
        for name, speed, cap in zip(names, speeds, caps, strict=True):
            effort = float(efforts[name])
            if not math.isfinite(effort) or abs(effort) > cap:
                raise ValueError(f"{tag!r}: nominal gravity for {name!r} exceeds its effort limit")
            commands.append(JointCommand.to(
                name, positions[name], speed=speed, max_effort=float(cap), feedforward_effort=effort,
            ))
        # WHY require both: a still encoder during the ramp is not permission
        # to expose, and the passage of time alone cannot confirm a settled arm.
        settle = Condition(
            (Elapsed(duration=travel + _SETTLE_ALLOWANCE_S),
             Settled(joints=names, speed=_SETTLE_SPEED_RAD_S, dwell=_SETTLE_DWELL_S)),
            mode="all", timeout=travel + _SETTLE_TIMEOUT_S, name=f"settle at {tag}",
        )
        move = JointCommandSequence(
            name=tag, joint_names=names, steps=(Command(tuple(commands)), settle),
        )
        steps.extend((HwStep("arm", move), HwStep(camera, Capture(tag))))
        previous = positions
    plan = HwCommandSequence({"arm": "joints", camera: "camera"}, tuple(steps), name="ArUco as-built survey")
    problems = check(plan, rd)
    if problems:
        raise ValueError(f"as-built survey plan refused: {problems[0][1]}")
    return plan


def _capture_views(recording, names, mounts, optical_frame):
    import numpy as np

    from robot_msgs.fiducial import FiducialArray
    from robot_msgs.sensor import JointState

    if recording.status != "done":
        raise ValueError(f"the as-built recording ended {recording.status}: {recording.reason}")
    views = []
    stamps = set()
    required = set(names)
    for tag, capture in sorted(recording.captures.items(), key=lambda item: (item[1].stamp, item[0])):
        state, frame = capture.joint_state, capture.frame
        if not isinstance(state, JointState) or not isinstance(frame, FiducialArray):
            raise ValueError(f"{tag!r} needs a measured joint state and fiducial frame")
        stamp = capture.stamp
        if not math.isfinite(stamp) or stamp in stamps or stamp != frame.header.stamp or stamp != state.header.stamp:
            raise ValueError(f"{tag!r} has missing or unsynchronized exposure evidence")
        stamps.add(stamp)
        if frame.header.frame_id != optical_frame:
            raise ValueError(f"{tag!r} was captured in {frame.header.frame_id!r}, expected {optical_frame!r}")
        if not required <= set(state.name):
            raise ValueError(f"{tag!r} is missing required joint readings")
        state = state.select(names)
        if not np.isfinite(state.position).all():
            raise ValueError(f"{tag!r} contains a non-finite encoder reading")
        motion = capture.settle_residual
        if (motion is None or not 0 <= motion <= _SETTLE_SPEED_RAD_S or state.velocity is None
                or not np.all(np.abs(state.velocity) <= _SETTLE_SPEED_RAD_S)):
            raise ValueError(f"{tag!r} lacks a settled arm measurement")
        detections = tuple(detection for detection in frame.detections if detection.key in mounts)
        if len({item.key for item in detections}) != len(detections):
            raise ValueError(f"{tag!r} has multiple detections of the same marker")
        if detections:
            views.append((state, detections))
    if len({tuple(state.position) for state, _ in views}) < 2:
        raise ValueError("the as-built fit needs marker observations at different joint poses")
    return views


def _encoder_aware_residual(views, offsets, project_view, residual):
    import numpy as np
    from scipy.linalg import block_diag, solve_triangular

    if any(item.corner_covariance is None for _, detections in views for item in detections):
        return None, ()
    covariance_views, local_errors = [], []
    step = math.sqrt(np.finfo(float).eps)
    perturbations = np.eye(len(offsets)) * step
    for state, detections in views:
        corrected = state.replace(position=state.position - offsets)

        def pixels(position):
            return project_view(corrected.replace(position=position), detections)

        predicted = pixels(corrected.position)
        measured = np.concatenate([item.corners.ravel() for item in detections])
        pixel_covariance = block_diag(*(cov for item in detections for cov in item.corner_covariance))
        if not np.isfinite(pixel_covariance).all() or not np.allclose(pixel_covariance, pixel_covariance.T):
            raise ValueError("the as-built fit needs finite, symmetric corner covariances")
        np.linalg.cholesky(pixel_covariance)
        image_jacobian = np.column_stack([
            (pixels(corrected.position + delta) - predicted) / step for delta in perturbations
        ])
        # WHY account for encoder noise: a one-count read moves every corner of
        # its view coherently. Counting those pixels as independent overweights
        # that read. Estimate the extra spread after subtracting detector noise.
        back_project = np.linalg.pinv(image_jacobian)
        encoder_errors = back_project @ (measured - predicted)
        detector_variance = np.diag(back_project @ pixel_covariance @ back_project.T)
        local_errors.append(encoder_errors**2 - detector_variance)
        covariance_views.append((image_jacobian, pixel_covariance))

    encoder_variance = np.maximum(np.mean(local_errors, axis=0), 0.0)
    factors = [np.linalg.cholesky(pixel_covariance + (jacobian * encoder_variance) @ jacobian.T)
               for jacobian, pixel_covariance in covariance_views]
    boundaries = np.cumsum([len(factor) for factor in factors])[:-1]

    def whitened(parameters):
        errors = np.split(residual(parameters), boundaries)
        return np.concatenate([
            solve_triangular(factor, error, lower=True) for factor, error in zip(factors, errors, strict=True)
        ])

    return whitened, np.sqrt(encoder_variance)


def identify_as_built(rd: Any, recording: Recording) -> AsBuilt:
    """Fit only synchronized pixels and encoder readings.

    Returned offsets are encoder minus physical position, in radians. Known
    camera pose, surveyed mounts, and printed marker sizes are fixed. Sticker
    poses are keyed by `dictionary:id` in their nominal link frames.
    """
    from robot_models.results import AsBuilt

    try:
        return _fit_as_built(rd, recording)
    except (KeyError, TypeError, ValueError) as error:
        return AsBuilt(detail=str(error))


def _fit_as_built(rd: Any, recording: Recording) -> AsBuilt:
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    from robot_models.results import AsBuilt
    from robot_msgs.geometry import Pose, PoseStamped

    names = rd.joint_limits().joint_names
    mounts = {mount.key: mount for mount in rd.fiducials}
    anchors = set(getattr(rd, "surveyed_marker_keys", ()))
    if not names or len(mounts) != len(rd.fiducials) or not anchors or not anchors <= mounts.keys():
        raise ValueError("the as-built fit needs unique mounts, joints, and a surveyed anchor")
    intrinsics = rd.intrinsics
    optical_frame = intrinsics.header.frame_id
    if not optical_frame or not np.isfinite(intrinsics.k).all() or min(intrinsics.fx, intrinsics.fy) <= 0:
        raise ValueError("the as-built fit needs calibrated intrinsics in a named optical frame")
    project = intrinsics.project
    if np.any(intrinsics.d):
        if intrinsics.distortion_model not in {"plumb_bob", "rational_polynomial"} or not np.isfinite(intrinsics.d).all():
            raise ValueError("the as-built fit needs supported calibrated distortion or rectified corners")
        from cv2 import projectPoints

        origin = np.zeros(3)

        def project(points):
            pixels, _ = projectPoints(points, origin, origin, intrinsics.k, intrinsics.d)
            return pixels.reshape(-1, 2)

    views = _capture_views(recording, names, mounts, optical_frame)
    seen = {item.key for _, detections in views for item in detections}
    # WHY require an independently measured anchor: wrist zero and a common
    # rotation of free tool stickers otherwise describe the same pixels.
    if not seen & anchors:
        raise ValueError("no independently surveyed marker was observed")
    missing = mounts.keys() - seen
    if missing:
        raise ValueError(f"the as-built fit has no observations for {sorted(missing)}")
    frames = {mount.frame_id for mount in mounts.values()}
    if "" in frames:
        raise ValueError("the as-built fit needs a named link for every sticker mount")
    link_pose = getattr(rd, "link_pose", None)
    if not callable(link_pose):
        tool_pose = getattr(rd, "tool_pose", None)
        if len(frames) != 1 or not callable(tool_pose):
            raise ValueError("the description needs nominal FK for each sticker link")

        def link_pose(_frame, state):
            return tool_pose(state)

    camera_from_base = rd.camera_pose.inverse().to_matrix()
    free = sorted(mounts.keys() - anchors)
    nominal = {key: mount.pose.to_matrix() for key, mount in mounts.items()}
    corners = {key: mount.object_points() for key, mount in mounts.items()}
    measured = np.concatenate([detection.corners for _, detections in views for detection in detections])
    joint_count = len(names)
    initial = np.zeros(joint_count + 6 * len(free))
    if measured.size <= initial.size:
        raise ValueError("too few observed corners to resolve the sticker and encoder parameters")

    def sticker_transforms(parameters):
        fitted = nominal.copy()
        for key, correction in zip(free, parameters[joint_count:].reshape(-1, 6), strict=True):
            delta = np.eye(4)
            delta[:3, :3] = Rotation.from_rotvec(correction[3:]).as_matrix()
            delta[:3, 3] = correction[:3]
            fitted[key] = nominal[key] @ delta
        return fitted

    def view_points(state, detections, transforms):
        camera_links = {}
        points = []
        for detection in detections:
            key = detection.key
            frame = mounts[key].frame_id
            if frame not in camera_links:
                camera_links[frame] = camera_from_base @ link_pose(frame, state).to_matrix()
            camera_marker = camera_links[frame] @ transforms[key]
            points.append(corners[key] @ camera_marker[:3, :3].T + camera_marker[:3, 3])
        return np.concatenate(points)

    def camera_points(parameters):
        transforms = sticker_transforms(parameters)
        points = []
        for state, detections in views:
            corrected = state.replace(position=state.position - parameters[:joint_count])
            points.append(view_points(corrected, detections, transforms))
        return np.concatenate(points)

    def residual(parameters):
        return (project(camera_points(parameters)) - measured).ravel()

    try:
        nominal_points = camera_points(initial)
        if np.any(nominal_points[:, 2] <= 0):
            raise ValueError("nominal FK projects measured markers behind the camera")
        fit = least_squares(residual, initial, loss="soft_l1", f_scale=_ROBUST_PIXELS, x_scale="jac")
        if not fit.success:
            raise ValueError("the as-built corner fit failed to converge")
        initial_mounts = sticker_transforms(fit.x)

        def initial_pixels(state, detections):
            return project(view_points(state, detections, initial_mounts)).ravel()

        weighted_residual, encoder_noise = _encoder_aware_residual(
            views, fit.x[:joint_count], initial_pixels, residual,
        )
        if weighted_residual is not None:
            # The residual is in standard deviations after whitening.
            fit = least_squares(weighted_residual, fit.x, loss="soft_l1", f_scale=3.0, x_scale="jac")
        points = camera_points(fit.x)
        if not fit.success or not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
            raise ValueError("the as-built fit failed to converge on visible marker geometry")
        # WHY normalize the columns: metres and radians have different scales.
        # The numerical rank check uses the finite-difference precision floor.
        norms = np.linalg.norm(fit.jac, axis=0)
        if np.any(norms == 0):
            raise ValueError("the as-built fit has an unobservable parameter")
        singular_values = np.linalg.svd(fit.jac / norms, compute_uv=False)
        if singular_values[-1] <= math.sqrt(np.finfo(float).eps) * singular_values[0]:
            raise ValueError("the as-built fit cannot separate the measured parameters")
    except np.linalg.LinAlgError as error:
        raise ValueError("the as-built fit has singular view geometry") from error

    latest_stamp = max(state.header.stamp for state, _ in views)
    fitted = sticker_transforms(fit.x)
    error = project(points) - measured
    nominal_error = project(nominal_points) - measured
    return AsBuilt(
        ok=True,
        detail="fit encoder zeros and sticker mounts from synchronized corners",
        joint_offsets_rad={name: float(value) for name, value in zip(names, fit.x[:joint_count], strict=True)},
        sticker_poses={
            f"{key[0]}:{key[1]}": PoseStamped(
                header=mounts[key].header.replace(stamp=latest_stamp), pose=Pose.from_matrix(fitted[key]),
            )
            for key in free
        },
        evidence={
            "camera_frame": optical_frame,
            "views": len(views),
            "corners": len(measured),
            "estimated_encoder_noise_std_rad": dict(zip(names, map(float, encoder_noise))) if len(encoder_noise) else {},
            "surveyed_markers": [f"{name}:{marker}" for name, marker in sorted(anchors & seen)],
            "nominal_rms_px": float(np.sqrt(np.mean(np.sum(nominal_error**2, axis=1)))),
            "fitted_rms_px": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        },
    )


__all__ = ["aruco_check_sequence", "identify_as_built"]
