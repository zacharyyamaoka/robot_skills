"""Probe a stationary belt with a calibrated tool point in the robot base frame.

The robot copy supplies `joint_limits()`, `inverse_kinematics(xyz_m, seed=...)`,
`gravity_effort(joints)`, `tool_position(joints)` and `frame_id`. Its
`belt_probe` mapping gives the nominal approach and target heights, speeds,
contact joint, and timeout. Start at the configured joint-space `probe_home`
on the working assembly. The runner must bind the contact detector to the
probe and belt pair.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import BeltPlane
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


_CONTACT_TAG = "belt_probe:"


def belt_plane_sequence(
    rd: Any, config: RobotConfig, grid: Iterable[tuple[float, float]],
) -> JointCommandSequence:
    """Plan one bounded descent and lift per base-frame grid location, in order."""
    import numpy as np

    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, FailWhen, InCollision, Reached, Record
    from robot_msgs.manipulation import NamedPose

    sites = np.asarray(tuple(grid), dtype=float)
    if sites.ndim != 2 or sites.shape[1] != 2 or len(sites) < 3 or not np.isfinite(sites).all():
        raise ValueError("a belt probe needs at least three finite (x, y) grid locations")
    if np.linalg.matrix_rank(sites - sites.mean(axis=0)) < 2:
        raise ValueError("the belt probe grid is collinear")

    limits = rd.joint_limits()
    names = limits.joint_names
    if not names or set(names) != set(config.joints.names):
        raise ValueError("the belt probe copy and config must name the same joints")
    if limits.max_effort is None or not np.all(np.isfinite(limits.max_effort) & (limits.max_effort > 0)):
        raise ValueError("the belt probe requires a positive finite effort cap for each joint")

    home = config.components.get("probe_home")
    if not isinstance(home, NamedPose) or home.kind != "joint" or set(home.joint_names) != set(names):
        raise ValueError("the belt probe requires a probe_home pose naming every joint")
    previous_hover = {joint: float(home.position_of(joint)) for joint in names}

    settings = rd.belt_probe
    approach_z, target_z = (float(settings[key]) for key in ("approach_z_m", "target_z_m"))
    if not np.isfinite((approach_z, target_z)).all() or approach_z <= target_z:
        raise ValueError("the belt probe approach must be above its descent target")
    approach_speed, descent_speed, timeout = (
        float(settings[key]) for key in ("approach_speed_rad_s", "descent_speed_rad_s", "contact_timeout_s")
    )
    if not all(np.isfinite(value) and value > 0 for value in (approach_speed, descent_speed, timeout)):
        raise ValueError("the belt probe speeds and contact timeout must be finite and positive")
    if limits.max_velocity is not None and np.any(limits.max_velocity <= 0):
        raise ValueError("the belt probe joint speed limits must be positive")
    contact_joint = settings["contact_joint"]
    if contact_joint not in names:
        raise ValueError(f"the belt probe contact joint {contact_joint!r} is absent")
    contact = InCollision(contact_joint)

    def move(joints: Mapping[str, float], speed: float, label: str) -> Command:
        positions = np.asarray([joints[joint] for joint in names], dtype=float)
        if (not np.isfinite(positions).all()
                or (limits.min_position is not None and np.any(positions < limits.min_position))
                or (limits.max_position is not None and np.any(positions > limits.max_position))):
            raise ValueError(f"{label}: IK target is outside the belt probe's joint limits")
        support = rd.gravity_effort(joints)
        speeds = np.broadcast_to(speed, (len(names),))
        if limits.max_velocity is not None:
            speeds = np.minimum(speeds, limits.max_velocity)
        return Command(tuple(
            JointCommand.to(
                joint, position, speed=joint_speed, max_effort=cap, feedforward_effort=support[joint],
            )
            for joint, position, joint_speed, cap in zip(names, positions, speeds, limits.max_effort, strict=True)
        ), name=label)

    # WHY wait for Reached: a fixed delay can release a lateral move before
    # the tool lifts. The stock five-bar has about 1.6° of joint sag at hover.
    reached = Reached(joints=names, tolerance=float(settings.get("pose_tolerance", math.radians(2.0))))
    steps = []
    for index, (x, y) in enumerate(sites, start=1):
        hover = rd.inverse_kinematics((float(x), float(y), approach_z), seed=previous_hover)
        low = rd.inverse_kinematics((float(x), float(y), target_z), seed=hover)
        label = f"belt probe {index}"
        tag = f"{_CONTACT_TAG}{index}"
        steps.extend((
            move(hover, approach_speed, f"{label}: approach"),
            Condition(
                (reached,), fail=(FailWhen(contact, f"{label}: contact during approach"),),
                name=f"{label}: settle at approach",
            ),
            move(low, descent_speed, f"{label}: descend"),
            Condition(
                (contact,), timeout=timeout, name=f"{label}: find contact",
                record=tuple(Record(joint, tag) for joint in names),
            ),
            move(hover, approach_speed, f"{label}: lift"),
            Condition((reached,), name=f"{label}: clear the belt"),
        ))
        previous_hover = hover

    return JointCommandSequence(name="belt plane probe", joint_names=names, steps=tuple(steps))


def identify_belt_plane(rd: Any, runs: Iterable[SequenceRun]) -> BeltPlane:
    """Fit the plane to simultaneous joint readings from completed contact steps."""
    import numpy as np

    from robot_models.results import BeltPlane
    from robot_msgs.shape import Plane

    frame_id = rd.frame_id
    names = rd.joint_limits().joint_names
    points = []
    for run in runs:
        if run.status != "done" or run.result is None or run.result.status != "done":
            return BeltPlane(detail=f"belt probe run {run.name!r} did not finish", frame_id=frame_id)
        for tag, readings in run.result.records.items():
            if not tag.startswith(_CONTACT_TAG):
                continue
            samples = {joint: value for _, joint, channel, value in readings if channel == "position"}
            stamps = {stamp for stamp, _, channel, _ in readings if channel == "position"}
            if len(stamps) != 1 or set(samples) != set(names):
                return BeltPlane(detail=f"{tag} needs one complete contact sample", frame_id=frame_id)
            point = np.asarray(rd.tool_position(samples), dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                return BeltPlane(detail=f"{tag} has an invalid calibrated tool point", frame_id=frame_id)
            points.append(point)

    if len(points) < 3:
        return BeltPlane(detail="a belt plane needs at least three recorded contacts", frame_id=frame_id)
    xyz = np.asarray(points)
    centre = xyz.mean(axis=0)
    centred = xyz - centre
    # WHY test XY rank: height jitter can make points on a single probe line
    # appear independent in 3D, but a belt slope across that line is unobserved.
    if np.linalg.matrix_rank(centred[:, :2]) < 2:
        return BeltPlane(detail="the measured belt contacts are collinear", frame_id=frame_id)

    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    upward_normal = axes[-1]
    if upward_normal[2] < 0:
        upward_normal = -upward_normal
    if upward_normal[2] == 0:
        return BeltPlane(detail="the measured plane has no height along base Z", frame_id=frame_id)
    plane = Plane.from_point_normal(centre, upward_normal)
    return BeltPlane(
        ok=True, detail="fitted the plane to measured contacts", frame_id=frame_id, plane=plane,
        residual_rms_m=float(np.sqrt(np.mean(plane.distance(xyz) ** 2))),
        evidence={"contact_count": len(points)},
    )


__all__ = ["belt_plane_sequence", "identify_belt_plane"]
