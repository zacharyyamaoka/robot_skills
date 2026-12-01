"""Weigh a payload with matched outward and return sweeps, empty and held.

Provide ``weigh_low`` and ``weigh_high`` joint-space NamedPoses in the robot
config. The poses differ on one driven joint, with the rest held in place.
Play the same plan from ``weigh_low`` with and without the load. The fit uses
joint-frame position, velocity and effort readings and the nominal
``rd.tool_position(joint_positions)`` returning base-frame XYZ in metres.
The base Z axis points up and the nominated tool point carries the load.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from robot_models.results import PayloadMass
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


_OUTBOUND = "weigh:outbound"
_RETURN = "weigh:return"
_SWEEP_SPEED = 0.10  # Joint units per second.
_START_HOLD_S = 1.5
_TURNAROUND_S = 0.7
_MIN_SAMPLES = 8
_GRAVITY = 9.80665
_FK_STEP = 1e-4  # Joint units for the central difference.


def weigh_sequence(rd: Any, config: RobotConfig) -> JointCommandSequence:
    """Plan a slow sweep and its return, recording the swept joint in both directions."""
    from robot_msgs.control import Command, Condition, Elapsed, JointCommand, JointCommandSequence, Record
    from robot_msgs.manipulation import NamedPose

    names = tuple(config.joints.names)
    targets = []
    for label in ("weigh_low", "weigh_high"):
        pose = config.components.get(label)
        if not isinstance(pose, NamedPose) or pose.kind != "joint":
            raise ValueError(f"self-weigh requires a joint-space NamedPose at {label!r}")
        if set(pose.joint_names) != set(names):
            raise ValueError(f"{label!r} must specify all configured joints")
        targets.append({name: float(pose.position_of(name)) for name in names})

    low, high = targets
    moving = [name for name in names if low[name] != high[name]]
    if len(moving) != 1:
        raise ValueError("weigh_low and weigh_high must differ at exactly one joint")
    joint = moving[0]

    speeds, caps = {}, {}
    for name in names:
        limit = rd.joints[name]
        if not all(limit.lower <= target[name] <= limit.upper for target in targets):
            raise ValueError(f"self-weigh poses exceed the limits of {name!r}")
        velocity_limit = float(limit.velocity)
        caps[name] = float(limit.effort)
        if not all(math.isfinite(value) and value > 0 for value in (velocity_limit, caps[name])):
            raise ValueError(f"self-weigh requires finite positive speed and effort limits on {name!r}")
        speeds[name] = min(_SWEEP_SPEED, velocity_limit)

    def move(name: str, position: float) -> JointCommand:
        return JointCommand.to(name, position, speed=speeds[name], max_effort=caps[name])

    # WHY a slow, equal-speed round trip: gravity does not change sign on the
    # return, while Coulomb friction and viscous drag do. Allow time for the
    # axis to reach the end of its ramp, then reverse before a long static hold.
    traversal_s = abs(high[joint] - low[joint]) / speeds[joint]
    sweep_time = traversal_s + _TURNAROUND_S
    return JointCommandSequence(
        name="self-weigh",
        joint_names=names,
        steps=(
            Command(tuple(move(name, low[name]) for name in names), name="hold weigh_low"),
            Condition((Elapsed(duration=_START_HOLD_S),), name="settle at weigh_low"),
            Command((move(joint, high[joint]),), name="move to weigh_high"),
            Condition((Elapsed(duration=sweep_time),), name="measure outbound",
                      sample=Record(joint, _OUTBOUND, channel="velocity")),
            Command((move(joint, low[joint]),), name="return to weigh_low"),
            Condition((Elapsed(duration=sweep_time),), name="measure return",
                      sample=Record(joint, _RETURN, channel="velocity")),
        ),
    )


def _cruise(
    run: SequenceRun, tag: str, joint: str, names: tuple[str, ...], speed: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return measured poses and effort ordered by joint position over one cruise."""
    import numpy as np

    rows = run.result.records[tag]
    stamps = {stamp for stamp, name, channel, _ in rows if name == joint and channel == "velocity"}
    index = names.index(joint)
    poses, velocities, efforts = [], [], []
    for state in run.states:
        if state.header.stamp not in stamps or state.velocity is None or state.effort is None:
            continue
        if set(state.name) != set(names):
            raise ValueError("a self-weigh reading has different joint names")
        indices = [state.name.index(name) for name in names]
        poses.append(state.position[indices])
        velocities.append(state.velocity[indices[index]])
        efforts.append(state.effort[indices[index]])

    if len(poses) < _MIN_SAMPLES:
        raise ValueError(f"{tag} needs at least {_MIN_SAMPLES} measured poses with velocity and effort")
    position = np.asarray(poses)
    velocity = np.asarray(velocities)
    effort = np.asarray(efforts)
    direction = float(np.sign(position[-1, index] - position[0, index]))
    directed_speed = direction * velocity
    steady = ((directed_speed >= 0.70 * speed) & (directed_speed <= 1.40 * speed)
              & np.isfinite(position).all(axis=1) & np.isfinite(effort))
    position, effort = position[steady], effort[steady]
    _, unique = np.unique(position[:, index], return_index=True)
    if len(unique) < _MIN_SAMPLES:
        raise ValueError(f"{tag} has fewer than {_MIN_SAMPLES} distinct cruise readings")
    return direction, position[unique], effort[unique]


def identify_payload(rd: Any, run_empty: SequenceRun, run_held: SequenceRun) -> PayloadMass:
    """Fit the held-minus-empty gravity torque over the angle range all four legs share."""
    import numpy as np
    from robot_models.results import PayloadMass

    for label, run in (("empty", run_empty), ("held", run_held)):
        if run.status != "done" or run.result is None or not run.states:
            return PayloadMass(detail=f"the {label} self-weigh recording is incomplete")
        if not all(run.result.records.get(tag) for tag in (_OUTBOUND, _RETURN)):
            return PayloadMass(detail=f"the {label} recording requires both outbound and return legs")

    runs = (run_empty, run_held)
    joints = {row[1] for run in runs for tag in (_OUTBOUND, _RETURN) for row in run.result.records[tag]}
    if len(joints) != 1:
        return PayloadMass(detail="all four self-weigh legs must measure the same joint")
    joint = joints.pop()
    names = run_empty.states[0].name
    if joint not in names or joint not in rd.joints:
        return PayloadMass(detail=f"the swept joint {joint!r} is missing from the measurements or description")
    tool_position = getattr(rd, "tool_position", None)
    if not callable(tool_position):
        return PayloadMass(detail="self-weigh requires a nominal tool_position(joint_positions) mapping")

    speed = min(_SWEEP_SPEED, float(rd.joints[joint].velocity))
    index = names.index(joint)
    try:
        legs = [_cruise(run, tag, joint, names, speed) for run in runs for tag in (_OUTBOUND, _RETURN)]
    except ValueError as error:
        return PayloadMass(detail=str(error))
    empty_out_dir, empty_return_dir, held_out_dir, held_return_dir = (direction for direction, _, _ in legs)
    if empty_out_dir != held_out_dir or empty_return_dir != held_return_dir or empty_out_dir == empty_return_dir:
        return PayloadMass(detail="the empty and held recordings must sweep the same path in both directions")
    curves = [(positions, effort) for _, positions, effort in legs]

    # WHY match encoder positions before averaging: the arm's own gravity
    # changes along the sweep and must cancel between runs at the same pose.
    lower = max(position[0, index] for position, _ in curves)
    upper = min(position[-1, index] for position, _ in curves)
    if upper <= lower:
        return PayloadMass(detail="the four cruises share no joint-position window")
    # Leave a margin around the acceleration and deceleration transitions.
    margin = 0.10 * (upper - lower)
    grid = np.linspace(lower + margin, upper - margin, 50)
    efforts = [np.interp(grid, position[:, index], effort) for position, effort in curves]
    pose_curves = [np.column_stack([np.interp(grid, position[:, index], values) for values in position.T])
                   for position, _ in curves]

    gravity_per_kg = []
    # Virtual work gives effort per kg = g times the derivative of height
    # with respect to the swept joint, in the same frame as measured effort.
    try:
        for position in np.mean(pose_curves, axis=0):
            pose = dict(zip(names, map(float, position), strict=True))
            above = float(tool_position({**pose, joint: pose[joint] + _FK_STEP})[2])
            below = float(tool_position({**pose, joint: pose[joint] - _FK_STEP})[2])
            gravity_per_kg.append(_GRAVITY * (above - below) / (2 * _FK_STEP))
    except (IndexError, KeyError, TypeError, ValueError) as error:
        return PayloadMass(detail=f"nominal tool position failed on the weighing sweep: {error}")

    pattern = np.asarray(gravity_per_kg)
    scale = float(pattern @ pattern)
    if not math.isfinite(scale) or math.sqrt(scale / len(grid)) < 1e-6:
        return PayloadMass(detail=f"tool height is unobservable from {joint!r} on the measured sweep")

    empty_out, empty_return, held_out, held_return = efforts
    difference = (held_out + held_return - empty_out - empty_return) / 2
    mass = float(pattern @ difference / scale)
    if not math.isfinite(mass) or mass < 0:
        return PayloadMass(detail="the four-leg fit produced an invalid payload mass")
    residual = difference - mass * pattern
    return PayloadMass(
        ok=True,
        detail="matched outbound and return efforts for the held and empty runs",
        mass_kg=mass,
        evidence={"joint": joint, "cruise_samples": [len(position) for position, _ in curves],
                  "fit_window": grid[[0, -1]].tolist(), "effort_rms": float(np.sqrt(np.mean(residual ** 2)))},
    )


__all__ = ["identify_payload", "weigh_sequence"]
