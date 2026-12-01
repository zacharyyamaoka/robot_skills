"""Fit free joint-trajectory legs to a new clock without changing their route."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command
    from robot_msgs.trajectory import JointLimits, JointTrajectory


def retime(rd: Any, sequence: JointCommandSequence, limits: JointLimits) -> JointCommandSequence:
    """Retime free `follow` Commands using the supplied per-joint limits in SI.

    `rd` is the robot description. The tapes and `limits` already identify their joints,
    so the transform needs no robot-specific parameters. Contact-guarded motions, waits,
    and legacy steps keep their original primitives. A position outside the limits or
    a zero bound that precludes the requested motion raises `ValueError` on a free leg.
    """
    from robot_msgs.control.primitives import Command

    guarded = _guarded_commands(sequence)
    steps = tuple(
        _retime_command(step, limits, sequence.max_speed)
        if isinstance(step, Command) and index not in guarded else step
        for index, step in enumerate(sequence.steps)
    )
    return sequence.replace(steps=steps)


def _guarded_commands(sequence: JointCommandSequence) -> set[int]:
    from robot_msgs.control.joint_command import ALL_JOINTS, EffortStall, JointCommandStep, Stall
    from robot_msgs.control.primitives import Command, Condition, InCollision

    active_follows: dict[str, int] = {}
    guarded = set()
    for index, step in enumerate(sequence.steps):
        if isinstance(step, JointCommandStep):
            active_follows.clear()
            continue
        if isinstance(step, Command):
            for command in step.commands:
                if command.joint == ALL_JOINTS:
                    active_follows.clear()
                elif command.mode == "follow":
                    active_follows[command.joint] = index
                else:
                    active_follows.pop(command.joint, None)
        elif isinstance(step, Condition):
            predicates = (*step.until, *(failure.predicate for failure in step.fail))
            if any(isinstance(predicate, (InCollision, Stall, EffortStall)) for predicate in predicates):
                # WHY track active follows: a command for another joint can precede a contact watch.
                guarded.update(active_follows.values())
    return guarded


def _retime_command(step: Command, limits: JointLimits, max_speed: float | None) -> Command:
    import numpy as np

    from robot_msgs.trajectory import JointTrajectory, joint_limit_violations

    if step.reduce is not None or not all(
        command.mode == "follow" and isinstance(command.trajectory, JointTrajectory)
        for command in step.commands
    ):
        return step

    tapes = {id(command.trajectory): command.trajectory for command in step.commands}
    selected = {key: limits.select(tape.joint_names) for key, tape in tapes.items()}
    scale = 0.0
    for key, tape in tapes.items():
        bounds = selected[key]
        if max_speed is not None:
            velocity = np.full(tape.n_joints, max_speed)
            if bounds.max_velocity is not None:
                velocity = np.minimum(velocity, bounds.max_velocity)
            bounds = bounds.replace(max_velocity=velocity)
            selected[key] = bounds
        if not np.isfinite(tape.positions).all() or joint_limit_violations(tape, bounds, quantities=("position",)):
            raise ValueError(f"{step.name!r}: retiming cannot fix positions outside the supplied limits")
        scale = max(scale, *(_minimum_scale(view, bounds) for view in _sampled_views(tape)))

    # WHY one scale: independently shortening joint clocks changes the path between waypoints.
    # Leave an unlimited or stationary tape on its authored clock. At a binding limit, leave
    # floating-point clearance for finite differences on the rebuilt time grid, then check it.
    scaled = tapes
    if scale > 0.0 and scale != 1.0:
        factor = scale * (1.0 + np.sqrt(np.finfo(float).eps))
        if factor < 1.0 or scale > 1.0:
            try:
                scaled = {key: tape.time_scaled(factor) for key, tape in tapes.items()}
            except ValueError:
                # A clock with very large absolute timestamps may have no distinct faster samples.
                scaled = tapes
    for key, tape in scaled.items():
        for view in _sampled_views(tape):
            if problems := joint_limit_violations(view, selected[key]):
                raise ValueError(f"{step.name!r}: {problems[0]}")

    groups = defaultdict(list)
    for command in step.commands:
        groups[id(command.trajectory), command.via].append(command)

    # WHY one cap per group: the controller plays a shared tape once, and differing caps
    # within a group would make it fall back to the board cap.
    effort_caps = {}
    for group, members in groups.items():
        tape_key, _ = group
        effort_bounds = selected[tape_key].max_effort
        if effort_bounds is None:
            continue
        bound = min(effort_bounds[tapes[tape_key].joint_index(member.joint)] for member in members)
        if not np.isfinite(bound):
            continue
        if bound == 0.0:
            raise ValueError(f"{step.name!r}: a follow group cannot move at zero effort")
        authored = min((member.max_effort for member in members if member.max_effort is not None), default=np.inf)
        effort_caps[group] = min(float(bound), authored)

    return step.replace(commands=tuple(
        command.replace(
            trajectory=scaled[id(command.trajectory)],
            max_effort=effort_caps.get((id(command.trajectory), command.via), command.max_effort),
        ) for command in step.commands
    ))


def _sampled_views(tape: JointTrajectory) -> tuple[JointTrajectory, ...]:
    if len(tape) < 2:
        return (tape,)
    # WHY use both: commanded rates and rates inferred from the positions must both fit.
    return tape.with_derivatives(), tape.with_derivatives(overwrite=True)


def _minimum_scale(tape: JointTrajectory, limits: JointLimits) -> float:
    import numpy as np

    jerk = None
    if limits.max_jerk is not None and tape.accelerations is not None and len(tape) >= 2:
        jerk = np.gradient(tape.accelerations, tape.t, axis=0)
    scale = 0.0
    for order, values, bounds in (
        (1, tape.velocities, limits.max_velocity),
        (2, tape.accelerations, limits.max_acceleration),
        (3, jerk, limits.max_jerk),
    ):
        if values is None or bounds is None:
            continue
        if not np.isfinite(values).all():
            raise ValueError("retiming requires finite trajectory derivatives")
        peak = np.max(np.abs(values), axis=0, initial=0.0)
        moving = (peak > 0.0) & np.isfinite(bounds)
        if np.any(bounds[moving] == 0.0):
            raise ValueError("retiming cannot fit nonzero motion to a zero derivative limit")
        # An order-n time derivative scales by the inverse n-th power of the clock scale.
        ratio = np.max(peak[moving] / bounds[moving], initial=0.0)
        scale = max(scale, float(ratio ** (1.0 / order)))
    return scale
