"""Plan a joint-driven claw soak and score stale replies in its recording."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import StopRate
    from robot_msgs.control import JointCommandSequence, SequenceRun
    from robot_msgs.robot import RobotConfig


def claw_cycle_sequence(
    rd: Any,
    config: RobotConfig,
    n: int,
    *,
    joint: str | None = None,
    closed: float | None = None,
    opened: float | None = None,
    max_velocity: float = 1.0,
    max_effort: float = 0.3,
) -> JointCommandSequence:
    """Plan exactly ``n`` close/open pairs in joint units.

    A standalone claw supplies its one configured joint. An arm configuration
    supplies the gripper's name explicitly. Close and open default to the
    description's lower and upper limits. Supply calibrated joint positions to
    reproduce a pick aperture or configure a claw whose opening decreases angle.
    """
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.helpers import move_to

    if n < 1:
        raise ValueError("claw cycle needs at least one pair")
    if joint is None:
        if len(config.joints.names) != 1:
            raise ValueError("specify the claw joint when the configuration has multiple or no joints")
        joint, = config.joints.names
    if joint not in config.joints.names or joint not in rd.joints:
        raise ValueError(f"{joint}: claw joint must be configured and described")
    spec = rd.joints[joint]
    lower, upper = getattr(spec, "lower", None), getattr(spec, "upper", None)
    if lower is None or upper is None or not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError(f"{joint}: the claw needs finite joint limits")
    closed = lower if closed is None else closed
    opened = upper if opened is None else opened
    if closed == opened or not (lower <= closed <= upper and lower <= opened <= upper):
        raise ValueError(f"{joint}: close and open must be distinct positions inside the joint limits")
    if spec.velocity is not None:
        max_velocity = min(max_velocity, spec.velocity)
    if spec.effort is not None:
        max_effort = min(max_effort, spec.effort)
    if not (math.isfinite(max_velocity) and max_velocity > 0 and math.isfinite(max_effort) and max_effort > 0):
        raise ValueError(f"{joint}: claw speed and effort caps must be finite and positive")

    # WHY scale the tolerance down for small strokes: the default angular
    # tolerance could declare both endpoints reached without moving a small jaw.
    tolerance = min(math.radians(1.0), abs(opened - closed) / 20)
    timeout = (upper - lower) / max_velocity + 5.0
    steps = tuple(
        move_to(joint, target, max_velocity, max_effort, tolerance=tolerance, timeout=timeout, name=phase)
        for _ in range(n)
        for phase, target in (("close", closed), ("open", opened))
    )
    return JointCommandSequence(joint_names=(joint,), name="claw cycle", steps=steps)


def identify_bus_stops(rd: Any, run: SequenceRun) -> StopRate:
    """Count attempted exchanges that returned the previous acquisition."""
    from robot_models.results import StopRate

    # WHY count stale acquisitions directly: a later jump in seq can cover the
    # same stale reads, and a driver can skip samples between host exchanges.
    stops = sum(
        current.seq == previous.seq and current.header.stamp == previous.header.stamp
        for previous, current in pairwise(run.states)
    )
    exchanges = max(0, run.writes)
    return StopRate(stops=stops, exchanges=exchanges, ok=run.status == "done" and exchanges > 0)
