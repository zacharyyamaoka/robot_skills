"""Plan the same joint-space path at increasing speeds with the stock tracking watch."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Real
from typing import TYPE_CHECKING, Any

from ..conditions.tracking_fault import tracking_fault

if TYPE_CHECKING:
    from robot_models.results import TrackingReport
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig
    from robot_msgs.trajectory import JointTrajectory


_RUNG_PREFIX = "speed ladder "


def speed_scales(speeds: Iterable[float]) -> tuple[float, ...]:
    """Validate an ordered ladder without silently sorting or dropping a rung."""
    scales = []
    for speed in speeds:
        if isinstance(speed, bool) or not isinstance(speed, Real):
            raise ValueError(f"speed ladder needs positive finite speeds, got {speed!r}")
        try:
            scale = float(speed)
        except OverflowError as error:
            raise ValueError("speed ladder needs representable finite speeds") from error
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"speed ladder needs positive finite speeds, got {speed!r}")
        if scales and scale <= scales[-1]:
            raise ValueError("speed ladder speeds must strictly increase")
        scales.append(scale)
    if not scales:
        raise ValueError("speed ladder needs at least one speed")
    return tuple(scales)


def speed_ladder_sequences(
    rd: Any, config: RobotConfig, tape: JointTrajectory, speeds: Iterable[float],
) -> tuple[JointCommandSequence, ...]:
    """Return guarded pure plans. The driver must stage each run at the tape's first pose."""
    import numpy as np
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.helpers import follow
    from robot_msgs.trajectory import JointTrajectory

    scales = speed_scales(speeds)
    if not isinstance(tape, JointTrajectory) or len(tape) < 2 or not tape.joint_names:
        raise ValueError("speed ladder needs a JointTrajectory with at least two joint waypoints")
    if not np.isfinite(tape.positions).all():
        raise ValueError("speed ladder needs finite joint positions")
    unknown = sorted(set(tape.joint_names) - set(config.joints.names))
    if unknown:
        raise ValueError(f"speed ladder tape names unconfigured joints: {unknown}")

    description_limits = getattr(rd, "joint_limits", None)
    bounds = (
        tape.limits,
        config.components.get("limits"),
        description_limits() if callable(description_limits) else None,
    )
    guard = tracking_fault(rd, config, tape.joint_names)
    plans = []
    for speed in scales:
        trajectory = tape.time_scaled(1.0 / speed)
        derivatives = (trajectory.velocities, trajectory.accelerations)
        if not all(values is None or np.isfinite(values).all() for values in derivatives):
            raise ValueError(f"speed ladder {speed:g}× needs finite joint derivatives")
        for limits in bounds:
            if limits is not None and (violations := trajectory.limit_violations(limits)):
                raise ValueError(f"speed ladder {speed:g}× exceeds joint limits: {', '.join(violations)}")
        drive, wait = follow(trajectory, name="follow speed ladder tape")
        plans.append(JointCommandSequence(
            # WHY encode the exact scale in the sequence name: SequenceRun preserves that
            # name, so the report can identify the measured rung without a mutable lookup.
            name=f"{_RUNG_PREFIX}{speed!r}",
            joint_names=tape.joint_names,
            steps=(drive, wait.replace(fail=(guard,))),
        ))
    return tuple(plans)


def identify_rung(rd: Any, run: SequenceRun) -> TrackingReport:
    """Read the controller's verdict. Numeric tracking statistics need the commanded tape."""
    from robot_models.results import TrackingReport

    try:
        speed, = speed_scales((float(run.name.removeprefix(_RUNG_PREFIX)),))
    except ValueError:
        return TrackingReport(detail=f"no speed ladder rung in recording name {run.name!r}")
    if run.name != f"{_RUNG_PREFIX}{speed!r}":
        return TrackingReport(detail=f"no speed ladder rung in recording name {run.name!r}")

    result = run.result
    ok = run.status == "done" and result is not None and result.status == "done"
    reason = None if result is None else result.reason
    return TrackingReport(
        ok=ok,
        detail=reason or ("tracking guard clear" if ok else f"speed ladder ended with status {run.status}"),
        speed_scale=speed,
        evidence={"run_status": run.status, "controller_status": None if result is None else result.status},
    )


__all__ = ["identify_rung", "speed_ladder_sequences", "speed_scales"]
