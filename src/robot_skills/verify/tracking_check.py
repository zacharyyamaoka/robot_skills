"""Play a configured joint tape and measure tracking from encoder recordings."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray
    from robot_models.results import TrackingReport
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig
    from robot_msgs.trajectory import JointTrajectory

# WHY this tracking-check gate: the two nominal bench tapes measured under
# 0.29°, and replay with half the position gain measured above 0.37°.
TRACKING_RMS_LIMIT_RAD = math.radians(0.35)


def tracking_check_sequence(rd, config: RobotConfig) -> JointCommandSequence:
    """Follow the copy's ``tracking_tape`` from its first waypoint with the configured gains."""
    import numpy as np
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.helpers import follow
    from robot_msgs.trajectory import JointTrajectory

    tape = config.components.get("tracking_tape")
    if not isinstance(tape, JointTrajectory):
        raise ValueError("tracking check needs a JointTrajectory in config.components['tracking_tape']")
    if len(tape) < 2 or not tape.joint_names or not np.isfinite(tape.positions).all():
        raise ValueError("tracking tape needs at least two finite joint waypoints")
    unknown = sorted(set(tape.joint_names) - set(config.joints.names))
    if unknown:
        raise ValueError(f"tracking tape names joints missing from the configuration: {unknown}")

    description_limits = getattr(rd, "joint_limits", None)
    limits = description_limits() if callable(description_limits) else tape.limits
    violations = () if limits is None else tape.limit_violations(limits)
    if violations:
        raise ValueError(f"tracking tape exceeds joint limits: {', '.join(violations)}")

    return JointCommandSequence(
        name="tracking check",
        joint_names=tape.joint_names,
        steps=tuple(follow(tape, name="follow tracking tape")),
    )


def _position_errors(tape: JointTrajectory, run: SequenceRun) -> ndarray:
    import numpy as np
    from robot_msgs._core import time_tolerance
    from robot_msgs.std import Header
    from robot_msgs.trajectory import JointTrajectory

    if len(run.states) < 2 or len(tape) < 2 or not tape.joint_names:
        raise ValueError("tracking needs at least two waypoints and encoder samples")
    stamps = np.array([sample.header.stamp for sample in run.states], dtype=float)
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError("tracking needs finite, increasing acquisition timestamps")

    # WHY align the first acquisition to the first waypoint: the sequence starts
    # the follow immediately. Tape time can have a different origin or epoch.
    reference = tape.replace(header=Header(stamp=float(stamps[0] - tape.start_time)))
    if stamps[-1] < reference.absolute_times[-1] - time_tolerance(stamps[-1]):
        raise ValueError("encoder recording ends before the tracking tape")

    observed = JointTrajectory(
        t=stamps - stamps[0],
        header=Header(stamp=float(stamps[0])),
        joint_names=tape.joint_names,
        positions=[sample.joint_state().select(tape.joint_names).position for sample in run.states],
    )
    errors = reference.compare(observed).error.positions
    if len(errors) < 2 or not np.isfinite(errors).all():
        raise ValueError("tracking tape needs at least two finite encoder samples while following")
    return errors


def identify_tracking(rd, runs: Iterable[tuple[JointTrajectory, SequenceRun]]) -> TrackingReport:
    """Score ``(tape, run)`` pairs on each run's acquisition clock, through the tape's end."""
    import numpy as np
    from robot_models.results import TrackingReport
    from robot_msgs.compare import error_stats

    run_errors = []
    run_scores = []
    joint_errors = {}
    for tape, run in runs:
        if run.status != "done":
            return TrackingReport(detail=f"tracking run {run.name!r} ended with status {run.status}")
        try:
            errors = _position_errors(tape, run)
        except (KeyError, ValueError) as exc:
            return TrackingReport(detail=f"tracking run {run.name!r}: {exc}")
        for joint, error in zip(tape.joint_names, errors.T, strict=True):
            joint_errors.setdefault(joint, []).append(error)
        samples = errors.ravel()
        run_errors.append(samples)
        run_scores.append({"name": run.name, "rms_rad": error_stats(samples).rms})

    if not run_errors:
        return TrackingReport(detail="tracking check has no recorded runs")
    pooled = error_stats(np.concatenate(run_errors))
    worst_rms = max(score["rms_rad"] for score in run_scores)
    # WHY gate each run: a poor replay must not disappear in a pool of good ones.
    return TrackingReport(
        ok=worst_rms <= TRACKING_RMS_LIMIT_RAD,
        detail=(f"worst run tracking RMS {math.degrees(worst_rms):.3f}° "
                f"(limit {math.degrees(TRACKING_RMS_LIMIT_RAD):g}°)"),
        rms_error_rad=pooled.rms,
        peak_error_rad=pooled.max_abs,
        joint_rms_error_rad={joint: error_stats(np.concatenate(parts)).rms for joint, parts in joint_errors.items()},
        evidence={"runs": run_scores, "limit_rad": TRACKING_RMS_LIMIT_RAD},
    )
