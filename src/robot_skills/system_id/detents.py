"""Measure the 50-per-turn detent torque from a slow sweep in both directions."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import DetentMap
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


# JMC's 5-per-rotor-turn line through the 10:1 reducer (cog_phase.py, 077e0d5a9).
_CYCLES_PER_REV = 50
_PERIOD_RAD = math.tau / _CYCLES_PER_REV
_SWEEP_HALF_SPAN_RAD = 3 * _PERIOD_RAD
_SWEEP_SPEED_RAD_S = 0.085
_MIN_SLIDING_SPEED_RAD_S = _SWEEP_SPEED_RAD_S / 4.0  # exclude endpoint sticking and reversals
_EFFORT_CAP_NM = 4.0  # CAN 11 rack schedule's board torque cap
_LINE_BANDWIDTH_HZ = 2.5  # donor's quasi-static fitting range
_SWEEPS = (("detent rising pass", 1), ("detent falling pass", -1))


def detent_sweep_sequence(rd: Any, config: RobotConfig, joint: str) -> JointCommandSequence:
    """Return a bounded, two-way measurement plan for a configured rotary joint."""
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, Delay, Elapsed, Record

    if joint not in config.joints.names:
        raise ValueError(f"detent sweep needs a configured joint, got {joint!r}")

    half_span, center = _SWEEP_HALF_SPAN_RAD, 0.0
    speed_limit = math.inf
    effort_cap = _EFFORT_CAP_NM
    limits = config.components.get("limits")
    if limits is None and callable(getattr(rd, "joint_limits", None)):
        limits = rd.joint_limits()
    if limits is not None:
        axis = limits.select((joint,))
        lower = -math.inf if axis.min_position is None else float(axis.min_position[0])
        upper = math.inf if axis.max_position is None else float(axis.max_position[0])
        half_span = min(half_span, (upper - lower) / 2.0)
        center = max(lower + half_span, min(center, upper - half_span))
        if axis.max_velocity is not None:
            speed_limit = float(axis.max_velocity[0])
        if axis.max_effort is not None:
            effort_cap = min(effort_cap, float(axis.max_effort[0]))
    sweep_speed = min(_SWEEP_SPEED_RAD_S, speed_limit)
    if (half_span < _PERIOD_RAD or not math.isfinite(center)
            or sweep_speed <= _MIN_SLIDING_SPEED_RAD_S or effort_cap <= 0.0):
        raise ValueError(f"{joint}: limits do not allow a two-way detent sweep")

    approach_speed = min(2 * sweep_speed, speed_limit)
    span = 2 * half_span
    steps = [
        Command((JointCommand.to(joint, center - half_span, speed=approach_speed, max_effort=effort_cap),),
                name="approach detent sweep"),
        Delay(span / approach_speed, name="reach sweep start"),
    ]
    for label, direction in _SWEEPS:
        target = center + direction * half_span
        steps.extend((
            Command((JointCommand.to(joint, target, speed=sweep_speed, max_effort=effort_cap),), name=label),
            # WHY timed: static load can leave a position error at the endpoint. The fit scores the
            # actual overlapping motion and rejects insufficient sweep coverage.
            Condition((Elapsed(duration=span / sweep_speed + 1.0),), name=label,
                      sample=Record(joint, label, channel="velocity")),
        ))
    return JointCommandSequence(name=f"{joint} detent sweep", joint_names=(joint,), steps=tuple(steps))


def identify_detents(rd: Any, runs: Iterable[SequenceRun]) -> DetentMap:
    """Fit the direction-even periodic load in the measured joint frame."""
    import numpy as np

    from robot_models.results import DetentMap

    rows, joints = {direction: [] for _, direction in _SWEEPS}, set()
    max_speed = _LINE_BANDWIDTH_HZ * _PERIOD_RAD
    for run in runs:
        if run.status != "done" or run.result is None:
            continue
        for tag, direction in _SWEEPS:
            samples = defaultdict(dict)
            for stamp, joint, channel, value in run.result.records.get(tag, ()):
                joints.add(joint)
                samples[stamp, joint][channel] = value
            for sample in samples.values():
                position, speed, effort = (sample.get(channel, math.nan) for channel in ("position", "velocity", "effort"))
                if (_MIN_SLIDING_SPEED_RAD_S <= direction * speed <= max_speed
                        and math.isfinite(position) and math.isfinite(effort)):
                    rows[direction].append((position, speed, effort))

    if len(joints) != 1:
        return DetentMap(ok=False, detail="detent identification needs recordings for exactly one joint")
    joint, = joints
    rising, falling = (np.asarray(rows[direction], dtype=float).reshape(-1, 3) for direction in (1, -1))
    if not rising.size or not falling.size:
        return DetentMap(joint=joint, ok=False, detail="both detent sweep directions must be recorded")

    lower = max(rising[:, 0].min(), falling[:, 0].min())
    upper = min(rising[:, 0].max(), falling[:, 0].max())
    if upper - lower < _PERIOD_RAD:
        return DetentMap(joint=joint, ok=False, detail="the sweep directions overlap by less than one detent period")

    position, speed, effort = np.concatenate((rising, falling)).T
    in_overlap = (position >= lower) & (position <= upper)
    position, speed, effort = position[in_overlap], speed[in_overlap], effort[in_overlap]
    direction = np.sign(speed)
    centered = 2 * (position - (lower + upper) / 2) / (upper - lower)
    baseline = np.polynomial.polynomial.polyvander(centered, 3)
    angle = _CYCLES_PER_REV * position
    harmonic = np.column_stack((np.cos(angle), np.sin(angle)))
    # WHY separate the two harmonics: sliding friction can have the same period as the detent,
    # but reverses sign with velocity. A one-way fit cannot tell those contributions apart.
    design = np.column_stack((harmonic, baseline, direction, speed, harmonic * direction[:, None]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, effort, rcond=None)
    if rank < design.shape[1]:
        return DetentMap(joint=joint, ok=False, detail="detent samples do not separate the torque and friction terms")

    cosine, sine = coefficients[:2]
    return DetentMap(
        joint=joint, ok=True, detail="fitted the detent torque from both sweep directions",
        cycles_per_rev=_CYCLES_PER_REV, phase_rad=math.atan2(sine, cosine) / _CYCLES_PER_REV,
        amplitude_nm=math.hypot(cosine, sine),
        evidence={"samples": len(effort), "shared_span_rad": float(upper - lower),
                  "residual_rms_nm": float(np.sqrt(np.mean((effort - design @ coefficients) ** 2)))},
    )


__all__ = ["detent_sweep_sequence", "identify_detents"]
