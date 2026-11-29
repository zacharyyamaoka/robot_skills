"""Probe the positive motoring envelope with bounded torque pulses.

The rig must start each pulse at rest with free travel in the drive direction.
The fitter requires applied joint effort in ``ServoState.effort`` from the
recorder. A command echo cannot establish a physical effort or speed limit.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import JointLimitsReport
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


PROBE_RUNGS = (1, 2, 3)
_EFFORT_FRACTIONS = (0.5, 0.75, 1.0)
_PULSE_S = 0.30
_PULSE_TAG = "joint-limit-probe:"
_TRAVEL_REASON = "joint limit probe travel exceeded for "


def rung_fraction(rung: int | Mapping[str, float]) -> float:
    """Resolve the standard rung presets or an explicit fraction of the nominal effort cap."""
    if isinstance(rung, Integral) and not isinstance(rung, bool) and rung in PROBE_RUNGS:
        return _EFFORT_FRACTIONS[rung - 1]
    # WHY a named fraction: the 100% custom rung stays distinct from preset
    # 1 (50%) even when a JSON client serializes 1.0 as 1.
    if isinstance(rung, Mapping) and set(rung) == {"effort_fraction"}:
        fraction = rung["effort_fraction"]
        if isinstance(fraction, Real) and not isinstance(fraction, bool) and 0 < fraction <= 1:
            return float(fraction)
    raise ValueError(f"limit probe rung must be one of {PROBE_RUNGS} or {{'effort_fraction': a value in (0, 1]}}, got {rung!r}")


def limit_probe_sequence(rd: Any, config: RobotConfig, joint: str, rung: int | Mapping[str, float]) -> JointCommandSequence:
    """Return one bounded pulse using the copy's nominal joint bounds."""
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, Drift, Elapsed, FailWhen, Record, Settled
    from robot_msgs.trajectory import JointLimits

    fraction = rung_fraction(rung)
    if joint not in config.joints.names:
        raise ValueError(f"limit probe requires configured joint {joint!r}")

    bounds = config.components.get("limits")
    if bounds is None and callable(getattr(rd, "joint_limits", None)):
        bounds = rd.joint_limits()
    if bounds is None and config.name == "pendulum_can11" and not config.transports.buses:
        # WHY these caps: the transport-free CAN 11 fixture has no limits component.
        # Use the rack tape's reviewed torque, amplitude and overspeed ceilings
        # (bam_ws c9014aeb5, bam_rack_twin/hardware/tape.py, TAPE_STATIONS[11]).
        effort_cap, travel_cap, speed_cap = 4.0, 0.50, 5.0
    else:
        if not isinstance(bounds, JointLimits):
            raise ValueError(f"{joint}: limit probe needs nominal JointLimits for effort, speed and travel")
        axis = bounds.select((joint,))
        if any(value is None for value in (axis.max_effort, axis.max_velocity, axis.min_position, axis.max_position)):
            raise ValueError(f"{joint}: limit probe needs nominal effort, speed and travel bounds")
        effort_cap = float(axis.max_effort[0])
        speed_cap = float(axis.max_velocity[0])
        lower, upper = float(axis.min_position[0]), float(axis.max_position[0])
        if not all(map(math.isfinite, (lower, upper))):
            raise ValueError(f"{joint}: limit probe needs a finite position interval")
        travel_cap = min(0.50, upper - lower)
    if not all(math.isfinite(cap) and cap > 0 for cap in (effort_cap, travel_cap, speed_cap)):
        raise ValueError(f"{joint}: limit probe bounds must be finite and positive")

    requested = fraction * effort_cap
    # WHY qualify the start: the low-speed plateau needs measured motion
    # that begins below the voltage-limited portion of the curve.
    rest = Condition((Settled(joints=(joint,), speed=0.02, dwell=0.04),),
                     timeout=0.75, name="settle before torque pulse")
    # WHY keep a finite position target with explicit zero gains: the stock
    # joint lane can apply feedforward effort on a hold without corrective PD.
    drive = JointCommand.hold(joint, max_effort=requested, feedforward_effort=requested,
                              stiffness=0.0, damping=0.0)
    pulse = Condition((Elapsed(duration=_PULSE_S),), name="sample torque pulse",
                      fail=(FailWhen(Drift(joint=joint, max=travel_cap), _TRAVEL_REASON + joint),),
                      sample=Record(joint, _PULSE_TAG + repr(requested), channel="velocity"))
    return JointCommandSequence(
        name=f"limit probe {joint} at {fraction:.6g} of nominal effort", joint_names=(joint,),
        steps=(rest, Command((drive,), name="apply torque pulse"), pulse,
               Command((JointCommand.limp(joint),), name="release torque")),
        max_speed=speed_cap, guard_policy="abort",
    )


def _recorded_pulse(run: SequenceRun) -> tuple[str, float, list[tuple[float, float]]] | None:
    """Read only the powered phase and retain the request for clipping admission."""
    from collections import defaultdict

    result = run.result
    if result is None or result.status not in ("done", "aborted"):
        return None
    if result.status == "aborted" and not result.reason.startswith(_TRAVEL_REASON):
        return None
    pulses = [(tag, records) for tag, records in result.records.items() if tag.startswith(_PULSE_TAG)]
    if len(pulses) != 1:
        return None
    tag, records = pulses[0]
    try:
        requested = float(tag.removeprefix(_PULSE_TAG))
    except ValueError:
        return None
    if not math.isfinite(requested) or requested <= 0:
        return None
    joints = {joint for _, joint, _, _ in records}
    if len(joints) != 1:
        return None
    observation = defaultdict(dict)
    for stamp, _, channel, value in records:
        if channel in ("velocity", "effort") and math.isfinite(stamp) and math.isfinite(value):
            observation[stamp][channel] = value
    pairs = [(sample["velocity"], sample["effort"]) for sample in observation.values()
             if "velocity" in sample and "effort" in sample]
    return joints.pop(), requested, pairs


def _fit_pulse(requested: float, pairs: list[tuple[float, float]]) -> tuple[float, float, int] | None:
    import numpy as np

    if len(pairs) < 10:
        return None
    speed, effort = np.asarray(pairs, dtype=float).T
    peak_speed = float(speed.max())
    low_speed = (speed > 0) & (speed <= 0.15 * peak_speed) & (effort > 0)
    if np.count_nonzero(low_speed) < 3:
        return None
    plateau = float(np.median(effort[low_speed]))
    # WHY demand clipping separately from droop: a low rung may roll off at
    # high speed while its low-speed effort still equals the command ceiling.
    if plateau >= 0.98 * requested or np.ptp(effort[low_speed]) > 0.05 * plateau:
        return None
    falling = (speed > 0.15 * peak_speed) & (effort > 0) & (effort < 0.98 * plateau)
    if np.count_nonzero(falling) < 6 or np.ptp(speed[falling]) < 0.10 * peak_speed:
        return None
    droop = plateau - float(effort[falling].min())
    if droop < 0.05 * plateau:
        return None
    slope, intercept = map(float, np.polyfit(speed[falling], effort[falling], deg=1))
    residual = effort[falling] - (slope * speed[falling] + intercept)
    if slope >= 0 or float(np.sqrt(np.mean(residual**2))) > 0.10 * droop:
        return None
    unloaded_speed = -intercept / slope
    if not math.isfinite(unloaded_speed) or unloaded_speed <= peak_speed:
        return None
    return unloaded_speed, plateau, int(np.count_nonzero(falling))


def identify_limits(rd: Any, runs: Iterable[SequenceRun]) -> JointLimitsReport:
    """Fit the stall plateau and zero-effort intercept from applied-effort observations."""
    from statistics import median

    from robot_models.results import JointLimitsReport
    from robot_msgs.trajectory import JointLimits

    joint = None
    fits = []
    for run in runs:
        pulse = _recorded_pulse(run)
        if pulse is None:
            continue
        name, requested, pairs = pulse
        if joint not in (None, name):
            return JointLimitsReport(detail="limit fitting expects recordings of one joint")
        joint = name
        fit = _fit_pulse(requested, pairs)
        if fit is not None:
            fits.append(fit)

    evidence = {"effort_reading": "applied joint effort supplied by the recorder", "direction": "positive motoring",
                "fitted_pulses": len(fits)}
    if joint is None or not fits:
        return JointLimitsReport(detail="no resolved stall plateau and torque roll-off; applied-effort telemetry is required",
                                 evidence=evidence)
    velocity = median(speed for speed, _, _ in fits)
    effort = median(torque for _, torque, _ in fits)
    if any(abs(speed - velocity) > 0.05 * velocity or abs(torque - effort) > 0.05 * effort
           for speed, torque, _ in fits):
        return JointLimitsReport(detail="measured envelopes disagree across probes", evidence=evidence)
    evidence["roll_off_samples"] = sum(count for _, _, count in fits)
    return JointLimitsReport(
        ok=True, detail="applied-effort stall plateau and extrapolated no-load speed", evidence=evidence,
        limits=JointLimits(joint_names=(joint,), max_velocity=[velocity], max_effort=[effort]),
    )


__all__ = ["identify_limits", "limit_probe_sequence", "rung_fraction"]
