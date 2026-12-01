"""Plan a standstill heat pulse and fit the winding's two-pole thermal response."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy import ndarray

    from robot_models.results import ThermalModel
    from robot_msgs.control import JointCommandSequence, ServoCommand
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


# Standstill excitation and cooldown from the rack donor's default tape (bff6c090c).
_HEAT_CURRENT_A = 1.0
_HEAT_SECONDS = 60.0
_COOL_SECONDS = 120.0


def thermal_sequence(rd: Any, config: RobotConfig, joint: str) -> JointCommandSequence:
    """Heat one joint below its specified winding cutoff, then cool with current off."""
    from robot_msgs.control import JointCommandSequence, helpers
    from robot_msgs.control.primitives import Above, Below, Condition, Delay, FailWhen

    if joint not in config.joints.names:
        raise ValueError(f"thermal identification: unknown joint {joint!r}")
    cutoff_c = float(rd.max_winding_c)
    guard = FailWhen(Above(joint, "temperature", cutoff_c), f"{joint}: winding temperature exceeded {cutoff_c:g} °C")
    # WHY require a reading before enabling heat: Above alone is false when the
    # temperature channel has no sample.
    baseline = Condition(
        (Below(joint, "temperature", cutoff_c),),
        fail=(guard,),
        name=f"{joint}: winding temperature required below cutoff",
    )
    return JointCommandSequence(
        name=f"thermal identification: {joint}",
        joint_names=(joint,),
        steps=(
            baseline,
            *helpers.heat(joint, _HEAT_CURRENT_A, duration=_HEAT_SECONDS, fail=(guard,)),
            Delay(_COOL_SECONDS, name=f"{joint}: cool with current off"),
        ),
    )


def identify_thermal(rd: Any, runs: Iterable[tuple[Sequence[ServoCommand], SequenceRun]]) -> ThermalModel:
    """Identify one joint from aligned (commands, run) heat and cooldown records.

    The caller must know that the logged command current was applied unchanged
    and that ServoState.temperature measures the winding. Each command is
    applied immediately after the state with the same clock stamp and held
    until the next one. The synthetic heat adapter satisfies this contract.
    """
    import numpy as np

    from robot_models.results import ThermalModel

    try:
        resistance_ohm = float(rd.resistance_line_to_line)
        if not math.isfinite(resistance_ohm) or resistance_ohm <= 0:
            raise ValueError("nominal line-to-line resistance must be positive and finite")
        records = tuple(runs)
        if not records:
            raise ValueError("at least one completed heat and cooldown recording is required")
        joints = {
            name
            for commands, _ in records
            for command in commands
            if command.d_axis_current is not None
            for name, current in zip(command.name, command.d_axis_current, strict=True)
            if current > 0.0
        }
        if len(joints) != 1:
            raise ValueError("the recordings must heat exactly one joint")
        joint = joints.pop()
        # Phase resistance is half the line-to-line value. For phase-amplitude
        # current, three-phase copper loss is 1.5 R_phase I².
        watts_per_amp_squared = 0.75 * resistance_ohm
        traces = [_thermal_trace(joint, commands, run, watts_per_amp_squared) for commands, run in records]
        sample_period_s = traces[0][0]
        if not all(math.isclose(period, sample_period_s, rel_tol=0.001) for period, _, _ in traces):
            raise ValueError("all recordings must have the same sample period")

        designs, targets = zip(*(_pole_equations(winding, power) for _, winding, power in traces))
        design = np.vstack(designs)
        target = np.concatenate(targets)
        scales = np.linalg.norm(design, axis=0)
        if np.any(scales == 0):
            raise ValueError("the heat and cooldown did not excite both thermal poles")
        scaled_fit, _, rank, _ = np.linalg.lstsq(design / scales, target, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("the heat and cooldown did not distinguish both thermal poles")
        coefficients = scaled_fit / scales
        resistance, time_constants = _physical_fit(coefficients, sample_period_s)
    except (AttributeError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        return ThermalModel(detail=f"thermal identification: {error}")

    residuals = design @ coefficients - target
    return ThermalModel(
        ok=True,
        detail="Winding response fitted from heat and cooldown.",
        thermal_resistance_k_per_w=resistance,
        thermal_time_constant_s=time_constants[-1],
        evidence={
            "joint": joint,
            "recordings": len(records),
            "sample_period_s": sample_period_s,
            "time_constants_s": time_constants,
            "one_step_rms_c": float(np.sqrt(np.mean(residuals**2))),
            "commanded_current_dose_a2s": sum(
                float(power.sum()) * period / watts_per_amp_squared for period, _, power in traces
            ),
            "current_source": "ServoCommand.d_axis_current; caller verifies it was applied unchanged",
            "temperature_source": "ServoState.temperature; caller verifies it measures the winding",
            # WHY leave the typed burst budget empty: the measured pulse dose
            # is not stock robot_thermal_performance's capacity above a cited continuous
            # rating, nor does the winding-only record bound board temperature.
            "burst_budget_detail": "Requires a cited drive burst rule and verified winding, board and applied-current telemetry.",
        },
    )


def _thermal_trace(
    joint: str, commands: Sequence[ServoCommand], run: SequenceRun, watts_per_amp_squared: float,
) -> tuple[float, ndarray, ndarray]:
    import numpy as np

    if run.status != "done":
        raise ValueError(f"heat and cooldown recording ended with status {run.status!r}")
    if len(commands) < 5 or len(run.states) != len(commands) + 1:
        raise ValueError("require at least five command and state pairs plus the last measured state")
    times = np.array([state.header.stamp for state in run.states], dtype=float)
    intervals = np.diff(times)
    period = float(np.median(intervals))
    if (
        not np.all(np.isfinite(intervals))
        or np.any(intervals <= 0.0)
        or not np.allclose(intervals, period, rtol=0.001, atol=0.0)
    ):
        raise ValueError("require strictly increasing, evenly spaced temperature samples")
    command_times = np.array([command.header.stamp for command in commands], dtype=float)
    if not np.allclose(command_times, times[:-1], rtol=0.0, atol=0.001 * period):
        raise ValueError("current commands do not align with the temperature sample clock")

    currents = np.zeros(len(commands))
    for index, command in enumerate(commands):
        joint_index = command.name.index(joint)
        if command.d_axis_current is not None:
            current = float(command.d_axis_current[joint_index])
            if not math.isnan(current):  # NaN is the inactive row in ServoCommand.
                currents[index] = current
    if not np.any(currents > 0) or currents[-1] != 0:
        raise ValueError("require a heating pulse followed by a current-off cooldown")
    if any(state.temperature is None for state in run.states):
        raise ValueError(f"{joint}: missing winding-temperature observations")
    winding_c = np.array([state.temperature[state.name.index(joint)] for state in run.states], dtype=float)
    if not np.isfinite(winding_c).all():
        raise ValueError(f"{joint}: non-finite winding-temperature observations")
    return period, winding_c, watts_per_amp_squared * currents**2


def _pole_equations(winding_c: ndarray, power_w: ndarray) -> tuple[ndarray, ndarray]:
    import numpy as np

    # A zero-order-hold two-state RC network has a second-order recurrence.
    # Fit first differences for conditioning when the two adjacent temperature
    # columns are almost the same. Remove each trial's ambient intercept.
    changes = np.diff(winding_c)
    features = np.column_stack((winding_c[1:-1], changes[:-1], power_w[1:], np.diff(power_w)))
    next_change = changes[1:]
    return features - features.mean(axis=0), next_change - next_change.mean()


def _physical_fit(coefficients: ndarray, period: float) -> tuple[float, tuple[float, float]]:
    import numpy as np

    alpha, beta, gain, direct = map(float, coefficients)
    pole_sum = 1.0 + alpha + beta
    discriminant = pole_sum**2 - 4.0 * beta
    if alpha >= 0 or gain <= 0 or discriminant <= 0 or not np.isfinite(coefficients).all():
        raise ValueError("the winding response does not fit a passive two-node network")
    slow_pole = (pole_sum + math.sqrt(discriminant)) / 2.0
    if not 0 < slow_pole < 1:
        raise ValueError("the winding response has an unstable slow thermal pole")
    fast_pole = beta / slow_pole
    first_impulse = gain + direct
    second_impulse = pole_sum * first_impulse - direct
    # A passive, collocated heat input and winding measurement have positive
    # modal contributions. This also rejects fits with an unobserved pole.
    if not (0 < fast_pole < slow_pole and fast_pole * first_impulse < second_impulse < slow_pole * first_impulse):
        raise ValueError("the two thermal poles do not give a passive winding response")
    resistance = -gain / alpha
    time_constants = (-period / math.log(fast_pole), -period / math.log(slow_pole))
    if not all(math.isfinite(value) for value in (resistance, *time_constants)):
        raise ValueError("the fitted thermal resistance or time constant is non-finite")
    return resistance, time_constants


__all__ = ["identify_thermal", "thermal_sequence"]
