"""Plan one-axis calibration experiments and fit an effective rotary servo model."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from robot_models.results import ServoModel
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.control.servo_state import ServoState
    from robot_msgs.robot import RobotConfig
    from robot_msgs.trajectory import JointTrajectory


_EXPERIMENTS = ("gravity", "friction", "chirp")
_RUN_SUFFIX = " servo ID: "
_HALF_SPAN_RAD = math.radians(20)
_EFFORT_CAP_NM = 3.0  # CAN 11 calibration tape cap
_OVERSPEED_RAD_S = 1.5  # rack experiments' output overspeed guard
_SLIDING_RAD_S = 0.03  # pendulum pipeline's measured-motion cutoff for static friction


def servo_id_sequences(
    rd: Any, config: RobotConfig, joint: str, experiments: Iterable[str] = _EXPERIMENTS
) -> tuple[JointCommandSequence, ...]:
    """Plan slow gravity passes, faster friction passes, or a position chirp on one rotary joint.

    Plans are returned in gravity, friction, chirp order. The caller starts on a referenced,
    clear joint and supports the other axes. The configured ``limits`` component takes precedence
    over the description's joint limits. With neither, the laboratory rack tape's window and
    effort cap apply.
    """
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.helpers import follow

    if joint not in config.joints.names:
        raise ValueError(f"servo identification needs a configured joint, got {joint!r}")
    selected = tuple(experiments)
    if not selected or len(set(selected)) != len(selected) or set(selected).difference(_EXPERIMENTS):
        raise ValueError(f"servo identification needs distinct experiments drawn from {_EXPERIMENTS}, got {selected}")

    limits = config.components.get("limits")
    if limits is None and callable(getattr(rd, "joint_limits", None)):
        limits = rd.joint_limits()
    center, half_span, overspeed, cap = 0.0, _HALF_SPAN_RAD, _OVERSPEED_RAD_S, _EFFORT_CAP_NM
    if limits is not None:
        axis = limits.select((joint,))
        lower = -math.inf if axis.min_position is None else float(axis.min_position[0])
        upper = math.inf if axis.max_position is None else float(axis.max_position[0])
        half_span = min(half_span, (upper - lower) / 2)
        center = max(lower + half_span, min(center, upper - half_span))
        if axis.max_velocity is not None:
            overspeed = min(overspeed, float(axis.max_velocity[0]))
        if axis.max_effort is not None:
            cap = min(cap, float(axis.max_effort[0]))
    if not math.isfinite(center) or half_span <= 0 or overspeed <= _SLIDING_RAD_S or cap <= 0:
        raise ValueError(f"{joint}: limits do not allow a powered identification sweep")

    plans = []
    for kind in (name for name in _EXPERIMENTS if name in selected):
        if kind == "chirp":
            tape = _position_chirp(joint, center, half_span, overspeed)
            steps = follow(tape, max_effort=cap, timeout=float(tape.t[-1]) + 1.0, name="position chirp")
        else:
            speed = min(0.2 if kind == "gravity" else 0.55, overspeed / 2)
            steps = _position_passes(joint, center, half_span, speed, cap)
        plans.append(JointCommandSequence(
            joint_names=(joint,), steps=tuple(steps), name=f"{joint}{_RUN_SUFFIX}{kind}",
            max_speed=overspeed, guard_policy="abort",
        ))
    return tuple(plans)


def _position_passes(joint: str, center: float, span: float, speed: float, cap: float) -> list[Command | Condition]:
    from robot_msgs.control import JointCommand
    from robot_msgs.control.primitives import Command, Condition, Elapsed

    steps = []
    for target, travel, name in ((center + span, 2 * span, "rise"),
                                 (center - span, 2 * span, "fall"),
                                 (center, span, "return")):
        steps.extend((
            Command((JointCommand.to(joint, target, speed=speed, max_effort=cap),), name=name),
            Condition((Elapsed(duration=travel / speed + 0.5),), name=name),
        ))
    return steps


def _position_chirp(joint: str, center: float, span: float, overspeed: float) -> JointTrajectory:
    import numpy as np

    from robot_msgs.trajectory import JointTrajectory

    # WHY a position chirp: the rack donor holds a roughly constant velocity amplitude while
    # frequency rises. Applied effort is measured, so a bounded position drive still excites inertia.
    start_hz, end_hz, sweep_s, hold_s = 0.5, 2.0, 10.0, 1.0
    time = np.linspace(0.0, sweep_s + hold_s, 1101)
    sweep_time = np.minimum(time, sweep_s)
    slope = (end_hz - start_hz) / sweep_s
    frequency = start_hz + slope * sweep_time
    phase = math.tau * (start_hz + 0.5 * slope * sweep_time) * sweep_time
    taper = np.minimum(np.minimum(sweep_time, sweep_s - sweep_time) / 0.5, 1.0)
    taper = 0.5 * (1.0 - np.cos(math.pi * taper))
    speed_amplitude = min(overspeed / 2, span * math.tau * start_hz)
    position = center + taper * speed_amplitude / (math.tau * frequency) * np.sin(phase)
    return JointTrajectory(t=time, joint_names=(joint,), positions=position[:, None]).with_derivatives()


def identify_servo(rd: Any, runs: Iterable[SequenceRun]) -> ServoModel:
    """Fit the measured rigid-axis model, marginalizing the unknown gravity bottom.

    The robot description is part of the skill interface. The fit uses the trace only.
    Effort is the output effort during the interval ending at its sample's timestamp.
    """
    import numpy as np

    from robot_models.results import ServoModel

    joint = None
    designs, efforts = [], []
    evidence = {}
    for run in runs:
        run_joint, separator, kind = run.name.rpartition(_RUN_SUFFIX)
        if not separator or not run_joint or kind not in _EXPERIMENTS:
            return ServoModel(ok=False, detail=f"{run.name!r}: unfamiliar servo identification run")
        if joint not in (None, run_joint):
            return ServoModel(ok=False, detail="servo identification requires records from one joint")
        if run.status != "done":
            return ServoModel(ok=False, detail=f"{run.name}: experiment ended {run.status}")
        joint = run_joint
        data = _measured_intervals(run.states, joint)
        if data is None:
            return ServoModel(ok=False, detail=f"{run.name}: missing position, velocity or effort samples")
        design, effort = data
        designs.append(design)
        efforts.append(effort)
        evidence[kind] = evidence.get(kind, 0) + len(effort)

    if not designs:
        return ServoModel(ok=False, detail="servo identification needs recorded experiments")
    design = np.vstack(designs)
    effort = np.concatenate(efforts)
    summary = {"joint": joint, "sliding_samples": evidence}
    if not (np.any(design[:, 1] > 0) and np.any(design[:, 1] < 0)):
        return ServoModel(ok=False, detail="recordings need sliding motion in both directions", evidence=summary)
    fitted, _, rank, _ = np.linalg.lstsq(design, effort, rcond=None)
    if rank < design.shape[1]:
        return ServoModel(ok=False, detail="recordings cannot separate inertia, friction and gravity", evidence=summary)

    inertia, damping, coulomb, sine, cosine = map(float, fitted)
    summary["effort_residual_rms_nm"] = float(np.sqrt(np.mean((design @ fitted - effort) ** 2)))
    if inertia <= 0 or damping < 0 or coulomb < 0:
        return ServoModel(ok=False, detail="recordings give non-physical servo coefficients", evidence=summary)
    return ServoModel(
        ok=True, detail="measured rigid-axis inverse dynamics", evidence=summary,
        armature_kg_m2=inertia, damping_nm_s_per_rad=damping,
        frictionloss_nm=coulomb, gravity_nm=math.hypot(sine, cosine),
    )


def _measured_intervals(states: Sequence[ServoState], joint: str) -> tuple[np.ndarray, np.ndarray] | None:
    import numpy as np

    rows = []
    for state in states:
        if joint not in state.name or state.velocity is None or state.effort is None:
            return None
        index = state.name.index(joint)
        rows.append((state.header.stamp, state.position[index], state.velocity[index], state.effort[index]))
    if len(rows) < 2:
        return None
    samples = np.asarray(rows, dtype=float)
    stamps, position, velocity, effort = samples.T
    elapsed = np.diff(stamps)
    finite = np.isfinite(samples).all(axis=1)
    # WHY use only measured sliding intervals: static friction can take any value within
    # its band, so a row that straddles sticking cannot identify the sliding Coulomb level.
    sliding = ((np.signbit(velocity[1:]) == np.signbit(velocity[:-1])) &
               (np.minimum(np.abs(velocity[1:]), np.abs(velocity[:-1])) > _SLIDING_RAD_S))
    keep = finite[1:] & finite[:-1] & (elapsed > 0) & sliding
    q = (position[1:][keep] + position[:-1][keep]) / 2
    speed = (velocity[1:][keep] + velocity[:-1][keep]) / 2
    acceleration = np.diff(velocity)[keep] / elapsed[keep]
    # G sin(q - q_bottom) = sine sin(q) + cosine cos(q).
    design = np.column_stack((acceleration, speed, np.sign(speed), np.sin(q), np.cos(q)))
    return design, effort[1:][keep]


__all__ = ["servo_id_sequences", "identify_servo"]
