"""Plan one opening, approach, close and lift for a joint-driven claw."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import GraspResult
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.manipulation import GraspPose
    from robot_msgs.robot import RobotConfig
    from robot_msgs.vision import Sighting


_CLOSE = "grasp:close"
_LIFT = "grasp:lift"
_SLIP_REASON = "grasp slip after close"
_BAM_BASE_EFFORT_NM = {"revolute_3": 12.0, "revolute_6": 12.0, "revolute_7": 12.0}


def grasp_sequence(
    rd: Any,
    config: RobotConfig,
    sighting: Sighting,
    item: GraspPose,
    *,
    parameters: Mapping[str, Any] | None = None,
) -> JointCommandSequence:
    """Plan one grasp from an already admitted sighting and referenced joints.

    The copy supplies pure `solve_ik(Pose) -> {joint: target}` for the arm,
    optional `gravity_effort(targets)`, and the claw's calibration and jaw
    reach. `claw_joint` names a nonstandard claw. A copy may contain just
    the arm or just the claw for separate validation. The caller owns
    workspace clearance and sighting age because it has the planning clock.
    """
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Condition, Drift, Elapsed, FailWhen

    _check_sighting(sighting, item)
    settings = parameters or {}
    names = tuple(config.joints.names)
    if not names:
        raise ValueError("grasp requires configured joints")
    claw = _claw_joint(rd, names)
    arm = tuple(name for name in names if name != claw)
    limits = config.components.get("limits")
    if limits is None and callable(getattr(rd, "joint_limits", None)):
        limits = rd.joint_limits()

    opening, closing, after_close, watches, final_records = (), (), (), (), ()
    if claw is not None:
        opening, closing = _claw_steps(rd, claw, item, settings, limits)
        # WHY watch from the measured close: the perceived width only plans
        # clearance. The actual obstruction can be wider or narrower.
        watches = (FailWhen(Drift(claw, max=math.radians(5)), _SLIP_REASON),)
        after_close = (Elapsed(duration=0.70),)
        final_records = _read_jaw(claw, _LIFT)

    approach, lift_command, lift_reached = (), (), ()
    if arm:
        hover, descend, lift = _arm_steps(rd, arm, item, settings, limits)
        approach = (*hover, *descend)
        lift_command, lift_reached = (lift[0],), (lift[1],)

    steps = (*opening, *approach, *closing, *lift_command, Condition(
        (*lift_reached, *after_close), fail=watches, record=final_records, name="lift and verify grasp",
    ))
    return JointCommandSequence(name="grasp and lift", joint_names=names, steps=steps)


def _check_sighting(sighting: Sighting, item: GraspPose) -> None:
    if item.header.frame_id != sighting.base_frame:
        raise ValueError("grasp pose and sighting must use the same base frame")
    if not item.object_id or not any(row.get("id") == item.object_id for row in sighting.items):
        raise ValueError("grasp item is absent from the sighting")


def _claw_joint(rd: Any, names: tuple[str, ...]) -> str | None:
    named = getattr(rd, "claw_joint", None)
    if named is not None:
        return named if named in names else None
    for name in ("claw", "revolute_5"):
        if name in names:
            return name
    return names[0] if len(names) == 1 and getattr(rd, "claw_calibration", None) is not None else None


def _jaw_geometry(rd: Any) -> tuple[float, float, float, float]:
    calibration = getattr(rd, "claw_calibration", None)
    values = (
        getattr(calibration, "closed_stop_rad", None), getattr(calibration, "open_stop_rad", None),
        getattr(calibration, "pad_mm", None), getattr(rd, "jaw_reach_m", None),
    )
    if not getattr(calibration, "ok", False) or any(value is None for value in values):
        raise ValueError("grasp requires calibrated claw stops, pad thickness, and jaw reach")
    closed, opened, pad_mm, reach = map(float, values)
    if not all(map(math.isfinite, (closed, opened, pad_mm, reach))) or not (
        0 < opened - closed <= math.pi / 2 and reach > 0 and 0 <= 0.002 * pad_mm < reach * math.sin(opened - closed)
    ):
        raise ValueError("claw calibration has no monotonic usable opening")
    return closed, opened, 0.002 * pad_mm, reach


def _claw_steps(rd, joint, item, settings, limits):
    from robot_msgs.control import JointCommand
    from robot_msgs.control.primitives import Command, Condition, EffortStall, Reached

    closed, opened, pads, reach = _jaw_geometry(rd)
    max_gap = reach * math.sin(opened - closed) - pads
    width = item.pre_grasp_width
    if width is None:
        width = min(max_gap, item.width + 0.040)  # Donor's 20 mm side clearance.
    if not item.width < width <= max_gap:
        raise ValueError("the calibrated claw cannot open with clearance for this grasp")
    open_target = closed + math.asin(min(1.0, (width + pads) / reach))
    speed, open_cap = _bounded_move(joint, open_target, 0.70, 0.15, limits)
    _, close_cap = _bounded_move(joint, None, speed, float(settings.get("claw_close_effort_nm", 0.12)), limits)
    opening = (
        Command((JointCommand.to(joint, open_target, speed=speed, max_effort=open_cap),), name="open for approach"),
        Condition((Reached(joints=(joint,), tolerance=0.006, speed=0.025),), name="verify claw opening"),
    )
    closing = (
        Command((JointCommand.at_velocity(joint, -speed, max_effort=close_cap),), name="seek claw closure"),
        Condition((EffortStall(joint=joint, effort=close_cap / 2, speed=0.035, dwell=0.08),),
                  timeout=(opened - closed) / speed + 0.8, record=_read_jaw(joint, _CLOSE), name="record claw stall"),
        # WHY use bounded holding effort after contact: a continuing velocity
        # ramp would accumulate position lead throughout the lift.
        Command((JointCommand.effort(joint, -close_cap, max_effort=close_cap),), name="hold grasp"),
    )
    return opening, closing


def _read_jaw(joint, prefix):
    from robot_msgs.control.primitives import Record

    return (Record(joint, prefix + ":angle"), Record(joint, prefix + ":effort", channel="effort"))


def _arm_steps(rd, names, item, settings, limits):
    from robot_msgs.control import JointCommand
    from robot_msgs.control.primitives import Command, Condition, Reached
    from robot_msgs.geometry import Pose

    solve = getattr(rd, "solve_ik", None)
    if not callable(solve):
        raise ValueError("grasp requires nominal arm inverse kinematics")
    offset = float(settings.get("hover_offset_m", 0.050))  # Donor's final approach and lift length.
    direction = tuple(map(float, settings.get("approach_up", (0.0, 0.0, 1.0))))
    if not math.isfinite(offset) or offset <= 0 or len(direction) != 3 or not math.isclose(math.hypot(*direction), 1.0):
        raise ValueError("grasp requires a positive hover offset and a unit approach direction in the base frame")
    raised = item.pose.to_matrix()
    for axis, component in enumerate(direction):
        raised[axis, 3] += offset * component
    hover = solve(Pose.from_matrix(raised))
    descent = solve(item.pose)
    gravity = getattr(rd, "gravity_effort", None)

    def leg(title, target):
        positions = {name: float(target[name]) for name in names}
        efforts = gravity(positions) if callable(gravity) else {}
        commands = []
        for name, position in positions.items():
            speed, cap = _bounded_move(name, position, 0.08, _BAM_BASE_EFFORT_NM.get(name, 0.8), limits)
            feedforward = float(efforts.get(name, 0.0))
            if not math.isfinite(feedforward) or abs(feedforward) > cap:
                raise ValueError(f"{name}: grasp gravity effort exceeds its command bound")
            commands.append(JointCommand.to(name, position, speed=speed, max_effort=cap,
                                            feedforward_effort=feedforward, stiffness=180.0, damping=3.0))
        return Command(tuple(commands), name=title), Reached(joints=names, tolerance=0.012, speed=0.045)

    hover_command, hover_reached = leg("move to grasp hover", hover)
    descend_command, descend_reached = leg("descend to grasp", descent)
    return (
        (hover_command, Condition((hover_reached,), name="verify grasp hover")),
        (descend_command, Condition((descend_reached,), name="verify grasp descent")),
        leg("lift from grasp", hover),
    )


def _bounded_move(joint, position, speed, cap, limits):
    if position is not None and not math.isfinite(position):
        raise ValueError(f"{joint}: grasp target must be finite")
    if limits is not None:
        bounds = limits.select((joint,))
        lower = -math.inf if bounds.min_position is None else float(bounds.min_position[0])
        upper = math.inf if bounds.max_position is None else float(bounds.max_position[0])
        if position is not None and not lower <= position <= upper:
            raise ValueError(f"{joint}: grasp target lies outside configured travel")
        if bounds.max_velocity is not None:
            speed = min(speed, float(bounds.max_velocity[0]))
        if bounds.max_effort is not None:
            cap = min(cap, float(bounds.max_effort[0]))
    if not (math.isfinite(speed) and math.isfinite(cap) and speed > 0 and cap > 0):
        raise ValueError(f"{joint}: grasp requires a finite positive speed and effort cap")
    return speed, cap


def identify_grasp(rd: Any, run: SequenceRun) -> GraspResult:
    """Identify obstruction, empty closure or slip from measured jaw records; held / empty is robot_grasp_success.grasp_ok's."""
    from robot_models.results import GraspResult

    result = run.result
    records = {} if result is None else result.records
    if not records.get(_CLOSE + ":angle"):
        return GraspResult(detail="no measured claw closure")
    try:
        closed, opened, pads, reach = _jaw_geometry(rd)
    except ValueError as error:
        return GraspResult(detail=str(error))

    def gap_mm(angle):
        if not closed - 0.006 <= angle <= opened + 0.006:
            return None
        return max(0.0, 1000.0 * (reach * math.sin(angle - closed) - pads))

    def reading(prefix):
        group = [records.get(prefix + suffix, ()) for suffix in (":angle", ":effort")]
        if not all(len(samples) == 1 for samples in group):
            return None
        angle, effort = (samples[0] for samples in group)
        if angle[:2] != effort[:2] or not all(math.isfinite(row[3]) for row in (angle, effort)):
            return None
        gap = gap_mm(angle[3])
        return None if gap is None else (angle[1], gap, effort[3])

    closure, lift = reading(_CLOSE), reading(_LIFT)
    if closure is None or closure[2] >= 0:
        return GraspResult(detail="no measured closing effort on the obstruction")
    joint, closed_gap, closing_effort = closure
    evidence = {"claw_joint": joint, "closed_gap_mm": closed_gap, "closing_effort_nm": closing_effort}
    if result.reason.endswith(_SLIP_REASON):
        state = run.states[-1] if run.states else None
        gap = gap_mm(float(state.position[state.name.index(joint)])) if state is not None and joint in state.name else None
        return GraspResult(slip=True, gap_mm=gap, detail=result.reason, evidence=evidence)
    if run.status != "done" or result.status != "done" or lift is None or lift[0] != joint or lift[2] >= 0:
        return GraspResult(detail=result.reason or "no completed lift with measured holding effort", evidence=evidence)
    _, gap, hold = lift
    evidence["holding_effort_nm"] = hold
    # WHY robot_grasp_success decides (2026-12-01 as bam_grasp_success, one grasp judge): this skill only turns its jaw records into the component's units -
    # gaps as fractions of the calibrated span, driven to the closed stop (the seek closes at velocity: its command is 0) - and acts
    # on the Verdicts at the close and after the lift; held only when both say so.
    try:
        gs = _grasp_success()
    except ImportError as error:
        return GraspResult(detail=f"robot_grasp_success not importable ({error}): no grasp judge", evidence=evidence)
    span_mm = 1000.0 * (reach * math.sin(opened - closed) - pads)
    verdicts = {phase: gs.grasp_ok(gs.GraspState(phase, claw=gs.ClawReading(fraction=at_mm / span_mm, commanded_fraction=0.0)))
                for phase, at_mm in (("closed", closed_gap), ("lifted", gap))}
    evidence["grasp_success"] = {phase: {"ok": bool(v.ok), "probability": float(v.probability), "reason": v.reason,
                                         "detector": v.detector} for phase, v in verdicts.items()}
    held = all(v.ok for v in verdicts.values())
    detail = "item held" if held else next(v.reason for v in verdicts.values() if not v.ok)
    return GraspResult(ok=held, held=held, gap_mm=gap, detail=detail, evidence=evidence)


def _grasp_success():
    """robot_grasp_success - the one grasp judge and THE successful-pick definition (its own repo since 2026-12-12) -
    installed, else beside this repo (bam_ws/src/core/robot_grasp_success, or ~/robot_grasp_success), else the old
    bam_grasp_success name from bam_ws's src/dev (a pinned copy of it). WHY not a dependency: this core keeps its
    runtime dependencies to what every skill needs; the judge is numpy + robot_msgs and loaded where it lives."""
    import importlib
    import sys
    from pathlib import Path

    try:
        return importlib.import_module("robot_grasp_success")
    except ImportError:
        root = Path(__file__).resolve().parents[5]
        for source in (root.parent / "robot_grasp_success" / "src", Path.home() / "robot_grasp_success" / "src"):
            if (source / "robot_grasp_success" / "__init__.py").exists():
                if str(source) not in sys.path:
                    sys.path.insert(0, str(source))
                return importlib.import_module("robot_grasp_success")
        for source in (root.parent.parent / "dev" / "bam_grasp_success", Path.home() / "bam_ws" / "src" / "dev" / "bam_grasp_success"):
            if (source / "bam_grasp_success" / "__init__.py").exists():
                if str(source) not in sys.path:
                    sys.path.insert(0, str(source))
                return importlib.import_module("bam_grasp_success")
        raise


__all__ = ["grasp_sequence", "identify_grasp"]
