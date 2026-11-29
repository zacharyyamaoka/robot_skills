"""Probe lost motion where the output can stay still during a gear reversal."""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import median
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import BacklashModel
    from robot_msgs.control import JointCommandSequence, SequenceRun


# The CAN 11 rack probe uses a short, slow stroke and stays below the
# output's static friction. Its link-side witness verifies that regime in sim.
_HALF_STROKE_RAD = 0.033
_SPEED_RAD_S = 0.025
_EFFORT_CAP_NM = 0.36
_SETTLE_S = 0.35
_FLANK_EFFORT_NM = 0.04
_EFFORT_TAG = "backlash flank effort"


def backlash_sequence(rd: Any, config: Any, joint: str) -> JointCommandSequence:
    """Return the single-joint probe, starting at a low-load posture."""
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, Elapsed, Record

    if joint not in config.joints.names:
        raise ValueError(f"Backlash probe: {joint!r} is absent from the joint table")
    spec = getattr(rd, "joints", {}).get(joint)
    velocity_limit = getattr(spec, "velocity", None)
    effort_limit = getattr(spec, "effort", None)
    speed = _SPEED_RAD_S if velocity_limit is None else min(float(velocity_limit), _SPEED_RAD_S)
    effort = _EFFORT_CAP_NM if effort_limit is None else min(float(effort_limit), _EFFORT_CAP_NM)
    if not math.isfinite(speed) or speed <= 0 or not math.isfinite(effort) or effort <= _FLANK_EFFORT_NM:
        raise ValueError(f"Backlash probe: {joint!r} needs positive speed and enough effort to witness both flanks")

    steps = []
    for name, distance in (
        ("Seat positive flank", _HALF_STROKE_RAD),
        ("Sweep negative", -2 * _HALF_STROKE_RAD),
        ("Sweep positive", 2 * _HALF_STROKE_RAD),
    ):
        steps.append(Command((JointCommand.move_by(joint, distance, speed=speed, max_effort=effort),), name=name))
        steps.append(Condition(
            (Elapsed(duration=abs(distance) / speed + _SETTLE_S),),
            sample=Record(joint, _EFFORT_TAG, channel="effort"),
            name=f"{name} measurements",
        ))
    return JointCommandSequence(name=f"Probe backlash on {joint}", joint_names=(joint,), steps=tuple(steps))


def identify_backlash(rd: Any, runs: Sequence[SequenceRun]) -> BacklashModel:
    """Measure the motor-side gap from complete flank reversals in one joint's recording.

    B0 also represents a recording with no observable crossing. Establish that
    the output is stationary before interpreting B1 as a mechanical dead band.
    """
    from robot_models.results import BacklashModel

    widths = []
    measured_joint = None
    for run in runs:
        if run.status != "done" or not run.states:
            continue
        # WHY record the probe joint: servo states can contain the entire arm.
        # Older, single-axis recordings identify their joint by the state itself.
        samples = () if run.result is None else run.result.records.get(_EFFORT_TAG, ())
        joints = {value[1] for value in samples} if samples else set(run.states[0].name)
        if len(joints) != 1:
            raise ValueError("Backlash identification requires an unambiguous probe joint")
        joint, = joints
        if measured_joint is not None and measured_joint != joint:
            raise ValueError("Backlash identification cannot combine different joints")
        measured_joint = joint

        prior_flank = 0
        prior_position = 0.0
        unloaded = False
        for state in run.states:
            if state.effort is None or joint not in state.name:
                prior_flank = 0
                unloaded = False
                continue
            index = state.name.index(joint)
            effort = float(state.effort[index])
            position = float(state.position[index])
            if not (math.isfinite(effort) and math.isfinite(position)):
                prior_flank = 0
                unloaded = False
                continue
            if abs(effort) <= _FLANK_EFFORT_NM:
                unloaded = True
                continue
            flank = 1 if effort > 0 else -1
            # WHY require unloaded samples: a direct sign change does not
            # establish a measured free-travel interval between engaged teeth.
            if unloaded and prior_flank == -flank and flank * (position - prior_position) > 0:
                widths.append(abs(position - prior_position))
            prior_flank, prior_position, unloaded = flank, position, False

    return BacklashModel("B1", median(widths)) if widths else BacklashModel()
