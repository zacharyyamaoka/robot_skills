"""Calibrate a robot as two pure functions: the excitation it should play, and the fit of what it measured.

    from robot_msgs.control import run_sequence
    from robot_skills import calibration_sequence, identify
    sequences = calibration_sequence(rd)                                  # data: one JointCommandSequence per excitation run
    runs = {s.name: run_sequence(hw, s).states for s in sequences}        # the one generic executor, on whatever backend
    result = identify(rd, runs, fit=..., score=...)                       # CalibrationResult(parameters, score, evidence, ok)

WHY skills and not a twin verb (Zach, Daily Note 2026-11-28, "## APi feedback"): "why would we be calling calibrate on twin? Twin almost
seems like just a static description... it holds the data... robot skills live above the hardware interface. Everything we want to have
the robot do is basically a robot skill (and that's what makes it so easy to compose afterwards)."

WHY pure, with no HardwareInterface anywhere in this package (Zach, the same note, right after): "it doesn't feel functional to pass in a
hardware thing... All of our skills basically will output a static description, they output like a policy and then we pass that to the
controllers or directly to the hardware interface... So all the skills become like these pure functional things, very lightweight. They
don't need to know about the hardware interface. So the calibration skill should... output a joint command sequence, which we pass the
joint command controller... What we lose here is the ability to dynamically change but that is exactly the entire point. If you want
behavioral changes at the top level, that's the behavior tree... lower level behavior, that's why I have the joint controller. This is a
classic tiered architecture." Running is not a skill: robot_msgs.control.run_sequence (a JointCommandController ticked on a
HardwareInterface) plays the sequences; tests/test_calibrate.py holds the package free of any HardwareInterface by AST.

The math stays sim2real's: calibration_sequence asks sim2real for the planned runs (imported lazily, only when called), and identify
runs the fit and the score it is handed. robot_skills -> sim2real is the only arrow, and only at call time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from .calibration_result import CalibrationResult


def calibration_sequence(rd: Any, config: Any = None) -> tuple[Any, ...]:
    """`rd`'s excitation runs as robot_msgs JointCommandSequences, one per run, in run-name order (a tuple: each run starts from its
    own pose under its own board settings, and a fit splits runs by name, so one sequence cannot hold the schedule). Joint names and
    caps come from the description; the runs from sim2real's planned schedule. Pure: the same `rd` gives byte-identical sequences.

    `rd`: a sim2real Description or RobotTwin (the pendulum tracer today). `config`: reserved (sim2real refuses any but None)."""
    from sim2real.calibration.sequence import excitation_sequences  # noqa: PLC0415  WHY lazy: the arrow points here -> sim2real only

    return tuple(excitation_sequences(rd, config))


def identify(
    rd: Any,
    runs: Mapping[str, Sequence[Any]],
    *,
    fit: Callable[[Any], Any] | None = None,
    score: Callable[[Any, Any], Any] | None = None,
    sensors: Callable[[Mapping[str, Sequence[Any]]], Any] | None = None,
) -> CalibrationResult:
    """Fit `runs` ({run name: the ServoStates it read, GroundTruth on a simulator}) and score the fit. Touches no robot.

    `sensors(runs)`: what the sensors would have reported (a simulated world's sensor noise; None on real hardware, whose states are
    already what its sensors said) -> the records the fit reads. `fit(records)` -> parameters: sim2real's routines, required (the fit
    is never re-implemented here). `score(parameters, records)` -> a score; `ok` is its `passed` (or `ok`) when it has one, else
    bool(score). Without `score` the result is unscored: score None, ok False."""
    if fit is None:
        raise TypeError(
            "identify needs fit=<fit(records) -> parameters>: sim2real's routines, passed in (RobotTwin.calibrate passes its runner's), "
            "never re-implemented by the skill"
        )
    if not runs:
        raise ValueError(f"identify needs at least one recorded run for {getattr(rd, 'id', rd)!r}")
    frozen = MappingProxyType({str(name): tuple(states) for name, states in runs.items()})
    records = frozen if sensors is None else sensors(frozen)
    parameters = fit(records)
    scored = None if score is None else score(parameters, records)
    evidence = MappingProxyType({
        "runs": tuple(frozen),
        "states": MappingProxyType({name: len(states) for name, states in frozen.items()}),
        "sensors": "modelled (a simulated world's)" if sensors is not None else "as recorded",
        "scored": score is not None,
    })
    return CalibrationResult(parameters, scored, evidence, _verdict(scored) if score is not None else False)


def _verdict(score: Any) -> bool:
    for name in ("passed", "ok"):
        value = getattr(score, name, None)
        if isinstance(value, bool):
            return value
    if isinstance(score, Mapping):
        for name in ("passed", "ok"):
            if isinstance(score.get(name), bool):
                return score[name]
    return bool(score)


__all__ = ["CalibrationResult", "calibration_sequence", "identify"]
