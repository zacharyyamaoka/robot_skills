"""The Home skill type: robot copy in, a JointCommandSequence out. The sequence itself defines the zero, so the run's result is the
homing result.

    home = Home.for_robot(rd, config, parameters)        # HomePendulumBottom for a joint hanging under gravity with no stops
    sequence = home(rd, config, parameters)              # data: a robot_msgs JointCommandSequence (pure, byte-identical per input)
    run = run_sequence(hw, sequence)                     # robot_msgs.control's one generic executor, on any backend
    result = homing_result(run.result)                   # HomingResult(homed, detail, evidence, zero)

WHY a sequence and no plan wrapper (Zach, Daily Note 2026-11-28, relayed by the Homing Skill track): a skill returns a
JointCommandSequence directly; what the sequence cannot say goes into robot_msgs' sequence vocabulary (here the `ZeroCrossing`
primitive, which measures the zero, cross-checks it and defines it, or refuses and aborts naming why), never beside it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .homing_result import HomingResult
from .skill import Skill

if TYPE_CHECKING:
    from robot_models.homing.types import StopMap
    from robot_msgs.control import JointCommandSequence


class Home(Skill["JointCommandSequence"]):
    """The Home type: `__call__(description, config, parameters=None) -> JointCommandSequence`, a sequence that ends by defining
    each joint's zero (or aborts, naming why), and `for_robot(description, config, parameters=None)`."""


def _stop_map(hardstops: Mapping[str, Any]) -> StopMap:
    from robot_models.homing.types import StopMap, StopSide

    stops = []
    source = "hard-stop measures before the define"
    for joint, report in hardstops.items():
        span = getattr(report, "span", math.nan)
        side = getattr(report, "side", None)
        if math.isfinite(span):
            stops.extend(
                StopSide(joint, side, report.mean + side * span / 2, basis="measured", source=source)
                for side in (-1, 1)
            )
        elif side in (-1, 1):
            stops.append(StopSide(joint, side, report.mean, basis="measured", source=source))
        # WHY skip a legacy report without polarity: a positive joint angle can be a lower stop.
    return StopMap(tuple(stops), source=source)


def homing_result(result: Any) -> HomingResult:
    """Summarize the controller's measured stops and zero crossings against the completed run."""
    if result is None:
        return HomingResult(False, "no result: the sequence never ran", MappingProxyType({}))
    zeros = dict(getattr(result, "zeros", {}) or {})
    hardstops = dict(getattr(result, "hardstops", {}) or {})
    evidence = MappingProxyType({
        "status": result.status,
        "reason": result.reason,
        "zeros": MappingProxyType(zeros),
        "hardstops": MappingProxyType(hardstops),
    })
    stops = _stop_map(hardstops) if hardstops else None
    if result.status != "done":
        return HomingResult(False, f"not homed: the sequence ended {result.status}: {result.reason}",
                            evidence, stops=stops)
    if not zeros and not hardstops:
        return HomingResult(False, "not homed: the sequence measured no zero or hard stop", evidence)
    reports = (*zeros.items(), *hardstops.items())
    undefined = sorted({joint for joint, report in reports if report.defined is None})
    if undefined:
        return HomingResult(False, f"not homed: a reference was measured but not defined on {undefined}",
                            evidence, stops=stops)
    words = [
        f"{joint} at {math.degrees(report.zero):+.3f} deg now reads {math.degrees(report.defined):+g} deg"
        for joint, report in zeros.items()
    ]
    words.extend(
        f"{joint} stop reference at {math.degrees(report.mean):+.3f} deg now reads {math.degrees(report.defined):+g} deg"
        for joint, report in hardstops.items()
    )
    zero = MappingProxyType({joint: float(report.zero) for joint, report in zeros.items()})
    return HomingResult(True, f"homed: {', '.join(words)}", evidence, zero, stops)


__all__ = ["Home", "homing_result"]
