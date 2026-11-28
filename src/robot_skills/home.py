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

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .homing_result import HomingResult
from .skill import Skill

if TYPE_CHECKING:
    from robot_msgs.control import JointCommandSequence


class Home(Skill["JointCommandSequence"]):
    """The Home type: `__call__(description, config, parameters=None) -> JointCommandSequence`, a sequence that ends by defining
    each joint's zero (or aborts, naming why), and `for_robot(description, config, parameters=None)`."""


def homing_result(result: Any) -> HomingResult:
    """A run's `JointCommandResult` (robot_msgs) as a HomingResult: homed when the sequence finished and defined a zero for every
    joint it measured one for. `zero` is each measured zero in the run's frame before the define; `evidence` the controller's
    reports (`zeros`) and how the run ended. Pure: it reads the result, never a robot."""
    if result is None:
        return HomingResult(False, "no result: the sequence never ran", MappingProxyType({}))
    zeros: Mapping[str, Any] = dict(getattr(result, "zeros", {}) or {})
    evidence = MappingProxyType({"status": result.status, "reason": result.reason, "zeros": MappingProxyType(zeros)})
    if result.status != "done":
        return HomingResult(False, f"not homed: the sequence ended {result.status}: {result.reason}", evidence)
    if not zeros:
        return HomingResult(False, "not homed: the sequence measured no zero (no ZeroCrossing ran)", evidence)
    undefined = sorted(joint for joint, report in zeros.items() if report.defined is None)
    if undefined:
        return HomingResult(False, f"not homed: a zero was measured but not defined on {undefined}", evidence)
    words = ", ".join(f"{joint} at {report.zero * 57.29577951308232:+.3f} deg now reads {report.defined:+g} rad"
                      for joint, report in zeros.items())
    return HomingResult(True, f"homed: {words}", evidence, MappingProxyType({j: float(r.zero) for j, r in zeros.items()}))


__all__ = ["Home", "homing_result"]
