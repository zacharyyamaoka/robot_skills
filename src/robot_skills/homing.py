"""Establish or verify the deployment's joint references."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from .homing_result import HomingResult


def home_joints(execute: Callable[[], Mapping[str, object]]) -> HomingResult:
    """Run one homing executor and preserve its result and evidence.

    The executor must report a boolean `homed` after verifying the joint
    references and a nonempty explanatory string under `result`. The
    deployment owns the homing procedure, verification, and fault policy.
    """
    evidence = dict(execute())
    homed = evidence.get("homed")
    detail = evidence.get("result")

    # WHY: A queued or completed motion receipt alone cannot establish
    # encoder references, especially across a power cycle.
    if not isinstance(homed, bool):
        raise ValueError("Homing executor must report an explicit 'homed' boolean")
    if not isinstance(detail, str) or not detail.strip():
        raise ValueError("Homing executor must report a nonempty 'result' string")
    return HomingResult(homed, detail, MappingProxyType(evidence))
