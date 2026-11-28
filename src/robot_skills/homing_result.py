"""The terminal report from a homing skill invocation."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class HomingResult:
    """`homed`: the zero is defined and every check held. `detail`: why, in words (a refusal names its reason first).
    `evidence`: what was measured. `zero`: joint -> where its zero was measured (rad, in the joint frame of the run that measured
    it); empty when the skill measured none (an executor-backed `home_joints`). The sequence that measured it already defined it on the board."""

    homed: bool
    detail: str
    evidence: Mapping[str, object]
    zero: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
