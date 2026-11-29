"""The terminal report from a homing skill invocation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_models.homing.types import StopMap


@dataclass(frozen=True)
class HomingResult:
    """`homed`: the zero is defined and every check held. `detail`: why, in words (a refusal names its reason first).
    `evidence`: what was measured. `zero`: joint -> where its zero was measured (rad, in the joint frame of the run that measured
    it); empty when the skill measured none. `stops` contains points of contact in their measured run frame,
when a hard-stop reduction supplied them."""

    homed: bool
    detail: str
    evidence: Mapping[str, object]
    zero: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    stops: StopMap | None = None
