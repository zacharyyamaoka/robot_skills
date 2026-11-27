"""The terminal report from a homing skill invocation."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class HomingResult:
    homed: bool
    detail: str
    evidence: Mapping[str, object]
