"""The terminal report from a recovery skill invocation."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RecoveryResult:
    ready: bool
    detail: str
    evidence: Mapping[str, object]
