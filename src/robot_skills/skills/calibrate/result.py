"""The terminal report from a calibration skill invocation."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CalibrationResult:
    """`parameters`: what the fit returned (typed by the fit: a sim2real fit, a dataclass, a mapping of values).
    `score`: what the evaluation returned, or None when the call passed no `evaluate`.
    `evidence`: what was played and measured (run names, the backend, per-run sample counts, the recorded runs).
    `ok`: True only when the evaluation passed; never True for an unscored fit."""

    parameters: Any
    score: Any
    evidence: Mapping[str, object]
    ok: bool
