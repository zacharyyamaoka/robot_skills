"""Run the same joint trajectory through the deployment's admitted speed stages."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class MotionContext:
    """Current robot session and collision-scene revision from the deployment."""

    session_id: str
    scene_revision: str
    scene_verified: bool = False

    def __post_init__(self) -> None:
        if not self.session_id.strip() or not self.scene_revision.strip():
            raise ValueError("motion context requires a session ID and scene revision")


def run_staged_trajectory(
    target_speed: float,
    execute_rung: Callable[[float, MotionContext], Mapping[str, object]],
    observe_context: Callable[[], MotionContext],
) -> dict:
    """Trace one path at 0.1× before its target on an unverified scene.

    Bind one immutable tape and its start/return procedure in execute_rung.
    The executor owns admission for every rung, continuous motion safeguards,
    and validation of the completed native joint feedback. Its receipt must
    attest `ok`, `telemetry_complete`, and (before another rung) `at_start`.
    The observed scene verification is valid only for this session and revision.
    """
    if isinstance(target_speed, bool) or not math.isfinite(target_speed) or not 0.0 < target_speed <= 1.0:
        raise ValueError("target speed must be finite and in (0, 1]")

    initial = observe_context()
    speeds = (target_speed,)
    if initial.scene_verified is not True and target_speed > 0.1:
        speeds = (0.1, target_speed)
    receipts = []
    for speed in speeds:
        if observe_context() != initial:
            return {"ok": False, "reason": "robot session or collision scene changed", "rungs": receipts}
        # WHY wait for each receipt: the next speed requires measured evidence
        # from this path under the same conditions as the preceding pass.
        receipt = dict(execute_rung(speed, initial))
        receipts.append({**receipt, "speed": speed})
        if receipt.get("ok") is not True:
            return {"ok": False, "reason": "rung failed admission or execution", "rungs": receipts}
        if receipt.get("telemetry_complete") is not True:
            return {"ok": False, "reason": "joint-state telemetry incomplete", "rungs": receipts}
        if speed != target_speed and receipt.get("at_start") is not True:
            return {"ok": False, "reason": "trajectory start was not re-established", "rungs": receipts}
    if observe_context() != initial:
        return {"ok": False, "reason": "robot session or collision scene changed", "rungs": receipts}
    return {"ok": True, "rungs": receipts}
