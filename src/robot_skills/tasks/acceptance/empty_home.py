"""A free joint's empty home, verified: what S4 (homes repeatably) and R2 (every station READY) accept for a joint its
deployment declares free. Status: proposed, awaiting Zach (docs/peps, "free-joint empty home").

    verdict = empty_home_verdict(declared_free=True, plan=home("wrist_free"), calls=five_calls)   # a run_gate answer
    station_ready(declared_free=True, homed=False, empty_home=verdict)                         # R2, one station

WHY (Zach, 2026-11-29, relayed into the One Dof Test Rack's config/homing.py and bam_ws memory
feedback-deployment-folder-specific-only): "the homing for a free joint with no load should just be empty/void as its
symmetrical so anything can be the home" - no skill, no define, no limp hold. A free joint has no home to repeat, so S4's
sigma rule has nothing to measure; what can still be proved is that homing it does NOTHING. Verified = REQUIRED_CALLS
empty-home calls (S4's own "5 homes"), each with no command sent, no define written, and the reference unchanged. Any one
of those, or a non-empty plan for the joint, is a fail; a joint not declared free never passes this way (it still needs
a real home). Exact equality on the reference: nothing moved it, so no tolerance is invented here.
"""

from __future__ import annotations

from dataclasses import dataclass

REQUIRED_CALLS = 5  # S4: "spread of 5 homes" - the same count, not a new threshold


@dataclass(frozen=True)
class EmptyHomeCall:
    """What one empty-home call did, as the driver saw it on the bus."""

    commands_sent: int  # command frames sent to the joint's board during the call
    defines: int  # position set / zero writes (a define of the home) during the call
    reference_before: float  # the joint's home reference (board offset) read before the call, rad
    reference_after: float  # and after


def _is_empty(plan) -> bool:
    """None is config/homing.py's free joint; robot_msgs has no empty JointCommandSequence, so any sequence is a plan."""
    return plan is None


def _measurement(name: str, value, outcome: bool, unit: str = "") -> dict:
    return {"name": name, "value": value, "unit": unit, "low": 0, "high": 0, "outcome": "pass" if outcome else "fail"}


def empty_home_verdict(*, declared_free: bool, plan, calls) -> dict:
    """S4's answer for one joint by the empty-home rule: {"status", "evidence", "measurements"} (a run_gate answer)."""
    calls = tuple(calls)
    if not declared_free:
        return {"status": "fail", "measurements": [],
                "evidence": {"reason": "not declared free: an empty home never stands in for a real home"}}
    if not _is_empty(plan):
        return {"status": "fail", "measurements": [],
                "evidence": {"reason": f"declared free, but its home plan is not empty: {getattr(plan, 'name', plan)!r}"}}
    commands = sum(int(c.commands_sent) for c in calls)
    defines = sum(int(c.defines) for c in calls)
    # WHY `not ==` rather than `!=` with a tolerance: an unread (NaN) reference is not a proof it held
    changed = sum(1 for c in calls if not c.reference_before == c.reference_after)
    measurements = [_measurement("commands_sent", commands, commands == 0),
                    _measurement("defines", defines, defines == 0),
                    _measurement("reference_changed", changed, changed == 0, "calls")]
    evidence = {"rule": "free joint: empty home, verified", "calls": len(calls), "required_calls": REQUIRED_CALLS}
    if commands or defines or changed:
        bad = [name for name, n in (("a command was sent", commands), ("a define was written", defines),
                                    ("the reference changed", changed)) if n]
        return {"status": "fail", "measurements": measurements, "evidence": {**evidence, "reason": "; ".join(bad)}}
    if len(calls) < REQUIRED_CALLS:
        status = "not_run" if not calls else "partial"
        return {"status": status, "measurements": measurements,
                "evidence": {**evidence, "reason": f"{len(calls)} of {REQUIRED_CALLS} empty-home calls"}}
    return {"status": "pass", "measurements": measurements, "evidence": evidence}


def station_ready(*, declared_free: bool, homed: bool, empty_home: dict | None) -> bool:
    """R2's per-station READY: a station not declared free is READY when homed (unchanged); a declared-free one when its
    empty home is verified (a real home on it is a non-empty plan, which the verdict already fails)."""
    if not declared_free:
        return bool(homed)
    return bool(empty_home) and empty_home.get("status") == "pass"


__all__ = ["REQUIRED_CALLS", "EmptyHomeCall", "empty_home_verdict", "station_ready"]
