"""Is a calibration still valid? The rules, as pure functions of explicit records (no blackboard, no robot).

    hand_eye_stale_reason(camera_pose, check, now_s=..., zero_generation=...)    "" or why it must be redone
    belt_touches_stale_reason(touches, zero_since_s=..., now_s=...)              "" or why the belt must be felt again

Each returns "" when the record still holds, else the reason in words (a trace and a report read it). The BT leaves
(IsHandEyeFresh, IsBeltFeltFresh) call these, and robot_skills.tasks.power_on.power_on_plan composes them with the
captures' rule (calibration_capture.capture_stale_reason) into one answer: which routines run at power-on, and why.

The ARM'S ZERO GENERATION (Zach's functional-core review, 2026-12-03): every homing whose zero lands where the earlier ones
did keeps the generation; a homing whose zero MOVED (robot_diagnostics' homing_repeatability: fail) starts the next one.
What was measured through the joint encoders (the hand-eye, the belt touches, the conveyor's touch set) is valid only on
the generation it was made on. WHY generations, not "since the last homing": a power cycle re-homes every time; if each
re-homing voided the hand-eye, every plug-in would recalibrate the camera although nothing moved. Zach, 2026-12-01: "if
you rehome the robot and you notice that the homing location is very different from where you thought it was, your robot
may have shifted and you may need to redo the hand-eye calibration".
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from robot_skills.skills.calibrate.hand_eye_report import DAY_S, belt_felt_is_fresh, hand_eye_is_fresh


def _stamp_of(camera_pose: Any) -> float | None:
    if camera_pose is None:
        return None
    if isinstance(camera_pose, Mapping):
        header = camera_pose.get("header") or {}
        stamp = header.get("stamp")
    else:
        stamp = getattr(getattr(camera_pose, "header", None), "stamp", None)
    return None if stamp is None else float(stamp)


def hand_eye_stale_reason(camera_pose: Any, check: Mapping[str, Any] | None, *, now_s: float,
                          zero_generation: int | None = None, max_age_s: float = DAY_S) -> str:
    """The installed camera pose holds when it is younger than `max_age_s`, its own last check passed, and (when both are
    known) it was calibrated on the arm's current zero generation."""
    stamp = _stamp_of(camera_pose)
    if stamp is None:
        return "no camera pose installed"
    if check is None or not check.get("passed"):
        return "the installed camera pose has no passed check"
    if not hand_eye_is_fresh(camera_pose, check, now_s=now_s, max_age_s=max_age_s):
        age_h = (now_s - stamp) / 3600.0
        return f"the camera pose is {age_h:.1f} h old, over its {max_age_s / 3600:g} h limit"
    made_on = check.get("zero_generation")
    if zero_generation is not None and made_on is not None and int(made_on) != int(zero_generation):
        return f"calibrated on the arm's zero generation {made_on}; the zero moved since (generation {zero_generation})"
    return ""


def belt_touches_stale_reason(touches: Any, *, zero_since_s: float | None, now_s: float,
                              max_age_s: float = DAY_S) -> str:
    """The hand-eye's belt touches hold when at least 3 (not in a line) were felt within `max_age_s` and since the arm's
    current zero generation began (`zero_since_s`)."""
    if not touches:
        return "the belt was never felt"
    if belt_felt_is_fresh(touches, homed_at_s=zero_since_s, now_s=now_s, max_age_s=max_age_s):
        return ""
    return "the belt touches are older than the arm's current zero, or over their age limit"


__all__ = ["belt_touches_stale_reason", "hand_eye_stale_reason"]
