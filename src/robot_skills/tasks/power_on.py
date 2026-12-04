"""Power on: which routines run when the robot is plugged in, and why. One pure callable over explicit records.

    plan = power_on_plan(records, homing_generation=2, calibration_generation="cam-1796...", now_s=t)
    plan.runs          # ("home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit") in order
    plan.why["hand_eye"]   # "calibrated on the arm's zero generation 1; the zero moved since (generation 2)"

Zach, 2026-12-03: "as soon as we plug in the robot, it will basically do the correct behavior, whether that is homing,
recalibrating the conveyor belt, or whatever it needs to do based on what's going on." The functional-core review of the
same day: the freshness and invalidation decisions live in ONE callable that reads explicit prior records (what the
deployment folder holds), not blackboard side effects; PowerOn.xml keeps only the order and the lifecycle, and its leaves
(Home's zero generation, IsHandEyeFresh, IsBeltFeltFresh, IsCaptureValid) call the same rules
(skills/calibrate/validity.py, calibration_capture.capture_stale_reason, `next_zero_generation` here). Committed tests
replay four snapshots through this callable without the tree, then run PowerOn.xml on the same snapshots and require the
same routines (tests/test_power_on_plan.py).

The records (`PriorRecords`, each None when the deployment folder has none):
  boot_id_now     the boards' boot identity now (their uptime origin); None: they cannot tell (counts as a power cycle)
  homing          {"boot_id", "zero_generation", "zero_since_s"}: the last homing, the boot it was on, the arm's zero
                  generation and when that generation began
  hand_eye        {"camera_pose": PoseStamped dict, "check": {"passed", "camera_pose_stamp", "stamp", "zero_generation"}}
  belt_touches    the hand-eye's felt belt points {"points": [{name, xyz_base_m, stamp}], "stamp"}
  background      CalibrationCapture dict, valid_on {"hand_eye": <calibration generation>}
  touch_set       CalibrationCapture dict, valid_on {"homed": <zero generation id>}
`homing_generation`: the arm's zero generation AFTER this power-on's homing (the record's own when no homing runs or the
zero repeated; the next one when it moved: `next_zero_generation`). `calibration_generation`: the installed camera pose's
id, what a background is valid on.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from robot_skills.skills.calibrate.calibration_capture import capture_stale_reason
from robot_skills.skills.calibrate.validity import belt_touches_stale_reason, hand_eye_stale_reason

ROUTINES = ("home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit")
#: the action leaf in PowerOn.xml that does each routine (the tree test maps what ran back to routines through it)
ACTION_OF = {"home": "Home", "hand_eye": "CollectHandEye", "belt_touches": "TouchBelt", "background": "CaptureBackground",
             "conveyor_touch": "FeelConveyor", "conveyor_fit": "FitConveyor"}


@dataclass(frozen=True)
class PriorRecords:
    boot_id_now: str | None = None
    homing: Mapping[str, Any] | None = None
    hand_eye: Mapping[str, Any] | None = None
    belt_touches: Mapping[str, Any] | None = None
    background: Mapping[str, Any] | None = None
    touch_set: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class PowerOnPlan:
    runs: tuple[str, ...]                                   # the routines that run, in the tree's order
    why: Mapping[str, str] = field(default_factory=dict)    # every routine: why it runs, or why it is kept

    def to_dict(self) -> dict:
        return {"runs": list(self.runs), "why": dict(self.why)}


def zero_generation_id(generation: int | None) -> str | None:
    """The zero generation as the stamp a capture's valid_on holds ("zero-3")."""
    return None if generation is None else f"zero-{int(generation)}"


def next_zero_generation(generation: int | None, repeat_verdict: str | None) -> int:
    """The arm's zero generation after a homing: the first homing starts generation 1; a homing whose zero moved
    (robot_diagnostics homing_repeatability: "fail") starts the next; one that repeated (pass, warn, not_run) keeps it."""
    if generation is None:
        return 1
    return int(generation) + 1 if repeat_verdict == "fail" else int(generation)


def utc_of_s(now_s: float) -> str:
    return dt.datetime.fromtimestamp(float(now_s), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def homing_stale_reason(homing: Mapping[str, Any] | None, boot_id_now: str | None) -> str:
    """The homing holds while the boards kept power since it (HandlePowerCycle's rule: their boot identity is the one it
    was homed on)."""
    if not homing:
        return "never homed"
    if boot_id_now is None:
        return "the boards cannot tell whether they kept power: home again"
    if str(homing.get("boot_id")) != str(boot_id_now):
        return f"power cycled: the boards booted again ({homing.get('boot_id')} -> {boot_id_now}): home again"
    return ""


def power_on_plan(records: PriorRecords, homing_generation: int | None, calibration_generation: str | None,
                  now_s: float) -> PowerOnPlan:
    """Which routines run, in order, and why each runs or is kept (module docstring)."""
    why: dict[str, str] = {}
    runs: list[str] = []
    homing = dict(records.homing or {})

    def decide(routine: str, reason: str, kept: str) -> bool:
        why[routine] = reason or kept
        if reason:
            runs.append(routine)
        return bool(reason)

    decide("home", homing_stale_reason(records.homing, records.boot_id_now), "the boards kept power since the last homing")
    same_zero = homing.get("zero_generation") is not None and homing_generation == homing.get("zero_generation")
    zero_since_s = homing.get("zero_since_s") if same_zero else now_s
    hand_eye = dict(records.hand_eye or {})
    redo_hand_eye = decide("hand_eye", hand_eye_stale_reason(hand_eye.get("camera_pose"), hand_eye.get("check"), now_s=now_s,
                                                             zero_generation=homing_generation),
                           "fresh, checked, on the arm's current zero")
    if redo_hand_eye:
        decide("belt_touches", belt_touches_stale_reason(records.belt_touches, zero_since_s=zero_since_s, now_s=now_s),
               "felt since the arm's current zero began: kept for the hand-eye's check")
    else:
        why["belt_touches"] = "not needed: the hand-eye is kept"
    context = {"now_utc": utc_of_s(now_s), "homed": zero_generation_id(homing_generation),
               "hand_eye": calibration_generation}
    # WHY the hand-eye first: a background holds on the camera pose it was captured under; a hand-eye that is redone
    # installs a new pose, so the old background is a picture through the old one
    decide("background", "the hand-eye is redone first: capture under the new camera pose" if redo_hand_eye else
           capture_stale_reason(records.background, context["now_utc"], context), "valid on the installed camera pose")
    decide("conveyor_touch", capture_stale_reason(records.touch_set, context["now_utc"], context),
           "felt on the arm's current zero, under 24 h old")
    # the fit is CalibrateConveyor's last step: offline, from the kept captures, no motion
    decide("conveyor_fit", "the conveyor's last step: fit the kept captures (offline, nothing moves)", "")
    return PowerOnPlan(tuple(r for r in ROUTINES if r in runs), why)


def board_boot_verdict(records: PriorRecords) -> str:
    """BoardsKeptPowerSinceHoming's answer from the records: SAME_BOOT when the boards' boot now is the homing's."""
    return "SAME_BOOT" if not homing_stale_reason(records.homing, records.boot_id_now) else "NEW_BOOT"


def blackboard_from(records: PriorRecords) -> dict[str, Any]:
    """The tree's blackboard at plug-in, from the records (what the deployment folder holds); PowerOn.xml's leaves read it."""
    homing = dict(records.homing or {})
    hand_eye = dict(records.hand_eye or {})
    return {"homed": bool(records.homing), "zero_generation": homing.get("zero_generation"),
            "homed_at_s": homing.get("zero_since_s"), "camera_pose": hand_eye.get("camera_pose"),
            "camera_pose_check": hand_eye.get("check"), "belt_touches": records.belt_touches,
            "background": records.background, "touch_set": records.touch_set, "charuco": None, "use_charuco": False}


def records_from(blackboard: Mapping[str, Any], boot_id: str | None) -> PriorRecords:
    """The records to keep after a tick (the deployment folder's next state), from the tree's blackboard."""
    def plain(value):
        to_dict = getattr(value, "to_dict", None)
        return to_dict() if callable(to_dict) else value

    homing = None if not blackboard.get("homed") else {
        "boot_id": boot_id, "zero_generation": blackboard.get("zero_generation"), "zero_since_s": blackboard.get("homed_at_s")}
    hand_eye = None if blackboard.get("camera_pose") is None else {
        "camera_pose": plain(blackboard.get("camera_pose")), "check": plain(blackboard.get("camera_pose_check"))}
    return PriorRecords(boot_id_now=boot_id, homing=homing, hand_eye=hand_eye, belt_touches=plain(blackboard.get("belt_touches")),
                        background=plain(blackboard.get("background")), touch_set=plain(blackboard.get("touch_set")))


__all__ = ["ACTION_OF", "blackboard_from", "board_boot_verdict", "records_from", "PowerOnPlan", "PriorRecords", "ROUTINES", "homing_stale_reason", "next_zero_generation",
           "power_on_plan", "utc_of_s", "zero_generation_id"]
