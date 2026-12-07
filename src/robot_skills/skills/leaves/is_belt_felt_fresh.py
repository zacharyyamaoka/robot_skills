"""Has the arm felt the belt recently enough? EnsureBeltFelt's first child: SUCCESS here skips TouchBelt.

SUCCESS when `touches` holds at least three touch points, not in a line, younger than `max_age_s` and made since the
current homing (`homed_at_s`): a touch is read through the joint encoders, so a new homing makes the old ones unknown,
and with no homing stamp nothing counts. Zach, 2026-12-02: "If the conveyor belt stuff has already been calibrated then
it doesn't need to do that any more". The rule is `skills.calibrate.hand_eye_report.belt_felt_is_fresh`.
"""

ID = "IsBeltFeltFresh"
KIND = "condition"
PORTS = {
    "touches": {"direction": "input", "type": "BeltTouches", "default": "{belt_touches}",
                "description": "felt belt points {points: [{name, xyz_base_m, stamp}]}"},
    "homed_at_s": {"direction": "input", "type": "double", "default": "{homed_at_s}",
                   "description": "when the arm was last homed, unix s"},
    "max_age_s": {"direction": "input", "type": "double", "default": "86400",
                  "description": "younger than this, s (24 h)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_report import DAY_S
    from robot_skills.skills.calibrate.validity import belt_touches_stale_reason

    homed = params.get("homed_at_s")     # when the arm's current zero generation began (Home / ClearCameraCalibration)
    why = belt_touches_stale_reason(params.get("touches"), zero_since_s=None if homed is None else float(homed),
                                    now_s=float(params["now_s"]), max_age_s=float(params.get("max_age_s") or DAY_S))
    return "FAILURE" if why else "SUCCESS"
