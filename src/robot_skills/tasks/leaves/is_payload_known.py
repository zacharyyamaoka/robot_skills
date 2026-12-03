"""Is the claw's payload what the arm's description says (nothing a calibration left in it)? FAILURE, with the reason, when
MarkPayloadUnknown said a weight may still be clamped: a step that fits the arm's own masses (IdentifyMasses) is then skipped, not run on
a payload nobody accounted for.
"""

ID = "IsPayloadKnown"
KIND = "condition"
PORTS = {
    "payload_unknown": {"type": "bool", "description": "true: a calibration weight may still be in the claw"},
    "why": {"type": "string", "direction": "output", "description": "payload_unknown: ... (on FAILURE)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.run_folder import PAYLOAD_UNKNOWN

    unknown = params.get("payload_unknown")
    if unknown is True or str(unknown).strip().lower() == "true":
        return "FAILURE", {"why": f"{PAYLOAD_UNKNOWN}: the calibration weight may still be in the claw (nobody confirmed its removal)"}
    return "SUCCESS"
