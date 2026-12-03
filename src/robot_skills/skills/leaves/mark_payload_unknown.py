"""Record that the weight a calibration clamped in the claw may still be there (nobody confirmed its removal): `payload_unknown` true,
and a note for the step's outcome. Always SUCCESS: what was measured stays valid (the Kt dithers are done); what comes after decides.

WHY (the brief, 2026-12-02): "remove the weight" unanswered must not throw away a good Kt fit, and must not let IdentifyMasses fit the
arm's links with a weight nobody accounted for (it skips with this reason); CalibrateFriction still runs, its up / down pairing cancels
any gravity, the weight's included.
"""

ID = "MarkPayloadUnknown"
KIND = "action"
PORTS = {
    "why": {"type": "string", "description": "why the removal was not confirmed (the operator prompt's reason)"},
    "payload_unknown": {"type": "bool", "direction": "output", "description": "true: the claw may still carry the weight"},
    "note": {"type": "string", "direction": "output", "description": "what the step's outcome adds"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.run_folder import PAYLOAD_UNKNOWN

    reason = str(params.get("why") or "removal not confirmed")
    return "SUCCESS", {"payload_unknown": True, "note": f"{PAYLOAD_UNKNOWN}: the weight was not confirmed removed ({reason})"}
