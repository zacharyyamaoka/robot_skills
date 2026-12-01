"""Did every gate of this acceptance stage pass?

Reads `gates[...]` (written by RunGate) for each id in the comma list `gates`. SUCCESS only when every one is
`pass`; a missing, failed, partial or not_run gate fails it, so the acceptance tree stops before the next stage.
"""

ID = "IsStageGreen"
KIND = "condition"
PORTS = {
    "stage": {"direction": "input", "type": "string", "default": "", "description": "The stage name (for the trace)"},
    "gates": {"direction": "input", "type": "string", "default": "",
              "description": "Comma list of gate ids that must all pass"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    recorded = blackboard.get("gates") or {}
    ids = [g.strip() for g in (params.get("gates") or "").split(",") if g.strip()]
    if not ids:
        return "FAILURE"
    return "SUCCESS" if all((recorded.get(g) or {}).get("status") == "pass" for g in ids) else "FAILURE"
