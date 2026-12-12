"""Does a cell's own controller answer as the one of record? (decision record docs/peps/0001.)

Asks `robot.cell_preflight(cell)`: SUCCESS only when `identity_ok` is True (the driver compares the controller's
identity with the deployment's record). A controller that answers nothing fails. Mock (no robot): SUCCESS.
"""

ID = "CheckCellIdentity"
KIND = "condition"
PORTS = {"cell": {"direction": "input", "type": "string", "default": "",
                  "description": "The cell's place in the deployment (labels joined by dots)"}}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    if params.get("robot") is None:
        return "SUCCESS"
    from robot_skills.tasks.acceptance.cell_preflight import ask, judged

    status, why = ask(blackboard, params)
    if status is None:
        return judged(blackboard, params, ID, False, why)
    ok = status.get("identity_ok") is True
    return judged(blackboard, params, ID, ok, f"identity_ok={status.get('identity_ok')!r}")
