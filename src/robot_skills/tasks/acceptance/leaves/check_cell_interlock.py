"""Is a cell's own e-stop / interlock closed, when its description has one? (decision record docs/peps/0001.)

Asks `robot.cell_preflight(cell)`: `interlock` must be present; None says the machine's description has none (SUCCESS),
"closed" passes, anything else fails. A missing key fails closed: the driver must say whether there is one.
Mock (no robot): SUCCESS.
"""

ID = "CheckCellInterlock"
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
    if "interlock" not in status:
        return judged(blackboard, params, ID, False, "the driver did not say whether the cell has an interlock")
    value = status["interlock"]
    if value is None:
        return judged(blackboard, params, ID, True, "none in the machine's description")
    return judged(blackboard, params, ID, value == "closed", f"interlock {value!r}")
