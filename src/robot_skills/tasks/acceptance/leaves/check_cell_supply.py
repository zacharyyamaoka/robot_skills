"""Is a cell's own supply voltage inside its range? (a cell without an arm: its controller bring-up, not the arm's bus
ramp; decision record docs/peps/0001.)

Asks `robot.cell_preflight(cell)`: SUCCESS only when `supply_v`, `supply_min_v` and `supply_max_v` are all numbers and
the supply is inside the range. Anything missing fails closed (a gate's first test: every input missing must not pass).
Mock (no robot): SUCCESS.
"""

ID = "CheckCellSupply"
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
    values = [status.get(k) for k in ("supply_v", "supply_min_v", "supply_max_v")]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return judged(blackboard, params, ID, False, f"supply not measured: {dict(zip(('v', 'min', 'max'), values))}")
    volts, low, high = (float(v) for v in values)
    return judged(blackboard, params, ID, low <= volts <= high, f"{volts:g} V in [{low:g}, {high:g}] V")
