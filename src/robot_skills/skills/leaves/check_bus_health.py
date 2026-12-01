"""Is the power bus healthy after the last motion?

Compares the peak bus voltage seen during the last motion (`peak_bus_voltage_v`) with the limit
(`max_bus_voltage_v`). Succeeds when the peak is under the limit, or when either number is unknown (the mock has no
bus to measure). A regen spike over the limit fails it, so a speed ramp stops before going faster.
"""

ID = "CheckBusHealth"
KIND = "condition"
PORTS = {
    "peak_bus_voltage_v": {
        "direction": "input",
        "type": "double",
        "default": "{peak_bus_voltage_v}",
        "description": "Peak bus voltage measured during the last motion, volts",
    },
    "max_bus_voltage_v": {
        "direction": "input",
        "type": "double",
        "default": "{max_bus_voltage_v}",
        "description": "Highest safe bus voltage, volts",
    },
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    peak = params.get("peak_bus_voltage_v")
    limit = params.get("max_bus_voltage_v")
    if peak is None or limit is None:
        return "SUCCESS"
    return "SUCCESS" if float(peak) <= float(limit) else "FAILURE"
