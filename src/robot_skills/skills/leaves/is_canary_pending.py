"""Is a deployed proposal live and not yet judged? SUCCESS when memory's `pid_canary` holds a joint.
"""

ID = "IsCanaryPending"
KIND = "condition"
PORTS = {
    "pid_canary": {"type": "", "default": "{pid_canary}", "description": "memory: the live proposal per joint, empty when none"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if params.get("pid_canary") else "FAILURE"
