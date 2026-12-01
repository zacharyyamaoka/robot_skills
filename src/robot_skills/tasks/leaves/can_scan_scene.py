"""Can the robot scan its scene? Succeeds when the driver has a camera scan (`robot.scan_scene()`)."""

ID = "CanScanScene"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if callable(getattr(params.get("robot"), "scan_scene", None)) else "FAILURE"
