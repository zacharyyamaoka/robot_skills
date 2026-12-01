"""Scan the scene with a camera, when the robot has one.

With a driver that can (`robot.scan_scene() -> scene_id`, e.g. the camera-to-robot scene scanner), the scan's scene
identity becomes `collision_scene_id`, so a changed scene is verified again. PreflightCheck asks CanScanScene first;
with no camera the deployment's given scene (or none) stands.
"""

ID = "ScanScene"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    scan = getattr(params.get("robot"), "scan_scene", None)
    if params.get("robot") is None:
        return "SUCCESS"  # mock
    scene_id = scan() if callable(scan) else None
    if not isinstance(scene_id, str) or not scene_id.strip():
        blackboard["last_error"] = "ScanScene: no camera scan, or it returned no scene identity"
        return "FAILURE"
    blackboard["collision_scene_id"] = scene_id
    return "SUCCESS"
