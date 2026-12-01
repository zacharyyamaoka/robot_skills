"""Is there a collision scene to check against?

Succeeds when `collision_scene_id` names the current scene (given by the deployment, or by a camera scan). With no
scene, the pre-flight check skips scene verification rather than inventing one.
"""

ID = "HasCollisionScene"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    scene_id = blackboard.get("collision_scene_id")
    return "SUCCESS" if isinstance(scene_id, str) and scene_id.strip() else "FAILURE"
