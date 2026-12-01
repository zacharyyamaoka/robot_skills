"""Was the current collision scene already verified?

Succeeds when `verified_collision_scene` equals `collision_scene_id`. Once verified, a scene stays good until its
identity changes or a power cycle clears it (Zach, Nov 30 2026: "once you verify the collision once, you're probably
good").
"""

ID = "IsCollisionSceneVerified"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    scene_id = blackboard.get("collision_scene_id")
    verified = isinstance(scene_id, str) and bool(scene_id.strip()) and blackboard.get("verified_collision_scene") == scene_id
    return "SUCCESS" if verified else "FAILURE"
