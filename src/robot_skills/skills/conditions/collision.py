"""Build named abort predicates and provide collision settings for arm copies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_msgs.control.primitives import FailWhen


# Residual limits for the UR5e bench. These settings are scoped to its measured
# free moves and impacts. A deployment needs its own measured envelope.
_UR5E_COLLISION_NM = {
    "shoulder_pan_joint": 35.0,
    "shoulder_lift_joint": 60.0,
    "elbow_joint": 30.0,
    "wrist_1_joint": 3.0,
    "wrist_2_joint": 3.0,
    "wrist_3_joint": 2.0,
}

# The pilot's ContactWatch margins (bam_ws c9014aeb5) for J2/C1 and W1–W3.
# J1 and claw used no ContactWatch margin and retain the stock monitor default.
_BAM_COLLISION_NM = {
    alias: threshold
    for role, urdf, threshold in (
        ("j1", "revolute_3", 2.5),
        ("j2", "revolute_6", 2.5),
        ("c1", "revolute_7", 2.5),
        ("w1", "revolute_11", 0.3),
        ("w2", "revolute_14", 0.3),
        ("w3", "revolute_17", 0.3),
        ("claw", "revolute_5", 2.5),
    )
    for alias in (role, urdf)
}


def collision_guard(rd, config, joints: Iterable[str] | str, parameters=None) -> tuple[FailWhen, ...]:
    """Abort the active condition when one of the requested joints reports collision."""
    from robot_msgs.control.primitives import FailWhen, InCollision

    names = (joints,) if isinstance(joints, str) else joints
    return tuple(FailWhen(InCollision(joint), f"collision on {joint}") for joint in names)


def detector_settings(rd, config) -> Mapping[str, float | tuple[float, ...]]:
    """Return the stock monitor's settings in the configured joint order."""
    names = tuple(joint.rsplit("/", 1)[-1].lower() for joint in config.joints.names)
    if names and set(names) <= _UR5E_COLLISION_NM.keys():
        # WHY the lead allowance: the bench's ordinary tracking lag should not
        # satisfy the monitor's separate blocked rule during a free move.
        return {"collision_nm": tuple(_UR5E_COLLISION_NM[joint] for joint in names), "lead_rad": 0.08}
    if names and set(names) <= _BAM_COLLISION_NM.keys():
        return {"collision_nm": tuple(_BAM_COLLISION_NM[joint] for joint in names)}
    raise ValueError(f"no collision detector settings for joints {config.joints.names!r}")
