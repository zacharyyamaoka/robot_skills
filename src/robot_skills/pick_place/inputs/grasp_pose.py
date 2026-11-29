"""Decode a ranked grasp candidate from the robot_msgs wire format."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_msgs.manipulation import GraspPose


def grasp_pose_input(candidate: Mapping[str, Any]) -> GraspPose:
    """Decode one candidate with the stock pose, metre widths, and header."""
    from robot_msgs.manipulation import GraspPose

    # WHY preserve out-of-reach candidates: reach depends on the robot copy
    # and is checked by the consuming skill.
    return GraspPose.from_dict(candidate)


__all__ = ["grasp_pose_input"]
