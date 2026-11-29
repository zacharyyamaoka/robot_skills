"""The known-frame five-bar recovery from the F08 fold."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .recover import Recover

if TYPE_CHECKING:
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.manipulation import NamedPose
    from robot_msgs.sensor import JointState


J2, C1 = "revolute_6", "revolute_7"
JOINTS = (J2, C1)


def _home_pose(description: Any, config: Any) -> NamedPose | None:
    from robot_msgs.manipulation import NamedPose

    pose = getattr(config, "components", {}).get("home")
    if not isinstance(pose, NamedPose) or pose.group != "fivebar" or pose.tool_pose is not None:
        return None
    if set(pose.joint_names) != set(JOINTS):
        return None
    try:
        if set(JOINTS) <= set(config.joints.names) and set(JOINTS) <= set(description.joints):
            return pose
    except (AttributeError, KeyError, TypeError):
        return None
    return None


def _bounded(value: float, limits, index: int) -> float:
    return value if limits is None else min(value, float(limits[index]))


@dataclass(frozen=True)
class FoldEscape(Recover):
    """Release the crank, let gravity straighten the linkage, then bring both drives home.

    The caller chooses this plan for a known-frame fold. It drives only the two
    five-bar joints and targets their named home, the intermediate pose before
    a separate return to full-arm READY.
    """

    # The speeds, effort bounds and waits are from bam_fivebar_recovery/home.py (3af3a60d3).
    release_speed: float = 0.1
    release_effort: float = 8.0
    release_tolerance: float = 0.1
    settle_speed: float = 0.02
    settle_dwell: float = 1.0
    release_timeout: float = 60.0
    home_speed: float = 0.15
    j2_home_effort: float = 10.0
    c1_home_effort: float = 7.0
    home_tolerance: float = 0.06
    home_timeout: float = 30.0

    @classmethod
    def fits(cls, description: Any, config: Any, parameters: Any = None) -> bool:
        return _home_pose(description, config) is not None

    def __call__(self, rd: Any, config: Any, parameters: Any, start: JointState) -> JointCommandSequence:
        from robot_msgs.control import Command, Condition, JointCommand, JointCommandSequence, Reached, Settled

        pose = _home_pose(rd, config)
        if pose is None:
            raise ValueError("FoldEscape needs the configured five-bar joint home")
        if start is None or not set(JOINTS) <= set(start.name):
            raise ValueError("FoldEscape needs observed J2 and C1 in their homed frames")
        if not all(math.isfinite(start.position_of(joint)) for joint in JOINTS):
            raise ValueError("FoldEscape needs finite J2 and C1 observations")

        home = pose.joint_state()
        home_j2 = home.position_of(J2)
        crank = start.position_of(C1)
        # WHY use the nearest equivalent home: a whole-turn goal would walk the crank around the linkage.
        home_c1 = crank + math.remainder(home.position_of(C1) - crank, math.tau)
        limits = rd.joint_limits(JOINTS)
        for index, (joint, target) in enumerate(zip(JOINTS, (home_j2, home_c1), strict=True)):
            lower = -math.inf if limits.min_position is None else limits.min_position[index]
            upper = math.inf if limits.max_position is None else limits.max_position[index]
            if not lower <= target <= upper:
                raise ValueError(f"FoldEscape: {joint} home lies outside the joint limits")

        release_effort = _bounded(self.release_effort, limits.max_effort, 0)
        pull_back = JointCommand.to(J2, home_j2, speed=_bounded(self.release_speed, limits.max_velocity, 0),
                                    max_effort=release_effort)
        home_commands = tuple(
            JointCommand.to(joint, target, speed=_bounded(self.home_speed, limits.max_velocity, index),
                            max_effort=_bounded(effort, limits.max_effort, index))
            for index, (joint, target, effort) in enumerate(zip(
                JOINTS, (home_j2, home_c1), (self.j2_home_effort, self.c1_home_effort), strict=True
            ))
        )
        still = Settled(joints=JOINTS, speed=self.settle_speed, dwell=self.settle_dwell)
        # WHY keep C1 limp through the settle: the motor angles alone can describe either
        # closure branch. Gravity gets the passive elbow out of the fold before C1 powers up.
        return JointCommandSequence(name="five-bar fold escape", joint_names=JOINTS, steps=(
            Command((pull_back, JointCommand.limp(C1)), name="pull J2 back with C1 limp"),
            Condition((Reached(joints=(J2,), tolerance=self.release_tolerance),),
                      timeout=self.release_timeout, name="J2 back at home"),
            Command((JointCommand.hold(J2, max_effort=release_effort), JointCommand.limp(C1)),
                    name="hold J2 while C1 rests"),
            Condition((still,), timeout=self.release_timeout, name="limp crank settled"),
            Command(home_commands, name="walk J2 and C1 home"),
            Condition((Reached(joints=JOINTS, tolerance=self.home_tolerance), still),
                      timeout=self.home_timeout, name="both drives home and settled"),
        ))


__all__ = ["FoldEscape"]
