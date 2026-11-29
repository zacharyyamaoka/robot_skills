"""Class-A hold policy and effort guards for an arm sequence.

The caller gives the joint controller a sequence that owns the arm, the
guards in its conditions, and the fault policy. Board admission, watchdog
configuration and cause-specific responses need an arm supervisor.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_msgs.control.joint_command_controller import FaultPolicy
    from robot_msgs.control.primitives import FailWhen
    from robot_msgs.robot import RobotConfig


# The BAM FB target governor measured in bam_homing's ArmSafety (01a2d07de),
# brought into the joint controller's SI units.
_BAM_FB_GOVERNED_SPEED = 0.09 * math.tau


def fault_policy(rd: Any, config: RobotConfig, parameters: Any = None) -> FaultPolicy:
    """Hold every configured axis on a class-A abort and cap sequence speed."""
    from robot_msgs.control.joint_command_controller import FaultPolicy

    names = config.joints.names
    speeds = _joint_bounds(rd, config, "max_velocity")
    locked = [joint for joint, speed in speeds.items() if speed == 0.0]
    if locked:
        raise ValueError(f"arm safety cannot drive joints with zero declared speed: {locked}")
    speed = min(speeds.values(), default=math.inf)
    if getattr(rd, "name", None) == "bam_fb_v2":
        speed = min(speed, _BAM_FB_GOVERNED_SPEED)
    # WHY hold the whole arm: braking a member of the loaded five-bar can let
    # the linkage fold around its partner, which is still holding position.
    return FaultPolicy(
        on_abort=dict.fromkeys(names, "hold"),
        max_speed=speed if math.isfinite(speed) else None,
    )


def admission_guards(rd: Any, config: RobotConfig) -> tuple[FailWhen, ...]:
    """Watch both signs of reported effort against the declared joint bounds."""
    from robot_msgs.control.primitives import Above, Below, FailWhen

    guards = []
    for joint, limit in _joint_bounds(rd, config, "max_effort").items():
        if math.isfinite(limit):
            guards.extend((
                FailWhen(Above(joint, "effort", limit), f"{joint}: effort above arm admission limit {limit:g}"),
                FailWhen(Below(joint, "effort", -limit), f"{joint}: effort below arm admission limit {-limit:g}"),
            ))
    return tuple(guards)


def _joint_bounds(rd: Any, config: RobotConfig, field: str) -> dict[str, float]:
    from robot_msgs.trajectory import JointLimits

    names = config.joints.names
    bounds = dict.fromkeys(names, math.inf)
    copy_limits = config.components.get("limits")
    if copy_limits is not None and not isinstance(copy_limits, JointLimits):
        raise TypeError("arm safety requires a JointLimits component at 'limits'")
    # WHY intersect the bounds: a copy can narrow nominal arm authority.
    for limits in (rd.joint_limits(names), copy_limits):
        values = getattr(limits, field, None)
        if values is not None:
            for joint, value in zip(limits.joint_names, values, strict=True):
                if joint in bounds:
                    bounds[joint] = min(bounds[joint], float(value))
    return bounds


__all__ = ["admission_guards", "fault_policy"]
