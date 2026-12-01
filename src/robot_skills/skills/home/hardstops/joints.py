"""Build a joint plan that finds physical stops and defines their encoder coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..base import Home

if TYPE_CHECKING:
    from robot_msgs.control import JointCommandSequence


_PILOT_JOINTS = (
    ("j1", "revolute_3", -1),
    ("j2", "revolute_6", 1),
    ("c1", "revolute_7", 1),
    ("w1", "revolute_11", 1),
    ("w2", "revolute_14", -1),
    ("w3", "revolute_17", 1),
)
_ARM = tuple(role for role, _, _ in _PILOT_JOINTS)
_WRIST = _ARM[3:]
_CLAW = ("claw", "revolute_5", -1)
_POSES = ("home", "homing", "ready_to_pick")

# Stock settings from bam_fb_v2's homing recipe at bam_ws c9014aeb5.
_SHOULDER_CAP = 12.3
_WRIST_CAP = 1.0
_CLAW_CAP = 0.3
_CLAW_SPEED = math.radians(30)
_CLAW_TRAVEL = math.radians(100)
_WALK_SPEED = math.radians(36)
_WAYPOINT = math.radians(4)
_WRIST_TRAVEL = math.radians(350)
_MAX_SPEED = 1.5
_PILOT_CONTROL_PERIOD = 1.0 / 50.0


def _roles(config):
    """Bind the stock roles to configured joint names, including namespaced copies."""
    roles = {}
    for joint in config.joints.names:
        axis = joint.rsplit("/", 1)[-1]
        for role, urdf, _ in (*_PILOT_JOINTS, _CLAW):
            if axis in (role, urdf):
                if role in roles:
                    raise ValueError(f"multiple configured axes match the {role} homing role")
                roles[role] = joint
    return roles


def _limits(description, config, roles):
    limits = {}
    source = config.components.get("hardstops")
    axes = getattr(description, "joints", {})
    urdf_names = {role: urdf for role, urdf, _ in (*_PILOT_JOINTS, _CLAW)}
    for role, joint in roles.items():
        axis = joint.rsplit("/", 1)[-1]
        if source is not None:
            lower, upper = (source.q_rad(joint, side) for side in (-1, 1))
        else:
            spec = axes.get(axis, axes.get(urdf_names.get(role, axis)))
            lower, upper = getattr(spec, "lower", None), getattr(spec, "upper", None)
        limits[role] = {-1: lower, 1: upper}
    return limits


def _seek_direction(parameters, role, default):
    direction = parameters.get("seek", {}).get(role, default)
    if direction not in (-1, 1):
        raise ValueError(f"{role} hard-stop direction must be -1 or +1")
    return int(direction)


def _stop(limits, role, direction):
    position = limits[role][direction]
    if position is None or not math.isfinite(position):
        raise ValueError(f"{role} needs a measured or nominal physical stop on side {direction:+d}")
    return float(position)


def _pose(config, name):
    record = config.components[name]
    return {role: float(record.position_of(urdf)) for role, urdf, _ in _PILOT_JOINTS
            if urdf in record.joint_names}


@dataclass(frozen=True)
class HomeHardstops(Home):
    """Home a known BAM arm, wrist, claw, or joint with an explicit physical stop.

    ``seek`` overrides the stock directions by joint role. ``gravity`` supplies
    the optional BAM model from role positions in rad to torques in N·m.
    Other one-joint copies must provide a StopMap in ``hardstops`` and set
    ``seek_speed_rad_s``, ``seek_effort_nm`` and ``seek_travel_rad`` in parameters.
    """

    @classmethod
    def fits(cls, description, config, parameters=None) -> bool:
        if config is None or "joints" not in config.components:
            return False
        name = getattr(description, "name", "") or config.name
        joints = config.joints.names
        if name == "bam_fb_v2":
            roles = _roles(config)
            return set(_ARM) <= roles.keys() and len(roles) == len(joints)
        if name.startswith("ur_wrist_test_rig"):
            return set(_roles(config)) == set(_WRIST) and len(joints) == len(_WRIST)
        if name == "claw":
            return set(_roles(config)) == {"claw"} and len(joints) == 1
        # WHY require physical-stop metadata: ordinary URDF limits can be software limits.
        declared = config.components.get("hardstops")
        return (len(joints) == 1 and declared is not None and
                any(declared.q_rad(joints[0], side) is not None for side in (-1, 1)))

    def __call__(self, description, config, parameters=None) -> JointCommandSequence:
        from robot_msgs.control import JointCommandSequence
        from robot_msgs.control.helpers import find_hardstop, move_to, step

        settings = {} if parameters is None else parameters
        name = getattr(description, "name", "") or config.name
        if name == "bam_fb_v2":
            return _bam_sequence(description, config, settings)
        if name == "claw" and self.fits(description, config, settings):
            roles = _roles(config)
            limits = _limits(description, config, roles)
            direction = _seek_direction(settings, "claw", _CLAW[2])
            seek = find_hardstop(roles["claw"], direction, _CLAW_SPEED, _CLAW_CAP,
                                 _CLAW_TRAVEL, define=_stop(limits, "claw", direction))
            return JointCommandSequence(name="BAM claw hard-stop home", steps=seek)
        if name.startswith("ur_wrist_test_rig"):
            roles = _roles(config)
            limits = _limits(description, config, roles)
            steps = []
            for role, _, default in _PILOT_JOINTS[3:]:
                direction = _seek_direction(settings, role, default)
                joint = roles[role]
                steps.extend((
                    step(f"{role.upper()} finds its stop", find_hardstop(
                        joint, direction, _WALK_SPEED, _WRIST_CAP, _WRIST_TRAVEL,
                        define=_stop(limits, role, direction),
                    )),
                    step(f"{role.upper()} to zero", move_to(joint, 0.0, _WALK_SPEED, _WRIST_CAP)),
                ))
            return JointCommandSequence(name="UR wrist hard-stop home", steps=steps, max_speed=_MAX_SPEED)
        if not self.fits(description, config, settings):
            raise ValueError(f"hard-stop home has no physical-stop recipe for {name!r}")

        joint, = config.joints.names
        limits = _limits(description, config, {joint: joint})
        default = -1 if limits[joint][-1] is not None else 1
        direction = _seek_direction(settings, joint, default)
        seek_settings = ("seek_speed_rad_s", "seek_effort_nm", "seek_travel_rad")
        for key in seek_settings:
            value = settings.get(key)
            if value is None or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{joint} hard-stop seek requires a positive finite {key}")
        seek = find_hardstop(
            joint, direction, settings["seek_speed_rad_s"], settings["seek_effort_nm"],
            settings["seek_travel_rad"], define=_stop(limits, joint, direction),
        )
        return JointCommandSequence(name=f"{joint} hard-stop home", steps=seek)


def _bam_sequence(description, config, settings):
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.helpers import at_once, brake, find_hardstop, hold, limp, move_by, move_to, step, wait

    joints = _roles(config)
    limits = _limits(description, config, joints)
    directions = {role: _seek_direction(settings, role, default)
                  for role, _, default in (*_PILOT_JOINTS, _CLAW) if role in joints}
    stops = {role: _stop(limits, role, direction) for role, direction in directions.items()}
    missing = [name for name in _POSES if name not in config.components]
    if missing:
        raise ValueError(f"BAM hard-stop home needs named poses: {', '.join(missing)}")
    home, homing, ready = (_pose(config, name) for name in _POSES)
    gravity = settings.get("gravity")
    caps = dict.fromkeys(_ARM[:3], _SHOULDER_CAP) | dict.fromkeys(_WRIST, _WRIST_CAP)

    def feedforward(*poses):
        models = [gravity(pose) for pose in poses] if gravity is not None else []
        return {role: sum(float(model[role]) for model in models) / len(models) if models else 0.0
                for role in _ARM}

    def walk(start, end, moving):
        # WHY recompute gravity at each waypoint: one feedforward across the full travel
        # left the stock twin's shoulder short of its target.
        spans = {role: abs(end[role] - start[role]) for role in moving}
        length = max(spans.values()) or 1.0
        count = max(1, math.ceil(length / _WAYPOINT))
        steps = []
        for index in range(1, count + 1):
            point = dict(start)
            for role in moving:
                point[role] += (end[role] - start[role]) * index / count
            effort = feedforward(point)
            tolerance = math.radians(1) if index == count else _WAYPOINT
            steps.extend(at_once(*(move_to(
                joints[role], point[role], max(_WALK_SPEED * spans[role] / length, 1e-3),
                caps[role], effort[role], tolerance=tolerance,
            ) for role in moving)))
        return steps

    def seek(role, speed, cap, travel, *, define=True, **options):
        return find_hardstop(
            joints[role], directions[role], speed, cap, travel,
            define=stops[role] if define else None, **options,
        )

    def wrist_zero(role):
        return move_to(joints[role], 0.0, _WALK_SPEED, _WRIST_CAP, wrist_effort[role])

    ease = -directions["c1"] * math.radians(3)
    eased_stops = {**homing, "j2": stops["j2"], "c1": stops["c1"] + ease}
    at_home = homing | home
    j1_stop = {**homing, "j1": stops["j1"]}
    wrist_centered = homing | dict.fromkeys(_WRIST, 0.0)
    homing_effort = feedforward(homing)
    shoulder_effort = feedforward(homing, j1_stop)
    wrist_effort = feedforward(wrist_centered)
    ready_effort = feedforward(ready)
    braked = [joints[role] for role in (*_WRIST, "claw") if role in joints]
    *j2_contact, j2_define_and_hold = seek("j2", math.radians(18), 10.0, math.radians(230))
    # WHY leave the bounded seek loaded through the encoder write: with C1 limp,
    # dropping the seek effort in that same frame lets gravity pull J2 off the stop.
    j2_home = [*j2_contact, replace(j2_define_and_hold, commands=()),
               *wait(_PILOT_CONTROL_PERIOD, name="Keep J2 seated through the encoder write"),
               replace(j2_define_and_hold, reduce=None)]

    steps = [
        step("Brake the wrist and claw", brake(*braked)),
        step("Support J1", hold(joints["j1"], _SHOULDER_CAP)),
        step("Release C1", limp(joints["c1"])),
        step("Find J2's stop", j2_home),
        step("Find C1's stop with J2 held", seek("c1", _WALK_SPEED, 7.0, math.radians(320))),
        step("Ease C1 off its stop", move_by(joints["c1"], ease, _WALK_SPEED / 4.0,
                                             _SHOULDER_CAP, feedforward(eased_stops)["c1"])),
        step("Five-bar to home", walk(eased_stops, at_home, ("j2", "c1"))),
        step("Five-bar to the homing posture", walk(at_home, homing, ("j2", "c1"))),
        step("Support J2 and C1 during J1's seek",
             hold(joints["j2"], _SHOULDER_CAP, shoulder_effort["j2"]),
             hold(joints["c1"], _SHOULDER_CAP, shoulder_effort["c1"])),
        step("Find J1's top stop", seek("j1", math.radians(7.2), 11.0, math.radians(110),
                                        contact_effort=9.0)),
        step("J1 back to the homing posture", move_to(joints["j1"], homing["j1"],
             math.radians(10.8), _SHOULDER_CAP, homing_effort["j1"])),
        step("Support J2 and C1 at the homing posture",
             hold(joints["j2"], _SHOULDER_CAP, homing_effort["j2"]),
             hold(joints["c1"], _SHOULDER_CAP, homing_effort["c1"])),
    ]
    if "claw" in joints:
        steps.append(step("Close the claw onto its stop",
                          seek("claw", _CLAW_SPEED, _CLAW_CAP, _CLAW_TRAVEL)))

    # WHY park W1 first: the first touch can be the forearm, so it must not define the encoder.
    steps.extend((
        step("Hold W2 and W3", hold(joints["w2"], _WRIST_CAP), hold(joints["w3"], _WRIST_CAP)),
        step("Park W1", seek("w1", _WALK_SPEED, _WRIST_CAP, _WRIST_TRAVEL, define=False, name="park w1")),
        step("Back W1 away", move_by(joints["w1"], -directions["w1"] * math.radians(135),
                                      math.radians(18), _WRIST_CAP)),
    ))
    for role in ("w2", "w1", "w3"):
        steps.extend((
            step(f"Find {role.upper()}'s stop", seek(role, _WALK_SPEED, _WRIST_CAP, _WRIST_TRAVEL)),
            step(f"{role.upper()} to zero", wrist_zero(role)),
        ))
    steps.append(step("Walk to READY", walk(wrist_centered, ready, _ARM)))
    steps.extend(step("Hold READY", hold(joints[role], caps[role], ready_effort[role])) for role in _ARM)
    return JointCommandSequence(name="BAM five-bar hard-stop home", steps=steps, max_speed=_MAX_SPEED)
