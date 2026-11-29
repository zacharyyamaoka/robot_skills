"""Reusable operations callable from scripts, operators, and behavior trees."""

from .calibrate.base import calibration_sequence, identify
from .calibrate.result import CalibrationResult
from .home.base import Home, homing_result
from .home.pendulum import HomePendulumBottom
from .home.homing import home_joints
from .home.result import HomingResult
from .recover.recovery import recover_to_ready
from .recover.result import RecoveryResult
from .skill import Skill

from .calibrate.aruco_check import aruco_check_sequence, identify_as_built
from .system_id.backlash import backlash_sequence, identify_backlash
from .calibrate.belt_plane import belt_plane_sequence, identify_belt_plane
from .pick_place.claw.cycle import claw_cycle_sequence, identify_bus_stops
from .conditions.arm_safety import admission_guards, fault_policy
from .conditions.collision import collision_guard
from .conditions.slip import slip_watch
from .conditions.tracking_fault import tracking_fault
from .system_id.delay_probe import delay_probe_sequence, identify_delay
from .system_id.detents import detent_sweep_sequence, identify_detents
from .recover.five_bar.fold_escape import FoldEscape
from .pick_place.claw.grasp import grasp_sequence, identify_grasp
from .calibrate.hand_eye import hand_eye_sequence, identify_hand_eye
from .home.hardstops.claw import HomeClawStops, identify_claw
from .home.hardstops.joints import HomeHardstops
from .pick_place.hover import aim_j2_detent, hover_sequence, identify_hover
from .pick_place.inputs.grasp_pose import grasp_pose_input
from .pick_place.inputs.sighting import sighting_from_look
from .calibrate.kinematic import identify_kinematics, kinematic_calibration_sequence
from .system_id.limit_probe import identify_limits, limit_probe_sequence
from .system_id.mass_id import identify_masses, mass_id_sequence
from .pick_place.claw.place import choose_spot, identify_release, place_sequence
from .recover.base import Recover
from .recover.return_to_ready import ReturnToReady, at_ready
from .system_id.self_weigh import identify_payload, weigh_sequence
from .system_id.servo_id import identify_servo, servo_id_sequences
from .home.sign_check import identify_sign, sign_check_sequence
from .verify.speed_ladder import identify_rung, speed_ladder_sequences
from .system_id.thermal import identify_thermal, thermal_sequence
from .verify.tracking_check import identify_tracking, tracking_check_sequence
from .transforms.retime import retime
from .home.turn_resolution import crank_probe_sequence, identify_turns

# WHY (Zach 2026-11-29): flat list was hard to navigate; old paths stay importable for homing_agent/robot_bt/etc. until they migrate.
# Each old flat module path (robot_skills.home_pendulum, robot_skills.inputs.sighting, ...) is the SAME module object as its new
# home. Eager is enough: the imports above already load every module, and nothing here loads robot_msgs or numpy.
# `robot_skills.home` and `robot_skills.recover` were modules and are now their type packages, which re-export the old names.
# tests/test_layout_compat.py pins this table.
_OLD_PATHS = {
    "homing_result": "home.result",
    "homing": "home.homing",
    "home_pendulum": "home.pendulum",
    "turn_resolution": "home.turn_resolution",
    "sign_check": "home.sign_check",
    "home_hardstops": "home.hardstops.joints",
    "home_claw": "home.hardstops.claw",
    "recovery_result": "recover.result",
    "recovery": "recover.recovery",
    "return_to_ready": "recover.return_to_ready",
    "fold_escape": "recover.five_bar.fold_escape",
    "calibration": "calibrate.base",
    "calibration_result": "calibrate.result",
    "hand_eye": "calibrate.hand_eye",
    "kinematic_calibration": "calibrate.kinematic",
    "aruco_check": "calibrate.aruco_check",
    "belt_plane": "calibrate.belt_plane",
    "mass_id": "system_id.mass_id",
    "servo_id": "system_id.servo_id",
    "backlash": "system_id.backlash",
    "detents": "system_id.detents",
    "delay_probe": "system_id.delay_probe",
    "limit_probe": "system_id.limit_probe",
    "thermal": "system_id.thermal",
    "self_weigh": "system_id.self_weigh",
    "hover": "pick_place.hover",
    "grasp": "pick_place.claw.grasp",
    "place": "pick_place.claw.place",
    "claw_cycle": "pick_place.claw.cycle",
    "inputs": "pick_place.inputs",
    "inputs.grasp_pose": "pick_place.inputs.grasp_pose",
    "inputs.sighting": "pick_place.inputs.sighting",
    "tracking_check": "verify.tracking_check",
    "speed_ladder": "verify.speed_ladder",
    "trajectory_staging": "verify.trajectory_staging",
}


def _alias_old_paths() -> None:
    import sys
    from importlib import import_module

    for old, new in _OLD_PATHS.items():
        module = import_module(f"{__name__}.{new}")
        sys.modules.setdefault(f"{__name__}.{old}", module)
        parent_name, _, leaf = f"{__name__}.{old}".rpartition(".")
        parent = sys.modules[parent_name]
        # WHY setdefault-style: a package-level name that was a function before the move (homing_result) keeps winning.
        if not hasattr(parent, leaf):
            setattr(parent, leaf, module)


_alias_old_paths()

__all__ = [
    "CalibrationResult",
    "FoldEscape",
    "Home",
    "HomeClawStops",
    "HomeHardstops",
    "HomePendulumBottom",
    "HomingResult",
    "Recover",
    "RecoveryResult",
    "ReturnToReady",
    "Skill",
    "admission_guards",
    "aim_j2_detent",
    "aruco_check_sequence",
    "at_ready",
    "backlash_sequence",
    "belt_plane_sequence",
    "calibration_sequence",
    "choose_spot",
    "claw_cycle_sequence",
    "collision_guard",
    "crank_probe_sequence",
    "delay_probe_sequence",
    "detent_sweep_sequence",
    "fault_policy",
    "grasp_pose_input",
    "grasp_sequence",
    "hand_eye_sequence",
    "home_joints",
    "homing_result",
    "hover_sequence",
    "identify",
    "identify_as_built",
    "identify_backlash",
    "identify_belt_plane",
    "identify_bus_stops",
    "identify_claw",
    "identify_delay",
    "identify_detents",
    "identify_grasp",
    "identify_hand_eye",
    "identify_hover",
    "identify_kinematics",
    "identify_limits",
    "identify_masses",
    "identify_payload",
    "identify_release",
    "identify_rung",
    "identify_servo",
    "identify_sign",
    "identify_thermal",
    "identify_tracking",
    "identify_turns",
    "kinematic_calibration_sequence",
    "limit_probe_sequence",
    "mass_id_sequence",
    "place_sequence",
    "recover_to_ready",
    "retime",
    "servo_id_sequences",
    "sighting_from_look",
    "sign_check_sequence",
    "slip_watch",
    "speed_ladder_sequences",
    "thermal_sequence",
    "tracking_check_sequence",
    "tracking_fault",
    "weigh_sequence",
]
