"""Pin the 2026-11-29 category layout's backward compatibility.

WHY (Zach 2026-11-29): flat list was hard to navigate; old paths stay importable for homing_agent/robot_bt/etc. until they migrate.
The baselines below were captured from main @ 8dae654 (the flat layout) before any file moved.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import types
from pathlib import Path

import robot_skills
from robot_skills.recover import Recover
from robot_skills.home import Home

SRC = Path(__file__).resolve().parents[1] / "src"

# old flat path -> new categorized path (a copy of robot_skills._OLD_PATHS, so an edit there has to be made here too)
OLD_PATHS = {'homing_result': 'home.result',
 'homing': 'home.homing',
 'home_pendulum': 'home.pendulum',
 'turn_resolution': 'home.turn_resolution',
 'sign_check': 'home.sign_check',
 'home_hardstops': 'home.hardstops.joints',
 'home_claw': 'home.hardstops.claw',
 'recovery_result': 'recover.result',
 'recovery': 'recover.recovery',
 'return_to_ready': 'recover.return_to_ready',
 'fold_escape': 'recover.five_bar.fold_escape',
 'calibration': 'calibrate.base',
 'calibration_result': 'calibrate.result',
 'hand_eye': 'calibrate.hand_eye',
 'kinematic_calibration': 'calibrate.kinematic',
 'aruco_check': 'calibrate.aruco_check',
 'belt_plane': 'calibrate.belt_plane',
 'mass_id': 'system_id.mass_id',
 'servo_id': 'system_id.servo_id',
 'backlash': 'system_id.backlash',
 'detents': 'system_id.detents',
 'delay_probe': 'system_id.delay_probe',
 'limit_probe': 'system_id.limit_probe',
 'thermal': 'system_id.thermal',
 'self_weigh': 'system_id.self_weigh',
 'hover': 'pick_place.hover',
 'grasp': 'pick_place.claw.grasp',
 'place': 'pick_place.claw.place',
 'claw_cycle': 'pick_place.claw.cycle',
 'inputs': 'pick_place.inputs',
 'inputs.grasp_pose': 'pick_place.inputs.grasp_pose',
 'inputs.sighting': 'pick_place.inputs.sighting',
 'tracking_check': 'verify.tracking_check',
 'speed_ladder': 'verify.speed_ladder',
 'trajectory_staging': 'verify.trajectory_staging'}

# import robot_skills before the move: __all__ in order, and every public package attribute -> "module" or its qualname
BASELINE_ALL = ['CalibrationResult',
 'FoldEscape',
 'Home',
 'HomeClawStops',
 'HomeHardstops',
 'HomePendulumBottom',
 'HomingResult',
 'Recover',
 'RecoveryResult',
 'ReturnToReady',
 'Skill',
 'admission_guards',
 'aim_j2_detent',
 'aruco_check_sequence',
 'at_ready',
 'backlash_sequence',
 'belt_plane_sequence',
 'calibration_sequence',
 'choose_spot',
 'claw_cycle_sequence',
 'collision_guard',
 'crank_probe_sequence',
 'delay_probe_sequence',
 'detent_sweep_sequence',
 'fault_policy',
 'grasp_pose_input',
 'grasp_sequence',
 'hand_eye_sequence',
 'home_joints',
 'homing_result',
 'hover_sequence',
 'identify',
 'identify_as_built',
 'identify_backlash',
 'identify_belt_plane',
 'identify_bus_stops',
 'identify_claw',
 'identify_delay',
 'identify_detents',
 'identify_grasp',
 'identify_hand_eye',
 'identify_hover',
 'identify_kinematics',
 'identify_limits',
 'identify_masses',
 'identify_payload',
 'identify_release',
 'identify_rung',
 'identify_servo',
 'identify_sign',
 'identify_thermal',
 'identify_tracking',
 'identify_turns',
 'kinematic_calibration_sequence',
 'limit_probe_sequence',
 'mass_id_sequence',
 'place_sequence',
 'recover_to_ready',
 'retime',
 'servo_id_sequences',
 'sighting_from_look',
 'sign_check_sequence',
 'slip_watch',
 'speed_ladder_sequences',
 'thermal_sequence',
 'tracking_check_sequence',
 'tracking_fault',
 'weigh_sequence']
BASELINE_ATTRIBUTES = {'CalibrationResult': 'CalibrationResult',
 'FoldEscape': 'FoldEscape',
 'Home': 'Home',
 'HomeClawStops': 'HomeClawStops',
 'HomeHardstops': 'HomeHardstops',
 'HomePendulumBottom': 'HomePendulumBottom',
 'HomingResult': 'HomingResult',
 'Recover': 'Recover',
 'RecoveryResult': 'RecoveryResult',
 'ReturnToReady': 'ReturnToReady',
 'Skill': 'Skill',
 'admission_guards': 'admission_guards',
 'aim_j2_detent': 'aim_j2_detent',
 'aruco_check': 'module',
 'aruco_check_sequence': 'aruco_check_sequence',
 'at_ready': 'at_ready',
 'backlash': 'module',
 'backlash_sequence': 'backlash_sequence',
 'belt_plane': 'module',
 'belt_plane_sequence': 'belt_plane_sequence',
 'calibration': 'module',
 'calibration_result': 'module',
 'calibration_sequence': 'calibration_sequence',
 'choose_spot': 'choose_spot',
 'claw_cycle': 'module',
 'claw_cycle_sequence': 'claw_cycle_sequence',
 'collision_guard': 'collision_guard',
 'conditions': 'module',
 'crank_probe_sequence': 'crank_probe_sequence',
 'delay_probe': 'module',
 'delay_probe_sequence': 'delay_probe_sequence',
 'detent_sweep_sequence': 'detent_sweep_sequence',
 'detents': 'module',
 'fault_policy': 'fault_policy',
 'fold_escape': 'module',
 'grasp': 'module',
 'grasp_pose_input': 'grasp_pose_input',
 'grasp_sequence': 'grasp_sequence',
 'hand_eye': 'module',
 'hand_eye_sequence': 'hand_eye_sequence',
 'home': 'module',
 'home_claw': 'module',
 'home_hardstops': 'module',
 'home_joints': 'home_joints',
 'home_pendulum': 'module',
 'homing': 'module',
 'homing_result': 'homing_result',
 'hover': 'module',
 'hover_sequence': 'hover_sequence',
 'identify': 'identify',
 'identify_as_built': 'identify_as_built',
 'identify_backlash': 'identify_backlash',
 'identify_belt_plane': 'identify_belt_plane',
 'identify_bus_stops': 'identify_bus_stops',
 'identify_claw': 'identify_claw',
 'identify_delay': 'identify_delay',
 'identify_detents': 'identify_detents',
 'identify_grasp': 'identify_grasp',
 'identify_hand_eye': 'identify_hand_eye',
 'identify_hover': 'identify_hover',
 'identify_kinematics': 'identify_kinematics',
 'identify_limits': 'identify_limits',
 'identify_masses': 'identify_masses',
 'identify_payload': 'identify_payload',
 'identify_release': 'identify_release',
 'identify_rung': 'identify_rung',
 'identify_servo': 'identify_servo',
 'identify_sign': 'identify_sign',
 'identify_thermal': 'identify_thermal',
 'identify_tracking': 'identify_tracking',
 'identify_turns': 'identify_turns',
 'inputs': 'module',
 'kinematic_calibration': 'module',
 'kinematic_calibration_sequence': 'kinematic_calibration_sequence',
 'limit_probe': 'module',
 'limit_probe_sequence': 'limit_probe_sequence',
 'mass_id': 'module',
 'mass_id_sequence': 'mass_id_sequence',
 'place': 'module',
 'place_sequence': 'place_sequence',
 'recover': 'module',
 'recover_to_ready': 'recover_to_ready',
 'recovery': 'module',
 'recovery_result': 'module',
 'retime': 'retime',
 'return_to_ready': 'module',
 'self_weigh': 'module',
 'servo_id': 'module',
 'servo_id_sequences': 'servo_id_sequences',
 'sighting_from_look': 'sighting_from_look',
 'sign_check': 'module',
 'sign_check_sequence': 'sign_check_sequence',
 'skill': 'module',
 'slip_watch': 'slip_watch',
 'speed_ladder': 'module',
 'speed_ladder_sequences': 'speed_ladder_sequences',
 'thermal': 'module',
 'thermal_sequence': 'thermal_sequence',
 'tracking_check': 'module',
 'tracking_check_sequence': 'tracking_check_sequence',
 'tracking_fault': 'tracking_fault',
 'transforms': 'module',
 'turn_resolution': 'module',
 'weigh_sequence': 'weigh_sequence'}

# Home.for_robot / Recover.for_robot pick the first implementation that fits, in definition order: the order must not change
BASELINE_IMPLEMENTATIONS = {"Home": ["HomePendulumBottom", "HomeHardstops", "HomeClawStops"], "Recover": ["FoldEscape", "ReturnToReady"]}


def test_alias_table_is_the_package_table():
    assert robot_skills._OLD_PATHS == OLD_PATHS


def test_every_old_path_is_the_same_module_object_as_its_new_path():
    for old, new in OLD_PATHS.items():
        old_module = importlib.import_module(f"robot_skills.{old}")
        new_module = importlib.import_module(f"robot_skills.skills.{new}")
        assert old_module is new_module, old
        # the 2026-11-29 path (robot_skills.home.pendulum) is the same module too, since the skills/ move (2026-12-01)
        assert importlib.import_module(f"robot_skills.{new}") is new_module, new
        assert old_module.__name__ == f"robot_skills.skills.{new}"
        assert old_module.__spec__.name == f"robot_skills.skills.{new}"


def test_old_from_imports_and_package_modules_still_resolve():
    from robot_skills import hand_eye, home_pendulum, inputs  # noqa: PLC0415  (robot_bt / homing_agent spellings)
    from robot_skills.home import Home as OldHome, homing_result  # noqa: PLC0415
    from robot_skills.inputs.sighting import sighting_from_look  # noqa: PLC0415
    from robot_skills.recover import Recover as OldRecover  # noqa: PLC0415
    from robot_skills.speed_ladder import identify_rung, speed_ladder_sequences, speed_scales  # noqa: F401, PLC0415
    from robot_skills.trajectory_staging import MotionContext, run_staged_trajectory  # noqa: F401, PLC0415

    assert hand_eye is importlib.import_module("robot_skills.calibrate.hand_eye")
    assert hand_eye is importlib.import_module("robot_skills.skills.calibrate.hand_eye")
    assert home_pendulum.HomePendulumBottom is robot_skills.HomePendulumBottom
    assert inputs is importlib.import_module("robot_skills.pick_place.inputs")
    assert OldHome is Home and OldRecover is Recover and homing_result is robot_skills.homing_result
    assert sighting_from_look is robot_skills.sighting_from_look


def test_package_level_reexports_are_unchanged():
    assert robot_skills.__all__ == BASELINE_ALL
    for name, kind in BASELINE_ATTRIBUTES.items():
        value = getattr(robot_skills, name)
        if kind == "module":
            assert isinstance(value, types.ModuleType), name
        else:
            assert not isinstance(value, types.ModuleType), name
            assert getattr(value, "__qualname__", type(value).__name__) == kind, name
    # the ruler can fail: a function shadowed by a same-named subpackage would read as a module
    assert isinstance(robot_skills.identify, types.FunctionType)
    assert isinstance(robot_skills.homing_result, types.FunctionType)


def test_implementation_order_is_unchanged():
    assert [t.__name__ for t in Home.implementations()] == BASELINE_IMPLEMENTATIONS["Home"]
    assert [t.__name__ for t in Recover.implementations()] == BASELINE_IMPLEMENTATIONS["Recover"]


def test_old_paths_import_in_a_fresh_interpreter_without_the_package_first():
    code = ("import importlib, sys; import robot_skills.home_pendulum as a, robot_skills.inputs.sighting as b; "
            "assert a is sys.modules['robot_skills.skills.home.pendulum'] is sys.modules['robot_skills.home.pendulum']; "
            "assert b is sys.modules['robot_skills.skills.pick_place.inputs.sighting'] is sys.modules['robot_skills.pick_place.inputs.sighting']; "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('robot_msgs', 'numpy', 'sim2real')); assert not bad, bad")
    done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(SRC)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_python_dash_m_still_runs():
    done = subprocess.run([sys.executable, "-m", "robot_skills", "--help"], env={"PYTHONPATH": str(SRC)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "recover-to-ready" in done.stdout and "home-joints" in done.stdout
