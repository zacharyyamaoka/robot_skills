"""Everything the robot can do, in three layers: skills/ (one capability each), tasks/ (a job with a done-condition,
composed from skills, often a robot_bt tree), missions/ (a goal and when to stop, composed from tasks).

WHY three layers in one package (Zach, 2026-12-01, reports/skills-tasks-missions-layout-2026-11-30.html, Proposal A):
"robot_bt ... is the package for making the bts but shouldn't itself hold the made bts ... I put them all in robot skills
/missions /tasks /skills". Imports only point downward (tests/test_layers.py), so `import robot_skills` and every skill
stay light: no robot_bt, no task, no mission is imported here.
"""

from .skills.calibrate.base import calibration_sequence, identify
from .skills.calibrate.result import CalibrationResult
from .skills.home.base import Home, homing_result
from .skills.home.pendulum import HomePendulumBottom
from .skills.home.homing import home_joints
from .skills.home.result import HomingResult
from .skills.recover.recovery import recover_to_ready
from .skills.recover.result import RecoveryResult
from .skills.skill import Skill

from .skills.calibrate.aruco_check import aruco_check_sequence, identify_as_built
from .skills.system_id.backlash import backlash_sequence, identify_backlash
from .skills.calibrate.belt_plane import belt_plane_sequence, identify_belt_plane
from .skills.conditions.arm_safety import admission_guards, fault_policy
from .skills.conditions.collision import collision_guard
from .skills.conditions.slip import slip_watch
from .skills.conditions.tracking_fault import tracking_fault
from .skills.system_id.delay_probe import delay_probe_sequence, identify_delay
from .skills.system_id.detents import detent_sweep_sequence, identify_detents
from .skills.recover.five_bar.fold_escape import FoldEscape
from .skills.calibrate.hand_eye import hand_eye_sequence, identify_hand_eye
from .skills.home.hardstops.claw import HomeClawStops, identify_claw
from .skills.home.hardstops.joints import HomeHardstops
from .skills.calibrate.kinematic import identify_kinematics, kinematic_calibration_sequence
from .skills.system_id.limit_probe import identify_limits, limit_probe_sequence
from .skills.system_id.mass_id import identify_masses, mass_id_sequence
from .skills.recover.base import Recover
from .skills.recover.return_to_ready import ReturnToReady, at_ready
from .skills.system_id.self_weigh import identify_payload, weigh_sequence
from .skills.system_id.servo_id import identify_servo, servo_id_sequences
from .skills.home.sign_check import identify_sign, sign_check_sequence
from .skills.verify.speed_ladder import identify_rung, speed_ladder_sequences
from .skills.system_id.thermal import identify_thermal, thermal_sequence
from .skills.verify.tracking_check import identify_tracking, tracking_check_sequence
from .skills.transforms.retime import retime
from .skills.home.turn_resolution import crank_probe_sequence, identify_turns

# WHY (Zach 2026-11-29): flat list was hard to navigate; old paths stay importable for homing_agent/robot_bt/etc. until they migrate.
# Each old flat module path (robot_skills.home_pendulum, robot_skills.inputs.sighting, ...) is the SAME module object as its new
# home. `robot_skills.home` and `robot_skills.recover` were modules and are now their type packages, which re-export the old names.
# tests/test_layout_compat.py pins this table.
#
# WHY (Zach 2026-12-01, Proposal A): the skill folders moved down one level, into skills/ (robot_skills.home ->
# robot_skills.skills.home). Every module under skills/ keeps its old path too, as the same module object: the
# packages are aliased here, and `_OldPathFinder` maps any deeper old path (robot_skills.home.pendulum) on import, so
# nothing heavy is imported early and nothing is loaded twice. Values below are paths under skills/.
SKILL_PACKAGES = ("calibrate", "conditions", "home", "pick_place", "recover", "system_id", "transforms", "verify", "skill")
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


def _new_name(old: str) -> str | None:
    """The module an old path `robot_skills.<x>` now lives at (`robot_skills.skills.<x>`), or None if it never moved."""
    prefix = f"{__name__}."
    if not old.startswith(prefix):
        return None
    rest = old[len(prefix):]
    for flat, moved in sorted(_OLD_PATHS.items(), key=lambda item: -len(item[0])):  # longest first: inputs.sighting
        if rest == flat or rest.startswith(flat + "."):
            return f"{__name__}.skills.{moved}{rest[len(flat):]}"
    head = rest.split(".", 1)[0]
    return f"{__name__}.skills.{rest}" if head in SKILL_PACKAGES else None


class _OldPathFinder:
    """`import robot_skills.home.pendulum` returns robot_skills.skills.home.pendulum itself (one module, two names)."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        new = _new_name(fullname)
        if new is None:
            return None
        from importlib.util import spec_from_loader

        return spec_from_loader(fullname, cls())

    def create_module(self, spec):
        import importlib

        module = importlib.import_module(_new_name(spec.name))
        self.real_spec = module.__spec__
        # WHY again here: a module first loaded now (the pick skills load on first use) gets its other old names too
        # (robot_skills.inputs.sighting is also robot_skills.pick_place.inputs.sighting), as the eager imports gave it.
        _alias_old_paths()
        return module

    def exec_module(self, module):
        # WHY: the import system stamped the alias spec on the real module; give it its own back (reload, pickling)
        module.__spec__ = self.real_spec


def _alias_old_paths() -> None:
    import sys

    if not any(isinstance(finder, _OldPathFinder) or finder is _OldPathFinder for finder in sys.meta_path):
        sys.meta_path.insert(0, _OldPathFinder)
    moved = f"{__name__}.skills."
    loaded = [name[len(moved):] for name in list(sys.modules) if name.startswith(moved)]
    for old in (*SKILL_PACKAGES, *loaded, *_OLD_PATHS):
        new = _new_name(f"{__name__}.{old}")
        module = sys.modules.get(new)
        if module is None:
            continue  # not imported yet: the finder maps it on first import
        sys.modules.setdefault(f"{__name__}.{old}", module)
        owner_name, _, leaf = f"{__name__}.{old}".rpartition(".")
        owner = sys.modules.get(owner_name)
        # WHY setdefault-style: a package-level name that was a function before the move (homing_result) keeps winning.
        # WHY vars(), not hasattr: the package's __getattr__ would import the very module being aliased.
        if owner is not None and leaf not in vars(owner):
            setattr(owner, leaf, module)


_alias_old_paths()

# Probe surfaces (skills/calibrate/probe_surfaces): `from robot_skills import plan_probe_surfaces, Surface, Taps`.
# WHY resolved on first use and not imported above, and why they are not in __all__ (2026-12-02): the planner reuses
# touch_scene, which imports numpy and robot_msgs, and tests/test_layout_compat.py pins both that `import robot_skills`
# loads neither and that __all__ is the 2026-11-29 baseline. So `import robot_skills` stays as light as it was and the
# names load their package the first time one is asked for (PEP 562).
_PROBE_SURFACES = (
    "Follow",
    "ProbeContact",
    "ProbeContacts",
    "ProbeSurfacesPlan",
    "ProbeSwipe",
    "ProbeTap",
    "Surface",
    "Taps",
    "plan_probe_surfaces",
    "probe_contacts",
    "rederive_contacts",
    "tap_layout",
)


# Pick skills (skills/pick_place): `from robot_skills import grasp_sequence, hover` work exactly as before.
# WHY resolved on first use and not imported above (Milestone 2, 2026-12-10, tests/test_import_light.py): a robot that is
# only homed and calibrated (the CAN 11 pendulum) should load nothing of picking. Each name maps to its module under skills/;
# the old module paths (robot_skills.hover, robot_skills.pick_place, ...) resolve through _OLD_PATHS / SKILL_PACKAGES below.
_PICK_SKILLS = {
    "claw_cycle_sequence": "pick_place.claw.cycle",
    "identify_bus_stops": "pick_place.claw.cycle",
    "grasp_sequence": "pick_place.claw.grasp",
    "identify_grasp": "pick_place.claw.grasp",
    "aim_j2_detent": "pick_place.hover",
    "hover_sequence": "pick_place.hover",
    "identify_hover": "pick_place.hover",
    "grasp_pose_input": "pick_place.inputs.grasp_pose",
    "sighting_from_look": "pick_place.inputs.sighting",
    "choose_spot": "pick_place.claw.place",
    "identify_release": "pick_place.claw.place",
    "place_sequence": "pick_place.claw.place",
}


def __getattr__(name: str):
    from importlib import import_module

    if name in _PROBE_SURFACES:
        value = getattr(import_module(f"{__name__}.skills.calibrate.probe_surfaces"), name)
    elif name in _PICK_SKILLS:
        value = getattr(import_module(f"{__name__}.skills.{_PICK_SKILLS[name]}"), name)
    elif name in _OLD_PATHS or name in SKILL_PACKAGES:
        # an old module path used as an attribute (robot_skills.hover) before anything imported it: _OldPathFinder maps it
        value = import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _alias_old_paths()  # the module just loaded answers to its old paths too
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_PICK_SKILLS, *_OLD_PATHS, *SKILL_PACKAGES} - {"inputs.grasp_pose", "inputs.sighting"})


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
