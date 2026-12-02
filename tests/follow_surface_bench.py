"""The follow_surface skill on robot_controllers' UR5e + 2F-85 MuJoCo bench (tests and media only; the skill itself
imports no bench). `driver(scene, ...)` is a `run_surface` driver_factory."""

from __future__ import annotations

from robot_controllers.bench.surface import TIP_HALF_LENGTH_X_M, UR5E_JOINTS, admittance_config
from robot_controllers.controllers.cartesian_admittance import CartesianAdmittanceController

from robot_skills.skills.contact.follow_surface import FollowSurface, FollowSurfaceSpec, StepDetectorConfig


def spec_for(scene, **overrides) -> FollowSurfaceSpec:
    base = dict(start_xyz_m=tuple(scene.start), end_xyz_m=tuple(scene.end), normal=tuple(scene.normal),
                force_n=scene.force_n, speed_m_s=scene.speed_m_s, approach_height_m=scene.approach_height_m,
                detector=StepDetectorConfig(force_n=scene.force_n, tip_extent_m=TIP_HALF_LENGTH_X_M))
    base.update(overrides)
    return FollowSurfaceSpec(**base)


def driver(**overrides):
    """A driver_factory: the skill on the general controller, the scene's plane as its spec."""
    def make(scene, model):
        controller = CartesianAdmittanceController(None, admittance_config(scene, model), joint_names=UR5E_JOINTS)
        return FollowSurface(spec_for(scene, **overrides), controller)

    return make
