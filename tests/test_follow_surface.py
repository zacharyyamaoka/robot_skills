"""Unit tests of the follow_surface skill and its step detector, on an ideal Cartesian 'arm' against spring surfaces
(pure numpy + robot_controllers' controller; no MuJoCo)."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("robot_controllers")

from robot_controllers.controllers.cartesian_admittance import (  # noqa: E402
    CartesianAdmittanceConfig,
    CartesianAdmittanceController,
)
from robot_msgs.sensor import JointState  # noqa: E402

from robot_skills.skills.contact.follow_surface import (  # noqa: E402
    FollowSurface,
    FollowSurfaceSpec,
    StepDetectorConfig,
    SurfaceStepDetector,
)

NAMES = ("x", "y", "z")


def _trace(heights, noise_n=1.0, noise_m=2e-5, seed=0, ds=1e-4):
    rng = np.random.default_rng(seed)
    detector = SurfaceStepDetector(StepDetectorConfig(force_n=10.0))
    events = []
    for k, (s, h, f) in enumerate(heights(np.arange(0.0, 0.3, ds))):
        e = detector.update(k * 0.002, s, h + noise_m * rng.standard_normal(), f + noise_n * rng.standard_normal())
        if e is not None:
            events.append(e)
    return detector, events


def test_a_smooth_slope_and_a_crown_are_never_a_step():
    for seed in range(5):
        _, slope = _trace(lambda s: [(x, 0.1 - math.tan(math.radians(6.0)) * x, 10.0) for x in s], seed=seed)
        _, crown = _trace(lambda s: [(x, 0.1 + 0.002 * math.sin(2 * math.pi * x / 0.3), 10.0) for x in s], seed=seed)
        assert slope == [] and crown == []


def test_a_drop_with_lost_force_is_a_step_down_at_the_last_contact():
    _, events = _trace(lambda s: [(x, 0.1, 10.0) if x < 0.15 else (x, 0.1 - 0.2 * (x - 0.15), 0.0) for x in s])
    assert len(events) == 1 and events[0].payload["kind"] == "down"
    assert abs(events[0].payload["edge_s_m"] - 0.15) < 0.001


def test_lost_force_without_a_drop_is_not_a_step():
    _, events = _trace(lambda s: [(x, 0.1, 0.0 if 0.1 < x < 0.12 else 10.0) for x in s])
    assert events == []


def _rotation_for(normal, travel):
    z = -np.asarray(normal, float)
    x = np.asarray(travel, float)
    return np.column_stack([x, np.cross(z, x), z])


def _simulate(spec, surface, steps=6000, k_env=40000.0):
    """An ideal position-tracking 'arm' (joints = tool x, y, z) against a spring plane: surface(p) -> (normal, depth)
    with depth > 0 inside, or None off it."""
    rotation = spec.rotation()

    def kinematics(q):
        jac = np.zeros((6, 3))
        jac[:3, :3] = np.eye(3)
        return np.asarray(q, float).copy(), rotation, jac

    ctrl = CartesianAdmittanceController(None, CartesianAdmittanceConfig(kinematics=kinematics), joint_names=NAMES)
    skill = FollowSurface(spec, ctrl)
    q = np.asarray(spec.start_xyz_m, float) + spec.n * spec.approach_height_m
    log = []
    for _ in range(steps):
        contact = surface(q)
        force = np.zeros(3) if contact is None else contact[0] * k_env * max(0.0, contact[1])
        skill.observe_wrench(np.concatenate([rotation.T @ force, np.zeros(3)]))
        command, _ = skill.tick(JointState(name=NAMES, position=q), 0.002)
        q = np.asarray(command.position, float)
        log.append((q.copy(), float(np.linalg.norm(force)), skill.phase))
    return skill, log


def _plane(normal, point, edge_s=None, travel=None):
    n = np.asarray(normal, float) / np.linalg.norm(normal)

    def surface(p):
        if edge_s is not None and float((p - point) @ travel) > edge_s:
            return None
        return n, float((point - p) @ n)

    return surface


def test_on_a_flat_surface_it_slides_at_the_set_force_and_ends_without_a_step():
    spec = FollowSurfaceSpec(start_xyz_m=(0.0, 0.0, 0.0), end_xyz_m=(0.2, 0.0, 0.0), approach_height_m=0.01)
    skill, log = _simulate(spec, _plane((0, 0, 1), np.zeros(3)))
    forces = np.array([f for _, f, phase in log if phase == "follow"][300:])
    assert forces.size > 500 and abs(forces.mean() - 10.0) < 0.5
    assert [e.name for e in skill.events] == ["surface_contact", "path_end"]


@pytest.mark.parametrize("normal", [(0, 0, 1), (0.5, 0, 0.866), (-1, 0, 0), (0, 0.707, 0.707)])
def test_off_an_edge_at_any_angle_it_names_the_step_and_never_falls_past_the_floor(normal):
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    travel = np.array([0.0, 1.0, 0.0]) - n * n[1]
    travel = travel / np.linalg.norm(travel) if np.linalg.norm(travel) > 0.5 else np.array([1.0, 0.0, 0.0])
    point = np.array([0.3, 0.0, 0.2])
    spec = FollowSurfaceSpec(start_xyz_m=tuple(point), end_xyz_m=tuple(point + 0.2 * travel), normal=tuple(n),
                             approach_height_m=0.01)
    skill, log = _simulate(spec, _plane(n, point, edge_s=0.1, travel=travel))
    assert [e.name for e in skill.events] == ["surface_contact", "surface_step"]
    assert abs(skill.edge.payload["edge_s_m"] - 0.1) < 0.003
    assert min(float((q - point) @ n) for q, _, _ in log) > -0.006 - 1e-6  # the floor: surface - max_drop


def test_the_recheck_backs_up_and_reslides_slower_and_its_edge_is_the_answer():
    spec = FollowSurfaceSpec(start_xyz_m=(0.0, 0.0, 0.0), end_xyz_m=(0.2, 0.0, 0.0), approach_height_m=0.01,
                             recheck=True, recheck_backup_m=0.03, recheck_speed_fraction=0.25)
    skill, log = _simulate(spec, _plane((0, 0, 1), np.zeros(3), edge_s=0.1, travel=np.array([1.0, 0, 0])), steps=12000)
    steps = [e for e in skill.events if e.name == "surface_step"]
    assert len(steps) == 2 and steps[1].payload["recheck"] and not steps[0].payload["recheck"]
    assert skill.edge is steps[1] and abs(steps[1].payload["edge_s_m"] - 0.1) < 0.003
    assert "recheck_follow" in {phase for _, _, phase in log} and skill.status == "done"


def test_the_normal_can_be_refined_from_the_force():
    # the plane is tilted 10 deg from what the spec says; with normal_source="force" the skill's axis converges to it
    true_n = np.array([math.sin(math.radians(10)), 0.0, math.cos(math.radians(10))])
    spec = FollowSurfaceSpec(start_xyz_m=(0.0, 0.0, 0.0), end_xyz_m=(0.0, 0.2, 0.0), approach_height_m=0.01,
                             normal_source="force")
    skill, _ = _simulate(spec, _plane(true_n, np.zeros(3)))
    assert float(skill._n @ true_n) > math.cos(math.radians(1.0))


def test_the_spec_is_validated():
    with pytest.raises(ValueError):
        FollowSurfaceSpec(start_xyz_m=(0, 0, 0), end_xyz_m=(1, 0, 0), normal=(0, 0, 0))
    with pytest.raises(ValueError):
        FollowSurfaceSpec(start_xyz_m=(0, 0, 0), end_xyz_m=(1, 0, 0), recheck_speed_fraction=0.0)
