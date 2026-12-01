"""P2 place and release on separate stock five-bar and claw twins.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P2 robot_skills tests/test_place.py

The spot is a solved joint-space NamedPose. The arm copy exposes nominal
gravity_effort(named_positions), and the claw copy exposes claw_calibration
and jaw_reach_m as for grasp. The twin's actual tool site scores placement.

The stock item's contact plane impedes closure only. A bounded clearance
touch after opening distinguishes a retained item from an empty aperture.
The plan finishes open in both worlds. Identification sees only sensors.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


# first_grasp.py, bam_ws c9014aeb5: the open, carry and horizontal placement gates.
OPEN_BAND_DEG = (-16.0, -9.0)
CARRY_BAND_DEG = (-30.5, -9.0)
OPEN_POSITION_TOL_M = 0.015
GRASP_WIDTH_M = 0.028
OPEN_GAP_PAST_ITEM_M = 0.010  # donor CLAW_EMPTY_GAP_PAST_MM
CLAW_JAW_REACH_M = 0.06


@dataclass(frozen=True)
class _ArmCopy:
    description: object
    arm_joint_names: tuple[str, ...]

    def __getattr__(self, name):
        return getattr(self.description, name)

    def gravity_effort(self, named_positions):
        from robot_controllers.bench.fivebar import fivebar_feedforward

        target = np.array([named_positions[name] for name in self.arm_joint_names])
        zero = np.zeros_like(target)
        efforts = fivebar_feedforward("gravity")(target, zero, zero)
        return dict(zip(self.arm_joint_names, efforts, strict=True))


@dataclass(frozen=True)
class _ClawCopy:
    description: object
    claw_calibration: object
    jaw_reach_m: float = CLAW_JAW_REACH_M

    def __getattr__(self, name):
        return getattr(self.description, name)


def _grasp():
    from robot_msgs.geometry import Point, Pose
    from robot_msgs.manipulation import GraspPose
    from robot_msgs.std import Header

    nominal_start = Point(x=-0.40239862, y=0.00961423, z=-0.45427549)
    return GraspPose(pose=Pose(position=nominal_start), width=GRASP_WIDTH_M,
                     pre_grasp_width=0.052, header=Header(frame_id="base_link"))


def _arm_case():
    from robot_msgs.manipulation import NamedPose

    description, config = copy_for("fivebar")
    names = config.joints.names
    start = np.radians([-15.0, 18.85, 40.91, 27.61, 90.0, 0.0])
    target = start + np.radians([2.5, -2.0, 1.0, 1.0, 0.0, 0.0])
    spot = NamedPose(name="inside opening band", group="arm", joint_names=names, positions=target)
    outside_target = target.copy()
    outside_target[0] = math.radians(-4.0)  # Mechanically in range, outside even the widened open band.
    outside = spot.replace(name="outside opening band", positions=outside_target)
    return _ArmCopy(description, names), config, start, spot, outside


def _claw_case():
    from robot_models.results import ClawCalibration
    from robot_msgs.manipulation import NamedPose

    description, config = copy_for("claw")
    calibration = ClawCalibration(ok=True, pad_mm=1.5, closed_stop_rad=0.1,
                                  open_stop_rad=1.55, range=1.45)
    spot = NamedPose(name="open for release", group="claw", joint_names=config.joints.names,
                     positions=[1.33])
    return _ClawCopy(description, calibration), config, spot


def acceptance_plan():
    """Return both nominal plans for the dispatcher's separate-process check."""
    from robot_skills.skills.pick_place.claw.place import place_sequence

    arm, arm_config, _, target, _ = _arm_case()
    claw, claw_config, opening = _claw_case()
    return (
        place_sequence(arm, arm_config, _grasp(), target),
        place_sequence(claw, claw_config, _grasp(), opening),
    ), arm


def test_place_plans_are_pure_and_byte_identical():
    import json

    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.pick_place.claw import place

    source = Path(place.__file__).read_text()
    assert names_in(source) == ([], [])
    module = ast.parse(source)
    for statement in module.body:
        if isinstance(statement, ast.ImportFrom):
            assert not (statement.module or "").startswith("robot_msgs")
        if isinstance(statement, ast.Import):
            assert all(not item.name.startswith("robot_msgs") for item in statement.names)
    plans, _ = acceptance_plan()
    replay, _ = acceptance_plan()
    assert all(isinstance(plan, JointCommandSequence) for plan in plans)
    assert json.dumps([plan.to_dict() for plan in plans]) == json.dumps([plan.to_dict() for plan in replay])


def test_chooser_is_pure_and_refused_target_does_not_fall_through():
    from robot_skills.skills.pick_place.claw.place import choose_spot, place_sequence

    description, config, _, acceptable, outside = _arm_case()
    grasp = _grasp()
    spots = (outside, acceptable)
    before = [spot.digest() for spot in spots]
    assert choose_spot(description, config, grasp, spots) == acceptable
    assert choose_spot(description, config, grasp, spots) == acceptable
    assert [spot.digest() for spot in spots] == before
    with pytest.raises((ValueError, LookupError)):
        place_sequence(description, config, grasp, outside)


TWIN = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="the stock place acceptance twins need MuJoCo",
)


def _claw_run(plan, hidden_item_width):
    from robot_msgs.control import run_sequence
    from sim2real.hardware import ClawWorld

    # Same starting angle and motor frame. Only the simulator knows which
    # item remains in the jaw plane as it opens.
    world = ClawWorld(closed_stop_rad=0.08, open_stop_rad=1.53, pad_offset_m=0.0015,
                      item_width_m=hidden_item_width, jaw_reach_m=CLAW_JAW_REACH_M,
                      start_rad=0.68, encoder_offset_rad=0.02)
    with open_twin("claw", world) as hardware:
        run = run_sequence(hardware, plan, max_seconds=20)
    assert run.status == "done", run.result
    return run, world


def _score_release_motion(run, world):
    angles = np.array([state.truth.position[0] for state in run.states])
    gaps = world.jaw_reach_m * np.sin(angles - world.closed_stop_rad) - 2 * world.pad_offset_m
    clear_gap = GRASP_WIDTH_M + OPEN_GAP_PAST_ITEM_M
    opens = np.flatnonzero(gaps >= clear_gap)
    assert len(opens) > 0, "release never opened enough to clear the nominal item"
    assert gaps[-1] >= clear_gap, "release must finish open after the probe"
    closest = int(opens[0]) + int(np.argmin(gaps[opens[0]:]))
    gap = float(gaps[closest])
    reaction = float(run.states[closest].truth.stop_effort[0])
    if world.item_width_m is None:
        assert gap < GRASP_WIDTH_M - 0.002, "no post-opening clearance touch"
        assert abs(reaction) < 0.005, "the empty fixture unexpectedly obstructed the probe"
    else:
        assert abs(gap - world.item_width_m) <= 0.0005, "probe missed the retained item"
        assert reaction > 0.01, "retained item never produced a physical reaction"
    return float(gaps[-1]), gap, reaction


@TWIN
@pytest.mark.parametrize("hidden_item_width", [None, 0.026, 0.030], ids=["gone", "retained-26mm", "retained-30mm"])
def test_release_identifies_physical_retention_from_sensors(hidden_item_width):
    from robot_models.results import ReleaseResult
    from robot_skills.skills.pick_place.claw.place import identify_release, place_sequence

    description, config, opening = _claw_case()
    plan = place_sequence(description, config, _grasp(), opening)
    run, world = _claw_run(plan, hidden_item_width)
    final_gap, probe_gap, reaction = _score_release_motion(run, world)
    sensed = replace(run, states=[state.replace(truth=None) for state in run.states])
    result = identify_release(description, sensed)
    assert isinstance(result, ReleaseResult)
    print(f"Claw hidden item {hidden_item_width!r} m, probe {probe_gap * 1000:.3f} mm, "
          f"physical reaction {reaction:.6f} N·m, final gap {final_gap * 1000:.3f} mm, empty {result.claw_empty}")
    assert result.claw_empty is (hidden_item_width is None)


@TWIN
def test_opening_only_cannot_detect_the_retained_item_mutation():
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Delay

    _, config, opening = _claw_case()
    joint, = config.joints.names
    command = JointCommand.to(joint, float(opening.positions[0]), speed=0.7, max_effort=0.24)
    mutant = JointCommandSequence(name="opening-only mutation", joint_names=(joint,),
                                 steps=(Command((command,)), Delay(1.8)))
    empty, _ = _claw_run(mutant, None)
    retained, world = _claw_run(mutant, 0.026)
    empty_observations = [(tuple(state.position), tuple(state.effort)) for state in empty.states]
    retained_observations = [(tuple(state.position), tuple(state.effort)) for state in retained.states]
    np.testing.assert_allclose(empty_observations, retained_observations, atol=1e-10, rtol=0)
    with pytest.raises(AssertionError, match="probe missed the retained item"):
        _score_release_motion(retained, world)
    print("Opening-only mutant: identical encoder and effort traces with and without the retained item.")


@TWIN
@pytest.mark.parametrize("hidden_payload_kg", [0.08, 0.14])
def test_fivebar_reaches_place_on_truth_inside_proven_j1_band(hidden_payload_kg):
    from robot_controllers.bench.fivebar import tool_position
    from robot_msgs.control import run_sequence
    from robot_skills.skills.pick_place.claw.place import place_sequence
    from sim2real.hardware import FivebarWorld
    from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES

    description, config, start, spot, _ = _arm_case()
    plan = place_sequence(description, config, _grasp(), spot)
    start_by_role = {BAM_JOINT_ROLES[name]: float(angle) for name, angle in zip(spot.joint_names, start, strict=True)}
    world = FivebarWorld(start_q=start_by_role, payload_kg=hidden_payload_kg)
    with open_twin("fivebar", world) as hardware:
        run = run_sequence(hardware, plan, max_seconds=20)
    assert run.status == "done", run.result
    j1_name = spot.joint_names[0]
    j1_path = [math.degrees(float(state.truth.position[state.truth.name.index(j1_name)])) for state in run.states]
    final_meta = run.states[-1].truth.meta
    actual = np.array([final_meta[f"tool_{axis}_m"] for axis in "xyz"])
    error = float(np.linalg.norm(actual - tool_position(np.asarray(spot.positions))))
    first_meta = run.states[0].truth.meta
    initial = np.array([first_meta[f"tool_{axis}_m"] for axis in "xyz"])
    travel = float(np.linalg.norm(actual - initial))
    print(f"Five-bar payload {hidden_payload_kg:.3f} kg, physical TCP error {1000 * error:.3f} mm, "
          f"travel {1000 * travel:.3f} mm, J1 from {min(j1_path):.4f}° to {max(j1_path):.4f}°")
    assert error <= OPEN_POSITION_TOL_M
    assert travel > OPEN_POSITION_TOL_M, "remaining at the grasp cannot count as reaching the place"
    assert CARRY_BAND_DEG[0] <= min(j1_path) and max(j1_path) <= CARRY_BAND_DEG[1]
    assert OPEN_BAND_DEG[0] <= j1_path[-1] <= OPEN_BAND_DEG[1]
