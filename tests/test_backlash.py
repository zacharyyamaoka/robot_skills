"""Device-free C7 acceptance for backlash on the rack's passive gap joint.

Run the pinned lane from the dispatcher setup:

    env BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C7 robot_skills tests/test_backlash.py

Both hidden gaps must be estimated to within 10% from measured motor angle
and effort. A single-direction sweep must report zero observable gap. The
simulator's separate link angle witnesses which flanks were actually touched
and is stripped from the recording before the identifier runs.
"""

from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
import math
from pathlib import Path

import pytest

from purity import names_in
from twins import copy_for

TWIN = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("bam_rack_twin", "gear_backlash", "mujoco")),
    reason="the rack twin and gear-backlash model use the environment in tests/twins.py",
)


def acceptance_plan():
    """The dispatcher calls this twice in separate processes to compare plan bytes."""
    from robot_skills.skills.system_id.backlash import backlash_sequence

    description, config = copy_for("rack")
    joint, = config.joints.names
    return backlash_sequence(description, config, joint), description


def test_backlash_plan_is_pure_and_repeatable():
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command
    from robot_skills.skills.system_id import backlash

    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    _, config = copy_for("rack")
    assert names_in(Path(backlash.__file__).read_text()) == ([], [])
    assert isinstance(first, JointCommandSequence)
    assert first.joints == config.joints.names
    assert first.to_dict() == second.to_dict()
    assert all(command.mode != "define" for step in first.primitives if isinstance(step, Command)
               for command in step.commands), "The probe identifies a dead band without relabeling the encoder"


def _world(gap_rad, bottom_deg):
    from bam_rack_twin.twin import HARD_FRICTION_SOLIMP, HARD_FRICTION_SOLREF, TwinParameters

    # WHY put static friction on the link: it holds the output as the motor
    # reverses near the gravity bottom, so the two flanks are observable.
    return TwinParameters(
        version="C7 hidden rack backlash", armature_kg_m2=0.05, frictionloss_nm=0.75,
        damping_nm_s_rad=0.15, gravity_scale=1.0, bare_hinge=True,
        friction_solref=HARD_FRICTION_SOLREF, friction_solimp=HARD_FRICTION_SOLIMP,
        backlash_rad=gap_rad, gear_stiffness_nm_rad=13_000.0, rotor_inertia_fraction=0.15,
        output_friction_fraction=1.0, gravity_nm=4.66, gravity_bottom_rad=math.radians(bottom_deg),
    )


def _record(sequence, world, scene_dir):
    from robot_msgs.control import HardwareInterface, run_sequence
    from sim2real.hardware import MujocoConfig

    description, config = copy_for("rack")
    backend = MujocoConfig(scene_dir=scene_dir, integral_scale=0.0)
    with HardwareInterface.from_robot_description(description, backend, config=config, parameters=world) as hw:
        assert hw.backend.twin.gap_joint, "C7 must exercise the rack's physical passive gap hinge"
        run = run_sequence(hw, sequence, max_seconds=30.0)
    assert run.status == "done", run.result.reason
    twist = [float(row.truth.position[0]) - row.truth.meta["link_position"] for row in run.states]
    public_run = replace(run, states=[row.replace(truth=None) for row in run.states])
    return public_run, min(twist), max(twist)


@TWIN
@pytest.mark.parametrize(("gap_deg", "bottom_deg"), [(0.19, 0.03), (0.36, -0.02)], ids=["small-gap", "large-gap"])
def test_two_flanks_recover_hidden_dead_band(tmp_path, gap_deg, bottom_deg):
    from robot_models.results import BacklashModel
    from robot_skills.skills.system_id.backlash import identify_backlash

    gap_rad = math.radians(gap_deg)
    plan, description = acceptance_plan()
    run, lower, upper = _record(plan, _world(gap_rad, bottom_deg), tmp_path)
    assert lower <= -0.45 * gap_rad and upper >= 0.45 * gap_rad, "The recorded probe must witness both physical flanks"
    estimate = identify_backlash(description, (run,))
    assert isinstance(estimate, BacklashModel)
    relative_error = abs(estimate.gap_rad - gap_rad) / gap_rad
    print(f"Hidden gap {gap_deg:.6f}°, estimated {math.degrees(estimate.gap_rad):.6f}°, "
          f"relative error {relative_error:.3%}, physical flank span {math.degrees(upper - lower):.6f}°")
    assert relative_error <= 0.10


@TWIN
def test_one_direction_sweep_reads_zero_gap(tmp_path):
    from robot_models.results import BacklashModel
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, Elapsed
    from robot_skills.skills.system_id.backlash import identify_backlash

    description, config = copy_for("rack")
    joint, = config.joints.names
    one_way = JointCommandSequence(name="One flank only", joint_names=(joint,), steps=(
        Command((JointCommand.to(joint, 0.033, speed=0.025, max_effort=0.36),)),
        Condition((Elapsed(duration=3.0),)),
    ))
    gap_rad = math.radians(0.36)
    run, lower, upper = _record(one_way, _world(gap_rad, -0.02), tmp_path)
    assert lower > -0.10 * gap_rad and upper >= 0.45 * gap_rad, "Mutation must load only the positive flank"
    estimate = identify_backlash(description, (run,))
    assert isinstance(estimate, BacklashModel)
    print(f"One-direction mutation estimated {math.degrees(estimate.gap_rad):.6f}° against a hidden 0.360000° gap")
    assert estimate.gap_rad == 0.0
