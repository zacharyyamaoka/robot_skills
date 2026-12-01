"""Device-free C6 acceptance on CAN 11's rack twin with rigid Coulomb friction.

Run in the dispatcher environment documented in tests/twins.py:

    env BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C6 robot_skills tests/test_servo_id.py

The planner receives the nominal rack description, its transport-free config,
and the requested experiment families: gravity, friction, and chirp. The
identifier receives a tuple of stock SequenceRun records with sensor data
only. Score armature, viscous damping, Coulomb loss and gravity amplitude
against the private plant parameters, each within 5%. Replaying the same plans
on the heavier plant must recover its parameters and fail the original ruler.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from importlib.util import find_spec
import json
import math
from pathlib import Path

import pytest

from purity import names_in
from twins import copy_for


EXPERIMENTS = ("gravity", "friction", "chirp")
HOST_PERIOD_S = 0.002
TOLERANCE = 0.05
FIELDS = ("armature_kg_m2", "damping_nm_s_per_rad", "frictionloss_nm", "gravity_nm")


def acceptance_plan():
    """Return every selected plan for the dispatcher's separate-process check."""
    from robot_skills.skills.system_id.servo_id import servo_id_sequences

    description, config = copy_for("rack")
    joint, = config.joints.names
    return servo_id_sequences(description, config, joint, EXPERIMENTS), description


def _plan_bytes(plans):
    return json.dumps([plan.to_dict() for plan in plans], ensure_ascii=False, separators=(",", ":")).encode()


def test_servo_planner_is_pure_and_byte_repeatable():
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command
    from robot_skills.skills.system_id import servo_id

    source = Path(servo_id.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"

    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    _, config = copy_for("rack")
    assert isinstance(first, tuple) and first
    assert all(isinstance(plan, JointCommandSequence) and plan.joints == config.joints.names for plan in first)
    assert len({plan.name for plan in first}) == len(first), "each recording needs an unambiguous run name"
    assert all(command.mode != "define" for plan in first for step in plan.primitives
               if isinstance(step, Command) for command in step.commands)
    assert _plan_bytes(first) == _plan_bytes(second)


twin = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("bam_rack_twin", "mujoco")),
    reason="the CAN 11 rack twin uses the runtime in tests/twins.py",
)


def _world(inertia_kg_m2):
    from bam_rack_twin.schedule import record_twin
    from bam_rack_twin.twin import HARD_FRICTION_SOLIMP, HARD_FRICTION_SOLREF

    _, rack = record_twin(11)
    # WHY use the rigid Coulomb rung of the twin of record: ServoModel has a
    # single Coulomb level and no gear hysteresis, LuGre state or board lag.
    return replace(
        rack,
        armature_kg_m2=inertia_kg_m2,
        damping_nm_s_rad=0.125,
        frictionloss_nm=0.66,
        gravity_nm=4.2,
        gravity_bottom_rad=0.022,
        friction_solref=HARD_FRICTION_SOLREF,
        friction_solimp=HARD_FRICTION_SOLIMP,
        friction_lugre=None,
        friction_aging=None,
        friction_rate_state=None,
        backlash_rad=None,
        gear_stiffness_nm_rad=None,
        rotor_inertia_fraction=None,
        output_friction_fraction=None,
        torque_scale=None,
        current_loop_hz=None,
        command_delay_s=None,
        current_limit=None,
        voltage_limit=None,
        encoder_pll_hz=None,
    )


def _record(plans, world, scene_dir):
    from robot_msgs.control import HardwareInterface, run_sequence
    from sim2real.hardware import MujocoConfig

    description, config = copy_for("rack")
    options = MujocoConfig(period_s=HOST_PERIOD_S, scene_dir=scene_dir, integral_scale=0.0, initial_rad=0.0)
    runs = []
    for plan in plans:
        with HardwareInterface.from_robot_description(description, options, config=config, parameters=world) as hw:
            assert hw.simulated
            run = run_sequence(hw, plan, max_seconds=40.0)
        assert run.status == "done", f"{plan.name}: {run.result.reason}"
        assert len(run.states) > 1
        # WHY remove GroundTruth even on a deterministic twin: a field fit
        # only sees the reported positions, velocities, efforts and clocks.
        runs.append(replace(run, states=[state.replace(truth=None) for state in run.states]))
    return tuple(runs)


def _score(label, model, world):
    expected = (world.armature_kg_m2, world.damping_nm_s_rad, world.frictionloss_nm, world.gravity_nm)
    errors = {}
    for field, hidden in zip(FIELDS, expected, strict=True):
        reported = getattr(model, field)
        assert reported is not None and math.isfinite(reported), f"{label}: missing estimate of {field}"
        errors[field] = abs(reported - hidden) / abs(hidden)
        print(f"{label} {field}: hidden {hidden:.8g}, measured {reported:.8g}, relative error {errors[field]:.3%}")
    return errors


@twin
def test_recovers_four_hidden_parameters_and_a_heavier_rack_fails_the_same_ruler(tmp_path):
    from robot_models.results import ServoModel
    from robot_skills.skills.system_id.servo_id import identify_servo

    plans, description = acceptance_plan()
    rack = _world(0.047)
    heavier = replace(rack, armature_kg_m2=0.069)

    nominal_estimate = identify_servo(description, _record(plans, rack, tmp_path))
    heavy_estimate = identify_servo(description, _record(plans, heavier, tmp_path))
    assert isinstance(nominal_estimate, ServoModel) and nominal_estimate.ok, nominal_estimate
    assert isinstance(heavy_estimate, ServoModel) and heavy_estimate.ok, heavy_estimate

    nominal_errors = _score("rack", nominal_estimate, rack)
    heavy_errors = _score("heavier rack", heavy_estimate, heavier)
    wrong_world = _score("heavier fit against original rack", heavy_estimate, rack)
    assert all(error <= TOLERANCE for error in nominal_errors.values()), nominal_errors
    assert all(error <= TOLERANCE for error in heavy_errors.values()), heavy_errors
    assert wrong_world["armature_kg_m2"] > TOLERANCE
