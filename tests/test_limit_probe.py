"""Device-free C12 acceptance for measured limits on the CAN 11 pendulum.

Run with the dispatcher runtime documented in tests/twins.py:

    env BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C12 robot_skills tests/test_limit_probe.py

Run the same three rungs on two stock rack twins. Each world hides its own
current and voltage ceilings from both the planner and the estimator. Both
the unloaded motoring speed and the stall torque must have under 10% relative
error. Estimation receives sensor-only SequenceRun records. Comparing
an estimate against the other world must fail the same ruler.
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


RUNGS = (1, 2, 3)
HOST_PERIOD_S = 0.002
TOLERANCE = 0.10


def acceptance_plan():
    """Return all rungs for the dispatcher's separate-process check."""
    from robot_skills.skills.system_id.limit_probe import limit_probe_sequence

    description, config = copy_for("rack")
    joint, = config.joints.names
    return tuple(limit_probe_sequence(description, config, joint, rung) for rung in RUNGS), description


def _plan_bytes(plans):
    return json.dumps([plan.to_dict() for plan in plans], ensure_ascii=False, separators=(",", ":")).encode()


def test_probe_rungs_are_pure_and_repeatable():
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition
    from robot_skills.skills.system_id import limit_probe

    source = Path(limit_probe.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"

    first, _ = acceptance_plan()
    repeated, _ = acceptance_plan()
    _, config = copy_for("rack")
    assert all(isinstance(plan, JointCommandSequence) and plan.joints == config.joints.names for plan in first)
    assert _plan_bytes(first) == _plan_bytes(repeated)
    assert all(any(isinstance(step, Command) for step in plan.primitives) for plan in first)
    assert all(any(isinstance(step, Condition) and step.fail for step in plan.primitives) for plan in first)


twin = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("bam_rack_twin", "mujoco")),
    reason="the CAN 11 rack twin uses the runtime in tests/twins.py",
)


def _world(voltage, torque_constant, resistance, current):
    from bam_rack_twin.schedule import record_twin

    _, rack = record_twin(11)
    # WHY isolate the rigid model: the requested bounds are the motor's two
    # physical ceilings. Gear lash, lag and friction memory add different terms.
    return replace(
        rack,
        current_limit=(torque_constant, current),
        voltage_limit=(voltage, torque_constant, resistance),
        current_loop_hz=None,
        torque_scale=None,
        encoder_pll_hz=None,
        command_delay_s=None,
        backlash_rad=None,
        gear_stiffness_nm_rad=None,
        rotor_inertia_fraction=None,
        output_friction_fraction=None,
        friction_lugre=None,
        friction_aging=None,
        friction_rate_state=None,
    )


class _EffortTransducer:
    """Put the simulated torque sensor into the stock ServoState effort channel."""

    def __init__(self, interface, joint):
        self.interface = interface
        self.joint = joint
        self.joint_names = interface.joint_names
        self.period_s = interface.period_s
        self.simulated = interface.simulated

    def read(self):
        reading = self.interface.read()
        # WHY read the sensor adapter: the rack interface publishes the board's
        # request. The applied channel is the actuator's sensor after saturation.
        observation = self.interface.backend._adapter.device_observations()[self.joint]
        return reading.replace(effort=observation["applied_torque"], truth=None)

    def write(self, command, defines):
        return self.interface.write(command, defines)


def _record(plans, world, scene_dir):
    from robot_msgs.control import HardwareInterface, run_sequence
    from sim2real.hardware import MujocoConfig

    description, config = copy_for("rack")
    joint, = config.joints.names
    options = MujocoConfig(period_s=HOST_PERIOD_S, scene_dir=scene_dir, integral_scale=0.0)
    runs = []
    for plan in plans:
        with HardwareInterface.from_robot_description(description, options, config=config, parameters=world) as hw:
            assert hw.simulated
            run = run_sequence(_EffortTransducer(hw, joint), plan, max_seconds=5.0)
        assert run.result is not None and run.result.status in {"done", "aborted"}, (plan.name, run.status, run.result)
        assert run.states and all(state.truth is None for state in run.states)
        runs.append(run)
    return tuple(runs)


def _hidden_limits(world):
    """Plant limits from the intercepts of its independent electrical model."""
    voltage, torque_constant, resistance = world.voltage_limit
    current_torque_constant, current = world.current_limit
    return 1.5 * voltage / torque_constant, min(current_torque_constant * current, torque_constant * voltage / resistance)


def _errors(label, estimate, expected):
    errors = {}
    for name, measured, hidden in zip(("speed", "torque"), estimate, expected, strict=True):
        errors[name] = abs(measured - hidden) / hidden
        unit = "N·m"
        if name == "speed":
            measured, hidden = math.degrees(measured), math.degrees(hidden)
            unit = "°/s"
        print(f"{label} {name}: hidden {hidden:.6f} {unit}, measured {measured:.6f} {unit}, "
              f"relative error {errors[name]:.3%}")
    return errors


@twin
def test_physical_limits_follow_the_hidden_actuator_under_the_same_probes(tmp_path):
    from robot_models.results import JointLimitsReport
    from robot_skills.skills.system_id.limit_probe import identify_limits

    plans, description = acceptance_plan()
    _, config = copy_for("rack")
    worlds = (_world(4.0, 0.85, 1.5, 2.2), _world(5.5, 0.90, 1.33, 3.2))
    expected = tuple(_hidden_limits(world) for world in worlds)
    estimates = []
    for index, (world, hidden) in enumerate(zip(worlds, expected, strict=True), start=1):
        report = identify_limits(description, _record(plans, world, tmp_path))
        assert isinstance(report, JointLimitsReport) and report.ok, report
        limits = report.limits
        assert limits is not None and limits.joint_names == config.joints.names
        assert limits.max_velocity is not None and limits.max_effort is not None
        measured = float(limits.max_velocity[0]), float(limits.max_effort[0])
        assert all(math.isfinite(value) and value > 0.0 for value in measured)
        errors = _errors(f"world {index}", measured, hidden)
        assert max(errors.values()) < TOLERANCE, errors
        estimates.append(measured)

    # WHY replay under altered ceilings and exchange the resulting reports: no
    # single nominal pair can pass both worlds without observing the plant.
    wrong_world = _errors("mutant: world 2 estimate on world 1", estimates[1], expected[0])
    assert min(wrong_world.values()) >= TOLERANCE, wrong_world
