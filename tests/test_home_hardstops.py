r"""Device-free H1 acceptance against the pilot five-bar's hidden encoder frames.

Run with the device-free environment in tests/twins.py, using this skill
worktree and the pinned Wave 2 dependencies:

    lane=/home/bam/worktrees/capmig/H1/robot_skills
    base=/home/bam/worktrees/capmig/verification/wave2-base
    env -u VIRTUAL_ENV BAM_LANE_NO_DEVICES=1 MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH=$lane/src:$base/robot_msgs/src:$base/robot_models/src:$base/sim2real/src:/home/bam/robot_controllers/src:/home/bam/bam_ws/src/dev/bam_cad_descriptions:/home/bam/bam_ws/src/core/bam_robot_descriptions/src \
      bwrap --ro-bind / / --dev /dev --tmpfs /run --bind /tmp /tmp -- \
      /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python \
      -c 'import site, sys; site.addsitedir("/home/bam/sim2real/.venv/lib/python3.14/site-packages"); import pytest; sys.exit(pytest.main(sys.argv[1:]))' \
      -q -s -p no:cacheprovider "$lane/tests/test_home_hardstops.py"

Held from the pinned pilot at bam_ws c9014aeb5: each define is within 0.1° of
its physical stop and the arm ends held within 1° of the stock READY. The
sleep and stretched starts and their encoder offsets belong only to the twin.
The planner gets nominal description, configuration, and gravity. A 1° wire
define mutation must fail the same frame check used for the capability.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
from purity import names_in
from twins import copy_for, open_twin

from robot_msgs.control import JointCommandController, JointCommandSequence, helpers, run_sequence
from robot_models.homing.types import StopMap
from robot_skills.skills.home import Home, homing_result


FRAME_GATE_DEG = 0.1
READY_GATE_DEG = 1.0
HOLD_SECONDS = 1.0
J2 = "revolute_6"


def _skill_type():
    from robot_skills.skills.home.hardstops.joints import HomeHardstops

    return HomeHardstops


def _nominal_gravity():
    from robot_controllers.bench.fivebar import FIVEBAR_JOINTS, FivebarFeedforward

    model = FivebarFeedforward("gravity")

    def gravity(role_positions):
        # WHY use nominal feed-forward: the pilot calls for gravity compensation at its held poses.
        # This model gets the planned joint angles and never the twin's start or encoder offsets.
        angles = np.array([role_positions[role] for role in FIVEBAR_JOINTS])
        stationary = np.zeros_like(angles)
        efforts = model(angles, stationary, stationary)
        return dict(zip(FIVEBAR_JOINTS, map(float, efforts), strict=True))

    return gravity


def acceptance_plan():
    """The dispatcher can call this in separate processes with identical nominal inputs."""
    description, config = copy_for("fivebar")
    parameters = {"gravity": _nominal_gravity()}
    skill = _skill_type().configure(description, config, parameters)
    return skill(description, config, parameters), description


@pytest.mark.parametrize(
    ("copy_name", "fits"),
    (("fivebar", True), ("ur_wrist", True), ("pendulum", False), ("ur5e", False)),
)
def test_hardstop_home_selects_copies_with_the_applicable_stops(copy_name, fits):
    skill_type = _skill_type()
    description, config = copy_for(copy_name)
    assert issubclass(skill_type, Home)
    assert skill_type.fits(description, config, None) is fits
    if fits:
        assert isinstance(Home.for_robot(description, config), skill_type)


def test_nominal_plan_is_pure_and_reproducible():
    skill_file = Path(inspect.getfile(_skill_type()))
    source = skill_file.read_text()
    assert names_in(source) == ([], [])
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Import):
            assert all(name.name.split(".")[0] != "robot_msgs" for name in statement.names)
        if isinstance(statement, ast.ImportFrom):
            assert (statement.module or "").split(".")[0] != "robot_msgs"
    plan, _ = acceptance_plan()
    repeated, _ = acceptance_plan()
    assert isinstance(plan, JointCommandSequence)
    assert json.dumps(plan.to_dict()).encode() == json.dumps(repeated.to_dict()).encode()


twin = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="the hidden five-bar worlds require the MuJoCo twin runtime",
)


def _frame_error_deg(state, joint):
    assert state.truth is not None, "the sample must carry independent physical state"
    return math.degrees(float(state.position[state.name.index(joint)]) - state.truth.of(joint))


def _require_frame_error(joint, error):
    assert abs(error) <= FRAME_GATE_DEG, f"{joint} frame error {error:+.6f}° exceeds {FRAME_GATE_DEG}°"


@twin
@pytest.mark.parametrize("world_name", ("sleep", "stretched"))
def test_every_define_matches_the_physical_stop_and_leaves_the_arm_held_at_ready(world_name):
    from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES, FIVEBAR_WORLDS

    plan, _ = acceptance_plan()
    _, config = copy_for("fivebar")
    world = FIVEBAR_WORLDS[world_name]
    ready = config.components["ready_to_pick"]
    expected_joints = set(config.joints.names)
    definitions = []

    def record_defines(tick, state):
        for joint in tick.defines:
            error = _frame_error_deg(state, joint)
            low, high = world.stops[BAM_JOINT_ROLES[joint]]
            true_angle = state.truth.of(joint)
            distance_to_stop = math.degrees(min(abs(true_angle - low), abs(true_angle - high)))
            print(f"{world_name} {joint} define frame error {error:+.6f}°, distance to stop {distance_to_stop:.6f}°")
            definitions.append((joint, error, distance_to_stop))

    def check_hold(command):
        assert set(command.name) == expected_joints
        for row, joint in enumerate(command.name):
            assert command.mode_of(joint) == "position" and math.isfinite(command.position[row]), joint
            for values in (command.stiffness, command.max_effort):
                assert values is None or math.isnan(values[row]) or values[row] > 0, joint

    with open_twin("fivebar", world) as hardware:
        controller = JointCommandController(hardware.joint_names)
        run = run_sequence(hardware, plan, controller=controller, on_tick=record_defines)
        assert run.status == "done", run.result
        assert set(joint for joint, _, _ in definitions) == expected_joints
        for joint, error, distance_to_stop in definitions:
            _require_frame_error(joint, error)
            assert distance_to_stop <= FRAME_GATE_DEG, f"{joint} define is {distance_to_stop:.6f}° from its stops"

        result = homing_result(run.result)
        assert result.homed, result.detail
        assert isinstance(result.stops, StopMap) and set(result.stops.joints) == expected_joints

        # WHY keep ticking the completed goal: measure the hold that the skill left behind.
        final = run.states[-1]
        for _ in range(math.ceil(HOLD_SECONDS / hardware.period_s)):
            tick = controller.tick(final, hardware.period_s)
            assert not tick.defines
            check_hold(tick.command)
            hardware.write(tick.command, tick.defines)
            final = hardware.read()
        for joint in hardware.joint_names:
            frame_error = _frame_error_deg(final, joint)
            ready_error = math.degrees(final.truth.of(joint) - float(ready.position_of(joint)))
            print(f"{world_name} {joint} held frame error {frame_error:+.6f}°, READY error {ready_error:+.6f}°")
            _require_frame_error(joint, frame_error)
            assert abs(ready_error) <= READY_GATE_DEG, joint


@twin
def test_frame_gate_rejects_a_one_degree_define_mutation():
    from sim2real.hardware.fivebar_twin import FIVEBAR_WORLDS

    world = FIVEBAR_WORLDS["sleep"]
    true_stop = world.stops["j2"][1]

    def frame_at_define(delta_deg):
        # A stock, isolated J2 seek exercises the ruler before the capability exists.
        sequence = JointCommandSequence(steps=(
            helpers.brake("revolute_11", "revolute_14", "revolute_17"),
            helpers.hold("revolute_3", 12.3),
            helpers.limp("revolute_7"),
            helpers.find_hardstop(J2, +1, math.tau * 0.05, 10.0, math.radians(230),
                                  define=true_stop + math.radians(delta_deg)),
        ))
        observations = []

        def record_define(tick, state):
            if J2 in tick.defines:
                observations.append(_frame_error_deg(state, J2))

        with open_twin("fivebar", world) as hardware:
            run = run_sequence(hardware, sequence, on_tick=record_define)
        assert run.status == "done", run.result
        error, = observations
        return error

    normal = frame_at_define(0.0)
    mutant = frame_at_define(1.0)
    print(f"{J2} independent control frame {normal:+.6f}°, one-degree mutant frame {mutant:+.6f}°")
    _require_frame_error(J2, normal)
    assert mutant - normal == pytest.approx(1.0, abs=0.05)
    with pytest.raises(AssertionError, match="frame error"):
        _require_frame_error(J2, mutant)
