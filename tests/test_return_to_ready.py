r"""Return to READY from an observed state, checked against device-free twin truth.

Run with the environment documented in tests/twins.py, using this lane and
the pinned Wave 2 dependencies:

    lane=/home/bam/worktrees/capmig/P4/robot_skills
    base=/home/bam/worktrees/capmig/verification/wave2-base
    env -u VIRTUAL_ENV BAM_LANE_NO_DEVICES=1 MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH=$lane/src:$base/robot_msgs/src:$base/robot_models/src:$base/sim2real/src:/home/bam/robot_controllers/src:/home/bam/bam_ws/src/dev/bam_cad_descriptions:/home/bam/bam_ws/src/core/bam_robot_descriptions/src \
      bwrap --ro-bind / / --dev /dev --tmpfs /run --bind /tmp /tmp -- \
      /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python \
      -c 'import site, sys; site.addsitedir("/home/bam/sim2real/.venv/lib/python3.14/site-packages"); import pytest; sys.exit(pytest.main(sys.argv[1:]))' \
      -q -s -p no:cacheprovider "$lane/tests/test_return_to_ready.py"

The planner receives the nominal robot copy and observed JointState. The
identifier receives the recorded sensor data with simulator truth removed.
The oracle separately checks physical READY error and every physics sample's
distance to the nearest joint stop. The ten ratchet worlds use the stock 50 Hz
timing and reply delay with zero command delay. This isolates motion starting
at the host write from the pre-command drift measured with stock command
latency. Recovery with nonzero command delay remains unverified. The twin's
stock READY and stops are held.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
import random
import subprocess
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from robot_models.results import ReadyResult
from robot_msgs.control import JointCommandSequence, run_sequence
from robot_msgs.manipulation import NamedPose
from robot_msgs.sensor import JointState
from robot_skills.skills.recover import return_to_ready
from robot_skills.skills.recover import Recover
from twins import copy_for, open_twin


# fullarm_return_home.py at c9014aeb5 records 2 deg as the successful endpoint
# and reserves the 1.5 deg threshold for the controller's Reached condition.
READY_TOLERANCE_RAD = math.radians(2.0)
_STOCK_HOME = "src/dev/bam_cad_descriptions/bam_cad_descriptions/homing/bam_fb_v2.py"
_START_BANDS_DEG = {
    "j1": (4, 15),
    "j2": (3, 8),
    "c1": (4, 12),
    "w1": (4, 20),
    "w2": (4, 20),
    "w3": (4, 20),
}


@cache
def _fivebar_stops():
    """Read the pinned physical stops and role names without importing the donor."""
    source = subprocess.check_output(
        ["git", "-C", str(Path.home() / "bam_ws"), "show", f"c9014aeb5:{_STOCK_HOME}"],
        text=True,
    )
    literals = {
        node.target.id: ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in {"STOPS", "URDF"}
    }
    return {
        role: (literals["URDF"][role], literals["STOPS"][role][-1], literals["STOPS"][role][1])
        for role in _START_BANDS_DEG
    }


def _fivebar_start(seed, ready):
    generator = random.Random(seed)
    start = {}
    for role, (joint, lower, upper) in _fivebar_stops().items():
        target = ready.position_of(joint)
        midpoint = (lower + upper) / 2
        side = 1 if target > midpoint else -1
        if role == "w3" and seed % 2:
            side = 1
        # WHY on the stop side of READY: the endpoint itself must satisfy the
        # clearance ratchet. Small coupled offsets start on the working branch.
        start[role] = target + side * math.radians(generator.uniform(*_START_BANDS_DEG[role]))
    return start


def acceptance_plan():
    """The fixed pure input used by the dispatcher's separate-process check."""
    description, config = copy_for("fivebar")
    positions = _fivebar_start(0, config["ready_to_pick"])
    by_joint = {_fivebar_stops()[role][0]: angle for role, angle in positions.items()}
    names = config.joints.names
    start = JointState(name=names, position=[by_joint[joint] for joint in names])
    return return_to_ready.ReturnToReady()(description, config, None, start), description


def test_return_to_ready_is_pure_and_byte_identical():
    assert issubclass(return_to_ready.ReturnToReady, Recover)
    source = inspect.getsource(return_to_ready)
    assert names_in(source) == ([], [])
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.ImportFrom):
            assert (statement.module or "").split(".")[0] != "robot_msgs"
        elif isinstance(statement, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in statement.names)

    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert isinstance(first, JointCommandSequence)
    assert json.dumps(first.to_dict(), separators=(",", ":")).encode() == (
        json.dumps(second.to_dict(), separators=(",", ":")).encode()
    )


twin = pytest.mark.skipif(
    any(importlib.util.find_spec(module) is None for module in ("mujoco", "robot_controllers", "bam_rack_twin")),
    reason="the arm and rack twins require the Wave 2 device-free runtime",
)


def _sensor_recording(recording):
    # WHY remove truth: the verdict has to be usable on a real sensor recording.
    return replace(recording, states=[state.replace(truth=None) for state in recording.states])


def _clearance(angles, roles):
    bounds = np.array([_fivebar_stops()[role][1:] for role in roles])
    return np.minimum(angles - bounds[:, 0], bounds[:, 1] - angles)


def _physical_clearance(hardware, recording, first_row):
    plant = hardware.backend.plant
    roles = plant.joint_names
    rows = plant.samples()
    assert rows["t"][first_row] >= recording.states[0].header.stamp
    assert rows["t"][-1] >= recording.states[-1].header.stamp
    physical = rows["q"][first_row:]
    assert len(physical) > recording.writes > 0
    assert np.isfinite(physical).all()
    clearance = _clearance(physical, roles)
    return roles, clearance[0], clearance.min(axis=0)


@twin
@pytest.mark.parametrize("seed", range(10))
def test_fivebar_returns_to_ready_without_losing_stop_clearance(seed):
    from robot_controllers.bench.types import HostTiming
    from sim2real.hardware import FivebarWorld

    description, config = copy_for("fivebar")
    ready = config["ready_to_pick"]
    timing = HostTiming(rate_hz=50.0, command_delay_s=0.0)
    world = FivebarWorld(start_q=_fivebar_start(seed, ready), seed=seed, timing=timing)
    with open_twin("fivebar", world) as hardware:
        start = hardware.read().joint_state()
        sequence = return_to_ready.ReturnToReady()(description, config, None, start)
        # WHY use the next physics row: the original sensor reply samples the
        # twin's pre-roll. The next row starts at the first host-write boundary.
        first_row = hardware.backend.plant.sample_count
        recording = run_sequence(hardware, sequence)
        roles, initial, minimum = _physical_clearance(hardware, recording, first_row)

    physical = recording.states[-1].truth
    assert physical is not None
    assert set(physical.name) == set(config.joints.names)
    errors = {
        joint: math.degrees(float(position) - ready.position_of(joint))
        for joint, position in zip(physical.name, physical.position, strict=True)
    }
    margins = ", ".join(
        f"{role} {math.degrees(least):.6f}°/{math.degrees(start):.6f}°"
        for role, least, start in zip(roles, minimum, initial, strict=True)
    )
    print(f"seed {seed}: minimum/initial stop clearance {margins}")
    print(f"seed {seed}: physical READY errors in degrees {errors}")
    assert recording.status == "done", recording.result
    assert max(map(abs, errors.values())) <= math.degrees(READY_TOLERANCE_RAD)
    assert np.all(minimum >= initial), f"clearance drops in degrees {np.degrees(initial - minimum)}"
    verdict = return_to_ready.at_ready(description, _sensor_recording(recording))
    assert isinstance(verdict, ReadyResult) and verdict.ok, verdict


@twin
def test_a_twenty_degree_lie_about_the_start_cannot_report_ready():
    from sim2real.hardware import FivebarWorld

    description, config = copy_for("fivebar")
    ready = config["ready_to_pick"]
    wrist, lower, upper = _fivebar_stops()["w2"]
    target = ready.position_of(wrist)
    requested_start = _fivebar_start(0, ready)
    # Truth starts closer to the middle than READY. The claimed start is on the
    # opposite side of READY, so the claimed path obeys the clearance rule.
    requested_start["w2"] = target - math.radians(12.0)
    with open_twin("fivebar", FivebarWorld(start_q=requested_start, seed=0)) as hardware:
        observed = hardware.read()
        axis = observed.name.index(wrist)
        positions = observed.position.copy()
        positions[axis] += math.radians(20.0)
        claimed = observed.joint_state().replace(position=positions)
        assert observed.truth is not None
        actual = float(observed.truth.position[observed.truth.name.index(wrist)])
        actual_clearance = min(actual - lower, upper - actual)
        ready_clearance = min(target - lower, upper - target)
        assert actual_clearance > ready_clearance + READY_TOLERANCE_RAD
        sequence = return_to_ready.ReturnToReady()(description, config, None, claimed)
        recording = run_sequence(hardware, sequence)

    verdict = return_to_ready.at_ready(description, _sensor_recording(recording))
    assert isinstance(verdict, ReadyResult)
    print(
        f"lying-start mutation: observed wrist error {math.degrees(float(positions[axis]) - actual):.6f}°, "
        f"physical clearance cost of READY {math.degrees(actual_clearance - ready_clearance):.6f}°, "
        f"reported ok={verdict.ok}"
    )
    assert not verdict.ok, verdict


@twin
def test_pendulum_can_return_to_a_declared_ready():
    from bam_rack_twin.schedule import record_twin
    from sim2real.hardware import pendulum

    description, config = copy_for("pendulum")
    (joint,) = config.joints.names
    ready = NamedPose(name="ready_to_pick", group="pendulum", joint_names=(joint,), positions=[0.0])
    config = config.with_components(ready_to_pick=ready)
    _, record = record_twin(pendulum.CAN_ID)
    hidden = replace(record, gravity_bottom_rad=math.radians(8.0))
    with open_twin("pendulum", hidden) as hardware:
        start = hardware.read().joint_state()
        assert abs(start.position_of(joint) - ready.position_of(joint)) > READY_TOLERANCE_RAD
        sequence = return_to_ready.ReturnToReady()(description, config, None, start)
        recording = run_sequence(hardware, sequence)

    physical = recording.states[-1].truth
    assert physical is not None
    error = float(physical.position[physical.name.index(joint)]) - ready.position_of(joint)
    print(f"pendulum physical READY error {math.degrees(error):+.6f}°")
    assert recording.status == "done", recording.result
    assert abs(error) <= READY_TOLERANCE_RAD
    verdict = return_to_ready.at_ready(description, _sensor_recording(recording))
    assert isinstance(verdict, ReadyResult) and verdict.ok, verdict
