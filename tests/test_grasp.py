"""Device-free P1 grasp acceptance.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base \
      bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P1 robot_skills tests/test_grasp.py

The six-axis stock twin scores approach, descent and lift. A separate stock
claw twin scores obstruction width, empty closure and physical loss after
contact. The skill receives nominal kinematics and jaw calibration, one
perceived GraspPose, and sensor-only recordings. The description adapter
provides named-joint IK and optional nominal gravity effort because the CAD
description does not provide those callables. There is no combined arm/item
physics, camera, Robotiq or hardware evidence.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import importlib.util
import inspect
import json
import math
from functools import lru_cache

import pytest

from purity import names_in
from twins import copy_for, open_twin


HOVER_M = 0.032
CARTESIAN_TOL_M = 0.004
ORIENTATION_TOL_RAD = math.radians(4.0)
PAD_M = 0.0011
JAW_REACH_M = 0.060
BARE_CLOSE_RAD = 0.10
OPEN_STOP_RAD = 1.52
ITEM_ID = "fixture-item"
TWIN = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="MuJoCo grasp twins are unavailable")


@lru_cache(maxsize=1)
def _nominal_model():
    from robot_controllers.bench.fivebar import load_model

    return load_model(nominal=True)


def _matrix(joint_positions):
    import mujoco
    import numpy as np
    from robot_controllers.bench.fivebar import TOOL_SITE, closed_qpos

    model = _nominal_model()
    data = mujoco.MjData(model)
    data.qpos[:] = closed_qpos(joint_positions)
    mujoco.mj_kinematics(model, data)
    site = data.site(TOOL_SITE)
    result = np.eye(4)
    result[:3, :3] = site.xmat.reshape(3, 3)
    result[:3, 3] = site.xpos
    return result


@dataclass(frozen=True)
class _Description:
    nominal: object
    joint_names: tuple[str, ...]
    home_positions: tuple[float, ...] = ()
    claw_calibration: object = None
    jaw_reach_m: float = JAW_REACH_M

    def __getattr__(self, name):
        return getattr(self.nominal, name)

    def solve_ik(self, pose):
        """Solve a tool Pose in arm_base and return targets keyed by joint name."""
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        goal = pose.to_matrix()

        def error(joint_positions):
            actual = _matrix(joint_positions)
            angle = Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).as_rotvec()
            return np.r_[10.0 * (actual[:3, 3] - goal[:3, 3]), angle]

        seed = np.array(self.home_positions)
        fit = least_squares(error, seed, bounds=(seed - 0.30, seed + 0.30))
        if max(abs(error(fit.x))) > 1e-5:
            raise ValueError("grasp pose is outside the fixture's nominal IK patch")
        return dict(zip(self.joint_names, map(float, fit.x), strict=True))

    def gravity_effort(self, positions):
        """Return stock nominal gravity compensation keyed by joint name."""
        import numpy as np
        from robot_controllers.bench.fivebar import fivebar_feedforward

        angles = np.array([positions[joint] for joint in self.joint_names])
        zeros = np.zeros_like(angles)
        efforts = fivebar_feedforward("gravity")(angles, zeros, zeros)
        return dict(zip(self.joint_names, map(float, efforts), strict=True))


def _fixture(which):
    import numpy as np
    from robot_controllers.bench.fivebar import FIVEBAR_HOME_Q
    from robot_models.results import ClawCalibration
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation import GraspPose
    from robot_msgs.std import Header
    from robot_msgs.vision import Sighting

    nominal, config = copy_for(which)
    calibration = ClawCalibration(ok=True, pad_mm=PAD_M * 1000, closed_stop_rad=BARE_CLOSE_RAD,
                                  open_stop_rad=OPEN_STOP_RAD, range=OPEN_STOP_RAD - BARE_CLOSE_RAD)
    description = _Description(nominal, config.joints.names, FIVEBAR_HOME_Q if which == "fivebar" else (), calibration)
    matrix = _matrix(FIVEBAR_HOME_Q)
    matrix[:3, 3] += np.array([0.008, 0.0, -0.022])
    grasp = GraspPose(pose=Pose.from_matrix(matrix), width=0.023, pre_grasp_width=0.038, object_id=ITEM_ID,
                      header=Header(stamp=7.2, frame_id="arm_base"))
    sighting = Sighting(items=({"id": ITEM_ID, "centre_arm_base_m": matrix[:3, 3].tolist(), "width_m": grasp.width},),
                        base_frame="arm_base", stamp=7.2)
    return description, config, sighting, grasp, {"hover_offset_m": HOVER_M}


def _plan(which):
    from robot_skills.skills.pick_place.claw.grasp import grasp_sequence

    description, config, sighting, grasp, parameters = _fixture(which)
    return grasp_sequence(description, config, sighting, grasp, parameters=parameters), description, grasp


def acceptance_plan():
    arm, description, _ = _plan("fivebar")
    jaw, _, _ = _plan("claw")
    return (arm, jaw), description


def _plan_bytes(value):
    return json.dumps([sequence.to_dict() for sequence in value], ensure_ascii=False, separators=(",", ":")).encode()


def test_grasp_is_pure_deterministic_and_does_not_retry():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.pick_place.claw import grasp

    source = inspect.getsource(grasp)
    assert names_in(source) == ([], [])
    tree = ast.parse(source)
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            assert (statement.module or "").partition(".")[0] != "robot_msgs"
        elif isinstance(statement, ast.Import):
            assert all(alias.name.partition(".")[0] != "robot_msgs" for alias in statement.names)
    forbidden = {"runs", "recordings", "attempts", "retries"}
    for node in ast.walk(tree):
        assert not isinstance(node, ast.While), "retry policy belongs in the outer tree"
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            assert not any(isinstance(name, ast.Name) and name.id in forbidden for name in ast.walk(node.iter))
        elif isinstance(node, ast.ImportFrom):
            assert not {alias.name for alias in node.names} & {"run_sequence", "run_hw_sequence"}
    plans, _ = acceptance_plan()
    repeated, _ = acceptance_plan()
    assert all(isinstance(plan, JointCommandSequence) for plan in plans)
    assert _plan_bytes(plans) == _plan_bytes(repeated)
    assert set(plans[0].joints) == set(copy_for("fivebar")[1].joints.names)
    assert plans[1].joints == copy_for("claw")[1].joints.names


def _poses_in_order(samples, grasp):
    import numpy as np
    from scipy.spatial.transform import Rotation

    goal = grasp.pose.to_matrix()
    hover = goal[:3, 3] + [0.0, 0.0, HOVER_M]
    targets = (hover, goal[:3, 3], hover)
    index = 0
    errors = []
    for target in targets:
        for index in range(index, len(samples)):
            actual, speed = samples[index]
            distance = np.linalg.norm(actual[:3, 3] - target)
            angle = Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).magnitude()
            if distance <= CARTESIAN_TOL_M and angle <= ORIENTATION_TOL_RAD and speed <= 0.10:
                errors.append((1000.0 * distance, math.degrees(angle)))
                index += 1
                break
        else:
            pytest.fail(f"five-bar missed physical waypoint {len(errors) + 1} at {target}, accepted errors {errors}")
    return errors


@TWIN
def test_fivebar_reaches_hover_descend_and_lift_on_physical_truth():
    import numpy as np
    from robot_msgs.control import run_sequence
    from sim2real.hardware import FivebarWorld

    sequence, _, grasp = _plan("fivebar")
    samples = []
    with open_twin("fivebar", FivebarWorld(payload_kg=0.045)) as hardware:
        def capture(_tick, state):
            pose = hardware.backend.tool_pose().to_matrix()
            speed = float(np.max(np.abs(state.truth.velocity)))
            samples.append((pose, speed))

        run = run_sequence(hardware, sequence, on_tick=capture, max_seconds=16.0)
    assert run.status == "done", run.result.reason
    errors = _poses_in_order(samples, grasp)
    print(f"five-bar hover, descend, lift errors (mm, degrees): {errors}")


class _LossAfterContact:
    """Remove the real simulated item surface after a sustained physical hold."""

    simulated = True

    def __init__(self, inner, should_slip):
        self.inner = inner
        self.should_slip = should_slip
        self.joint_names = inner.joint_names
        self.period_s = inner.period_s
        self.contact_since = None
        self.removed_at = None
        self.angle_at_loss = None
        self.physical_angles = []

    def write(self, command, defines):
        self.inner.write(command, defines)

    def read(self):
        sample = self.inner.read()
        truth = sample.truth
        now = float(sample.header.stamp)
        self.physical_angles.append(float(truth.position[0]))
        stable_contact = truth.stop_effort[0] > 0.025 and abs(truth.velocity[0]) < 0.035
        if self.should_slip and self.removed_at is None:
            if not stable_contact:
                self.contact_since = None
            elif self.contact_since is None:
                self.contact_since = now
            elif now - self.contact_since >= 0.16:
                # WHY remove the collidable geom: the subsequent angle and torque must arise from MuJoCo.
                model = self.inner.backend.model
                item_geom = model.geom("item").id
                model.geom_contype[item_geom] = 0
                model.geom_conaffinity[item_geom] = 0
                self.removed_at = now
                self.angle_at_loss = float(truth.position[0])
        return sample.replace(truth=None)


def _physical_gap_mm(angle):
    return (JAW_REACH_M * math.sin(angle - BARE_CLOSE_RAD) - 2 * PAD_M) * 1000.0


@pytest.mark.parametrize(("hidden_width_m", "slip"), [(0.0212, False), (0.0248, False), (None, False), (0.0212, True)],
                         ids=["narrow-item", "wide-item", "empty", "item-lost-after-close"])
@TWIN
def test_claw_recovers_hidden_width_and_distinguishes_empty_and_slip(hidden_width_m, slip):
    from robot_models.results import GraspResult
    from robot_msgs.control import run_sequence
    from robot_skills.skills.pick_place.claw.grasp import identify_grasp
    from sim2real.hardware import ClawWorld

    sequence, description, grasp = _plan("claw")
    world = ClawWorld(closed_stop_rad=BARE_CLOSE_RAD, open_stop_rad=OPEN_STOP_RAD, pad_offset_m=PAD_M,
                      item_width_m=hidden_width_m, jaw_reach_m=JAW_REACH_M, start_rad=0.60)
    with open_twin("claw", world) as hardware:
        fixture = _LossAfterContact(hardware, slip)
        run = run_sequence(fixture, sequence, max_seconds=10.0)
    assert all(sample.truth is None for sample in run.states)
    physical_gap = _physical_gap_mm(fixture.physical_angles[-1])
    widest = max(map(_physical_gap_mm, fixture.physical_angles))
    assert widest >= 1000.0 * grasp.pre_grasp_width - 0.5, "physical jaw never opened for approach"
    result = identify_grasp(description, run)
    assert isinstance(result, GraspResult)
    print(f"claw {hidden_width_m=}, {slip=}, terminal physical gap={physical_gap:.4f} mm, "
          f"widest gap={widest:.4f} mm, reported gap={result.gap_mm}, held={result.held}, loss at {fixture.removed_at}")
    if slip:
        assert fixture.removed_at is not None, "mutation did not remove a physically held item"
        before_loss = _physical_gap_mm(fixture.angle_at_loss)
        assert before_loss == pytest.approx(hidden_width_m * 1000.0, abs=0.5)
        assert before_loss - physical_gap > 0.5, "claw never physically moved after its item was removed"
        assert result.slip is True
    else:
        assert run.status == "done", run.result.reason
        assert result.slip is False
        # the one grasp judge decided (bam_grasp_success.grasp_ok at the close and after the lift), never a gap rule of this skill's
        assert {phase: verdict["detector"] for phase, verdict in result.evidence["grasp_success"].items()} == {
            "closed": "D1_claw_gap", "lifted": "D1_claw_gap"}
        if hidden_width_m is None:
            assert physical_gap < 0.5
            assert result.held is False
        else:
            assert physical_gap == pytest.approx(hidden_width_m * 1000.0, abs=0.5)
            assert result.held is True
            assert result.gap_mm == pytest.approx(hidden_width_m * 1000.0, abs=0.5)
