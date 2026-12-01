"""Device-free C1 acceptance on the stock UR5e bench and projected-tag camera.

Run through the migration runner:

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-c8 bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C1 robot_skills tests/test_kinematic_calibration.py

The camera-tag routine is planned, replayed, and fitted. Held-out TCP positions
come from a second replay on the physical twin, with none of those captures
available to the fit. The planar mutation holds the elbow at zero, where the
selected link-frame directions coincide. Touch and hard-stops are replayed as
joint-only motion. Inventory forms that remain unverified include encoder-only
identification, tracker, stack, closed-chain two-robot motion, the full UR
parameter set, BAM FB, and real hardware.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, replace
from functools import cache
from importlib.util import find_spec
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest
from purity import names_in
from robot_controllers.bench.ur5e import (
    TOOL_SITE,
    UR5E_HOME_Q,
    UR5E_JOINTS,
    Ur5eFeedforward,
    load_model,
    ur5e_board_config,
    ur5e_mass_matrix,
)
from robot_models.results import KinematicCalibration
from robot_msgs.control import (
    Capture,
    Condition,
    Elapsed,
    HwCommandSequence,
    JointCommandSequence,
    Recording,
    check,
    run_hw_sequence,
    run_sequence,
    summarize,
)
from robot_msgs.fiducial import FiducialMount
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import NamedPose
from robot_msgs.sensor import CameraInfo, JointState
from robot_msgs.std import Header
from robot_msgs.trajectory import JointLimits
from twins import copy_for, open_twin

ARM, CAMERA = "arm", "camera"
CAMERA_TAG = "camera-tag"
PARAMETERS = ("forearm_link.z_m", "wrist_1_link.z_m")
HIDDEN_WORLDS = ((0.00230, 0.00120), (-0.00220, -0.00135))
PIXEL_SIGMA = 0.06
TRAINING_DEG = (
    (0, 0, 0, 0, 0, 0), (-11, 8, -14, 6, 12, -7), (15, -5, 16, -9, -3, 15),
    (5, 14, -5, 15, 5, 6), (-16, -9, 9, -11, 14, -12), (12, 7, -10, -6, -11, 15),
    (-6, -13, 19, 8, 9, -13), (7, 11, 8, -14, 17, 8), (9, -3, -17, 4, 8, -16),
    (-12, 6, 11, -15, -12, 12), (-4, 14, 3, 17, -9, 5), (15, -8, -8, -5, -14, -4),
)
HOLDOUT_DEG = (
    (-13, 10, 8, 4, -8, 7), (8, -9, -12, -5, 6, 8), (-2, 12, 15, -8, 11, -11),
    (11, 4, -7, 12, -9, 11), (-10, -8, 2, -9, -13, -2), (6, 3, 7, 7, 9, -12),
)
twin = pytest.mark.skipif(find_spec("sim2real") is None, reason="UR5e and camera replay need the sim2real twin runtime")


@cache
def _nominal_model():
    return load_model(frictionloss=False)


@cache
def _nominal_gravity():
    return Ur5eFeedforward("gravity")


@dataclass(frozen=True)
class CalibrationDescription:
    """Nominal arm and instrument priors at the skill boundary.

    RobotConfig contains the ordered NamedPose waypoints in pose_0, pose_1, … .
    `camera_pose` maps optical coordinates into the base frame. `fiducials` are
    surveyed tool-relative mounts. The two public link-frame parameters are
    metre-valued deltas; an empty mapping evaluates the uncalibrated arm.
    `gravity_effort` supplies nominal gravity hold effort in the joint order.
    The hidden model and the held-out captures live exclusively in the tests.
    """

    limits: JointLimits
    intrinsics: CameraInfo
    camera_pose: Pose
    fiducials: tuple[FiducialMount, ...]
    parameter_names: tuple[str, ...] = PARAMETERS
    base_frame: str = "base_link"

    def joint_limits(self) -> JointLimits:
        return self.limits

    def tool_pose(self, state: JointState, parameters=None) -> Pose:
        return Pose.from_matrix(_tool_matrix(state, parameters or {}))

    def gravity_effort(self, positions):
        q = np.array(positions, dtype=float)
        return _nominal_gravity()(q, np.zeros_like(q), np.zeros_like(q))


def _tool_matrix(state, parameters):
    """Predict TCP from nominal link axes, independently of the twin's model factory."""
    encoders = dict(zip(state.name, state.position, strict=True))
    model = _nominal_model()
    data = mujoco.MjData(model)
    data.qpos[:] = [encoders[name] for name in UR5E_JOINTS]
    mujoco.mj_kinematics(model, data)
    site = data.site(TOOL_SITE)
    transform = np.eye(4)
    transform[:3, :3] = site.xmat.reshape(3, 3)
    transform[:3, 3] = site.xpos
    # A body-origin translation moves the TCP along that body's nominal parent axis.
    for parameter in PARAMETERS:
        body = model.body(parameter.split(".")[0])
        parent_rotation = data.xmat[int(body.parentid[0])].reshape(3, 3)
        transform[:3, 3] += float(parameters.get(parameter, 0.0)) * parent_rotation[:, 2]
    return transform


def _description_and_config(positions):
    stock, config = copy_for("ur5e")
    intrinsics = CameraInfo(width=1280, height=960, k=[[1060, 0, 640], [0, 1060, 480], [0, 0, 1]],
                            header=Header(frame_id="surveyed_optical"))
    camera_pose = Pose.from_xyz_rpy(-0.47, -0.13, 1.75, np.pi, 0.0, 0.0)
    tool = Header(frame_id="tool")
    mounts = (
        FiducialMount(id=12, dictionary="DICT_4X4_50", marker_length=0.057, header=tool,
                      pose=Pose.from_xyz_rpy(-0.046, -0.016, 0.008, 0.0, 0.10, 0.0)),
        FiducialMount(id=13, dictionary="DICT_4X4_50", marker_length=0.062, header=tool,
                      pose=Pose.from_xyz_rpy(0.044, 0.021, 0.030, -0.19, 0.40, 0.21)),
    )
    description = CalibrationDescription(stock.joint_limits().select(UR5E_JOINTS), intrinsics, camera_pose, mounts)
    poses = {f"pose_{index}": NamedPose(name=f"pose_{index}", group="kinematic_calibration",
                                       joint_names=UR5E_JOINTS, positions=pose)
             for index, pose in enumerate(positions)}
    return description, config.with_components(poses)


def _poses(degrees):
    return np.asarray(UR5E_HOME_Q) + np.deg2rad(degrees)


def _plan_for(positions, routine=CAMERA_TAG):
    from robot_skills.skills.calibrate.kinematic import kinematic_calibration_sequence

    description, config = _description_and_config(positions)
    return kinematic_calibration_sequence(description, config, routine), description


def acceptance_plan():
    """Public input to the independent two-process serialization check."""
    return _plan_for(_poses(TRAINING_DEG))


def _bytes(plan):
    return json.dumps(plan.to_dict(), separators=(",", ":")).encode()


def test_static_camera_route_and_its_unsettled_mutant():
    from robot_skills.skills.calibrate import kinematic as kinematic_calibration

    source = Path(kinematic_calibration.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("robot_msgs")
        elif isinstance(node, ast.Import):
            assert all(not item.name.startswith("robot_msgs") for item in node.names)

    plan, description = acceptance_plan()
    assert isinstance(plan, HwCommandSequence)
    assert plan.devices == {ARM: "joints", CAMERA: "camera"}
    assert check(plan, description) == [], summarize(plan)
    assert _bytes(plan) == _bytes(acceptance_plan()[0])
    capture_steps = [index for index, step in enumerate(plan.steps) if isinstance(step.message, Capture)]
    assert len(capture_steps) == len(TRAINING_DEG)
    assert all(plan.steps[index].address == CAMERA for index in capture_steps)

    move_index = capture_steps[0] - 1
    move = plan.steps[move_index]
    assert move.address == ARM and isinstance(move.message, JointCommandSequence)
    final = move.message.primitives[-1]
    assert isinstance(final, Condition)
    unsettled = move.message.replace(steps=(*move.message.primitives[:-1], final.replace(until=(Elapsed(duration=0.001),))))
    mutant = plan.replace(steps=(*plan.steps[:move_index], move.replace(message=unsettled), *plan.steps[move_index + 1:]))
    assert any(kind == "capture_settle" for kind, _ in check(mutant, description))
    rejection = run_hw_sequence({}, mutant)
    assert rejection.status == "aborted" and "settle" in rejection.reason


@pytest.mark.parametrize("routine", ["touch", "hard-stops"])
def test_encoder_only_routines_plan_joint_motion_without_a_camera(routine):
    positions = _poses(TRAINING_DEG[:2])
    plan, _ = _plan_for(positions, routine)
    assert isinstance(plan, JointCommandSequence)
    assert _bytes(plan) == _bytes(_plan_for(positions, routine)[0])


def _world_start(positions, hidden, seed):
    from sim2real.hardware import Ur5eWorld

    def geometry(payload_kg, actuator_truth):
        model = load_model(payload_kg=payload_kg, truth=actuator_truth)
        # The physical plant, including collision bodies and sensor geometry, owns these offsets.
        for parameter, displacement_m in zip(PARAMETERS, hidden, strict=True):
            body = model.body(parameter.split(".")[0])
            body.pos[2] += displacement_m
        mujoco.mj_setConst(model, mujoco.MjData(model))
        return model

    stock = ur5e_board_config()
    # WHY damp the bench: the instrument samples a stationary arm, including at the planar stops.
    inertia = np.diag(ur5e_mass_matrix()(np.asarray(UR5E_HOME_Q)))
    frequency = 2.0 * np.pi * 3.0
    board = replace(stock, kp_nm_rad=tuple(inertia * frequency**2),
                    kd_nm_s_rad=tuple(inertia * 2.0 * frequency), encoder_counts_per_rev=2**18)
    return Ur5eWorld(start_q=dict(zip(UR5E_JOINTS, positions[0], strict=True)), board_config=board,
                     model_factory=geometry, seed=seed)


def _replay(plan, description, positions, hidden, seed):
    from sim2real.hardware.camera_twin import CameraWorld

    physical_poses = []
    with open_twin("ur5e", _world_start(positions, hidden, seed)) as arm:
        def capture_pose():
            pose = arm.backend.tool_pose()
            physical_poses.append(pose)
            return pose

        world = CameraWorld(description.camera_pose, description.intrinsics, description.fiducials,
                            tool_pose=capture_pose, clock_s=lambda: arm.read().header.stamp,
                            pixel_noise_px=PIXEL_SIGMA, seed=seed)
        with open_twin("camera", world) as camera:
            recording = run_hw_sequence({ARM: arm, CAMERA: camera}, plan)
    assert recording.status == "done", recording.reason
    assert len(recording.captures) == len(physical_poses) == len(positions)
    _check_measurements(recording, description, physical_poses)
    attained = np.array([sample.joint_state.position for sample in recording.captures.values()])
    assert np.max(np.abs(attained - positions)) < np.deg2rad(3.0), "camera exposures must visit the planned spread"
    return Recording(captures=recording.captures), physical_poses


def _check_measurements(recording, description, physical_poses):
    camera_from_base = np.linalg.inv(description.camera_pose.to_matrix())
    rotation, _ = cv2.Rodrigues(camera_from_base[:3, :3])
    previous_stamp = 0.0
    for sample, physical_pose in zip(recording.captures.values(), physical_poses, strict=True):
        state = sample.joint_state
        assert isinstance(state, JointState)
        assert set(state.name) == set(UR5E_JOINTS)
        assert sample.stamp == sample.frame.header.stamp == state.header.stamp
        assert sample.stamp > previous_stamp
        assert sample.settle_residual == pytest.approx(np.max(np.abs(state.velocity)))
        detections = {item.id: item for item in sample.frame.detections}
        assert set(detections) == {mount.id for mount in description.fiducials}
        for mount in description.fiducials:
            points = mount.transformed(physical_pose, description.base_frame).corners_in_parent()
            pixels, _ = cv2.projectPoints(points, rotation, camera_from_base[:3, 3], description.intrinsics.k, None)
            pixel_errors = pixels.reshape(-1, 2) - detections[mount.id].corners
            assert np.max(np.abs(pixel_errors)) < 5 * PIXEL_SIGMA
        previous_stamp = sample.stamp


@twin
@pytest.mark.parametrize("routine", ["touch", "hard-stops"])
def test_encoder_motion_executes_on_the_stock_arm_without_a_camera(routine):
    positions = _poses(TRAINING_DEG[:2])
    plan, _ = _plan_for(positions, routine)
    with open_twin("ur5e", _world_start(positions, HIDDEN_WORLDS[0], 32)) as arm:
        start = arm.backend.tool_pose().position.as_array()
        run = run_sequence(arm, plan)
        end = arm.backend.tool_pose().position.as_array()
    assert run.status == "done", run.reason
    assert np.linalg.norm(end - start) > 0.025


def _rms_tool_error(recording, physical_poses, parameters):
    residuals = [_tool_matrix(capture.joint_state, parameters)[:3, 3] - pose.position.as_array()
                 for capture, pose in zip(recording.captures.values(), physical_poses, strict=True)]
    return float(np.sqrt(np.mean(np.sum(np.square(residuals), axis=1))))


@twin
@pytest.mark.parametrize(("hidden", "seed"), tuple(zip(HIDDEN_WORLDS, (81, 602), strict=True)), ids=("longer", "shorter"))
def test_camera_fit_recovers_held_out_physical_tcp(hidden, seed):
    from robot_skills.skills.calibrate.kinematic import identify_kinematics

    training_plan, description = acceptance_plan()
    training, _ = _replay(training_plan, description, _poses(TRAINING_DEG), hidden, seed)
    estimate = identify_kinematics(description, training)
    assert isinstance(estimate, KinematicCalibration) and estimate.ok, estimate
    assert set(PARAMETERS) <= set(estimate.parameters)

    held_out_positions = _poses(HOLDOUT_DEG)
    held_out_plan, _ = _plan_for(held_out_positions)
    held_out, true_poses = _replay(held_out_plan, description, held_out_positions, hidden, seed + 13)
    before = _rms_tool_error(held_out, true_poses, {})
    after = _rms_tool_error(held_out, true_poses, estimate.parameters)
    print(f"C1 seed {seed}: physical held-out TCP {before * 1000:.4f} → {after * 1000:.4f} mm RMS")
    assert 0.0023 <= before <= 0.0035
    assert after < 0.0004


@twin
def test_planar_excitation_cannot_separate_the_two_link_frames():
    from robot_skills.skills.calibrate.kinematic import identify_kinematics

    positions = np.tile(UR5E_HOME_Q, (8, 1))
    positions[:, 1] += np.deg2rad([-15, 11, 0, 17, -9, 5, -3, 14])
    positions[:, 2] = 0.0
    plan, description = _plan_for(positions)
    recording, true_poses = _replay(plan, description, positions, HIDDEN_WORLDS[0], 441)
    tool_points = np.array([pose.position.as_array() for pose in true_poses])
    centered = tool_points - tool_points.mean(axis=0)
    plane_singular_values = np.linalg.svd(centered, compute_uv=False)
    assert plane_singular_values[-1] < 0.01 * plane_singular_values[0]
    directions = []
    for capture in recording.captures.values():
        state = capture.joint_state
        nominal = _tool_matrix(state, {})[:3, 3]
        directions.append(np.column_stack([_tool_matrix(state, {name: 0.001})[:3, 3] - nominal for name in PARAMETERS]))
    singular_values = np.linalg.svd(np.vstack(directions), compute_uv=False)
    weak = singular_values[-1] / singular_values[0]
    print(f"C1 planar mutation: weakest link-frame direction {weak * 100:.4f}% of strongest")
    assert weak < 0.01
    try:
        estimate = identify_kinematics(description, recording)
    except ValueError as error:
        detail = str(error)
    else:
        assert isinstance(estimate, KinematicCalibration) and not estimate.ok, estimate
        detail = estimate.detail
    assert any(word in detail.lower() for word in ("unobserv", "rank", "planar", "degenerate")), detail
