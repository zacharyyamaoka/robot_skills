"""Device-free C3 acceptance. Use the interpreter and isolation command in
tests/twins.py with tests/test_aruco_check.py as its pytest target.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest
from purity import names_in
from robot_controllers.bench.ur5e import TOOL_SITE, UR5E_HOME_Q, Ur5eFeedforward, load_model, ur5e_board_config
from robot_models.results import AsBuilt
from robot_msgs.control import (
    Capture,
    Condition,
    Elapsed,
    HwCommandSequence,
    JointCommandSequence,
    Recording,
    check,
    run_hw_sequence,
    summarize,
)
from robot_msgs.fiducial import FiducialArray, FiducialMount
from robot_msgs.geometry import Pose, PoseStamped
from robot_msgs.manipulation import NamedPose
from robot_msgs.sensor import CameraInfo, JointState
from robot_msgs.std import Header
from robot_msgs.trajectory import JointLimits
from sim2real.hardware import Ur5eWorld
from sim2real.hardware.camera_twin import CameraWorld
from twins import copy_for, open_twin

CAMERA = "as_built_camera"
TOOL_FRAME = "tool"
DICTIONARY = "DICT_4X4_50"
SURVEYED_MARKER = 9
HOLDOUT_STOPS = {2, 7, 12, 19}
STICKER_GATE_MM = 0.5
OFFSET_GATE_DEG = 0.05
SWEEP_DEG = (
    (0, 0, 0, 0, 0, 0),
    (-13, 8, -10, 6, -13, 18),
    (15, -7, 5, -9, 8, -23),
    (-10, -11, 11, -13, 8, 24),
    (13, 8, -7, 11, -12, -14),
    (-16, 5, 6, -10, 5, -20),
    (9, -10, 10, 12, 12, 20),
    (-5, 12, -5, 16, -13, -24),
    (6, 10, 11, -14, 10, -16),
    (14, -5, -12, 11, 4, 16),
    (-12, -6, -8, 8, -5, 21),
    (5, -8, 12, -15, -14, -21),
    (-9, 7, 10, 15, 10, 19),
    (10, 12, -11, -12, -8, -17),
    (-13, -9, 4, 13, 14, 23),
    (11, -11, -6, -9, 9, 13),
    (-9, 5, -7, 30, -23, 4),
    (5, 8, 0, -31, 5, 19),
    (-7, -6, 4, 28, 27, -18),
    (-10, 2, -1, -9, -32, -23),
    (6, 5, -3, -24, 29, -6),
    (12, -6, 1, 18, -32, 22),
    (4, -9, -3, -29, -31, 2),
    (-3, 7, 9, 13, 34, -17),
)


@cache
def _nominal_model():
    return load_model(frictionloss=False)


@cache
def _nominal_gravity():
    return Ur5eFeedforward("gravity")


@dataclass(frozen=True)
class AsBuiltDescription:
    """Nominal inputs for the planner and fit.

    RobotConfig contains the joint NamedPose components pose_0 through pose_23.
    Known camera_pose is base-from-camera in base_frame. Each fiducial has a
    surveyed or CAD tool-relative mount. surveyed_marker_keys identifies
    independently surveyed anchors whose tool-relative pose is fixed in the fit.
    tool_pose returns base-from-tool for a joint reading in the physical frame.
    gravity_effort returns a nominal hold effort in N·m by joint name.
    The fit reports encoder minus physical angle and tool-relative sticker poses
    under dictionary:id keys.
    """

    limits: JointLimits
    intrinsics: CameraInfo
    camera_pose: Pose
    fiducials: tuple[FiducialMount, ...]
    surveyed_marker_keys: tuple[tuple[str, int], ...]
    base_frame: str = "base_link"

    def joint_limits(self) -> JointLimits:
        return self.limits

    def tool_pose(self, state: JointState) -> Pose:
        measured = dict(zip(state.name, state.position, strict=True))
        model = _nominal_model()
        data = mujoco.MjData(model)
        data.qpos[:] = [measured[joint] for joint in self.limits.joint_names]
        mujoco.mj_kinematics(model, data)
        tool = data.site(TOOL_SITE)
        transform = np.eye(4)
        transform[:3, :3] = tool.xmat.reshape(3, 3)
        transform[:3, 3] = tool.xpos
        return Pose.from_matrix(transform)

    def gravity_effort(self, positions):
        names = self.limits.joint_names
        angles = np.array([positions[joint] for joint in names])
        zero = np.zeros(len(angles))
        return dict(zip(names, _nominal_gravity()(angles, zero, zero), strict=True))


def _description_and_config():
    stock, config = copy_for("ur5e")
    names = config.joints.names
    intrinsics = CameraInfo(
        width=1920, height=1440, k=[[950, 0, 960], [0, 969, 720], [0, 0, 1]],
        header=Header(frame_id="as_built_optical"),
    )
    tool = Header(frame_id=TOOL_FRAME)
    fiducials = (
        FiducialMount(id=SURVEYED_MARKER, dictionary=DICTIONARY, marker_length=0.040, header=tool,
                      pose=Pose.from_xyz_rpy(0.0, 0.055, 0.019, 0.10, -0.17, 0.05)),
        FiducialMount(id=17, dictionary=DICTIONARY, marker_length=0.037, header=tool,
                      pose=Pose.from_xyz_rpy(-0.049, -0.021, 0.023, -0.16, 0.15, 0.27)),
        FiducialMount(id=23, dictionary=DICTIONARY, marker_length=0.045, header=tool,
                      pose=Pose.from_xyz_rpy(0.053, -0.024, 0.012, 0.19, -0.11, -0.21)),
    )
    # WHY survey one tool tag: rotating every free mount about the last joint's
    # axis can cancel a wrist_3 offset exactly, even with a calibrated camera.
    rd = AsBuiltDescription(
        stock.joint_limits().select(names), intrinsics,
        Pose.from_xyz_rpy(-0.62, -0.135, -0.23, 0, 0, 0),
        fiducials, ((DICTIONARY, SURVEYED_MARKER),),
    )
    poses = {
        f"pose_{index}": NamedPose(name=f"pose_{index}", group="as_built", joint_names=names, positions=positions)
        for index, positions in enumerate(np.asarray(UR5E_HOME_Q) + np.deg2rad(SWEEP_DEG))
    }
    return rd, config.with_components(poses)


def acceptance_plan():
    """Build the sequence from public inputs for dispatcher byte comparison."""
    from robot_skills.skills.calibrate.aruco_check import aruco_check_sequence

    rd, config = _description_and_config()
    return aruco_check_sequence(rd, config, CAMERA), rd


def test_as_built_plan_is_admissible_and_missing_settle_refuses_before_io():
    from robot_skills.skills.calibrate import aruco_check

    plan, rd = acceptance_plan()
    repeated, _ = acceptance_plan()
    assert plan.to_dict() == repeated.to_dict()
    assert names_in(Path(aruco_check.__file__).read_text()) == ([], [])
    assert isinstance(plan, HwCommandSequence)
    assert plan.devices == {"arm": "joints", CAMERA: "camera"}
    assert check(plan, rd) == [], summarize(plan)
    assert len(plan.steps) == 2 * len(SWEEP_DEG)
    for move, capture in zip(plan.steps[::2], plan.steps[1::2], strict=True):
        assert move.address == "arm" and isinstance(move.message, JointCommandSequence)
        assert capture.address == CAMERA and isinstance(capture.message, Capture)

    first = plan.steps[0]
    sequence = first.message
    final = sequence.primitives[-1]
    assert isinstance(final, Condition)
    no_settle = final.replace(until=(Elapsed(duration=0.001),))
    mutant = plan.replace(steps=(
        first.replace(message=sequence.replace(steps=(*sequence.primitives[:-1], no_settle))),
        *plan.steps[1:],
    ))
    assert "capture_settle" in {kind for kind, _ in check(mutant, rd)}
    refused = run_hw_sequence({}, mutant)
    assert refused.status == "aborted" and "settle" in refused.reason.lower()


def _hidden_world(rd, seed):
    random = np.random.default_rng(seed)
    sign = random.choice((-1, 1), size=len(rd.limits.joint_names))
    offsets = sign * np.deg2rad(random.uniform(0.15, 0.34, len(sign)))
    mounts = []
    for nominal in rd.fiducials:
        if nominal.key in rd.surveyed_marker_keys:
            mounts.append(nominal)
            continue
        direction = random.normal(size=3)
        delta = random.uniform(0.0018, 0.0037) * direction / np.linalg.norm(direction)
        turns = np.deg2rad(random.uniform(-3.1, 3.1, 3))
        mounts.append(nominal.replace(pose=nominal.pose @ Pose.from_xyz_rpy(*delta, *turns)))
    return dict(zip(rd.limits.joint_names, offsets, strict=True)), tuple(mounts)


def _capture(plan, rd, offsets, mounts, seed):
    # The stock camera twin test uses these board gains: the default gains
    # can oscillate between encoder ticks while an exposure requires settling.
    # WHY lower the velocity filter for this stationary sweep: a one-count
    # change at 4 kHz otherwise appears as a large instantaneous speed.
    stock = ur5e_board_config()
    board = replace(stock, kp_nm_rad=tuple(gain * 0.15 for gain in stock.kp_nm_rad),
                    kd_nm_s_rad=tuple(gain * 0.2 for gain in stock.kd_nm_s_rad), velocity_filter_hz=8.0)
    with open_twin("ur5e", Ur5eWorld(encoder_offset=offsets, board_config=board)) as arm:
        world = CameraWorld(
            camera_pose=rd.camera_pose, intrinsics=rd.intrinsics, markers=mounts,
            tool_pose=arm.backend.tool_pose, clock_s=lambda: arm.read().header.stamp,
            pixel_noise_px=0.055, seed=seed, base_frame=rd.base_frame,
        )
        with open_twin("camera", world) as camera:
            return run_hw_sequence({"arm": arm, CAMERA: camera}, plan)


def _views(recording, rd):
    assert recording.status == "done", recording.reason
    assert len(recording.runs) == len(recording.captures) == len(SWEEP_DEG)
    by_time = sorted(recording.captures.items(), key=lambda item: item[1].stamp)
    stamp = 0.0
    keys = {mount.key for mount in rd.fiducials}
    for tag, capture in by_time:
        assert isinstance(capture.frame, FiducialArray), tag
        assert set(capture.frame.keys) == keys, tag
        assert isinstance(capture.joint_state, JointState), tag
        assert set(capture.joint_state.name) == set(rd.limits.joint_names), tag
        assert capture.stamp > stamp, tag
        assert capture.stamp == capture.frame.header.stamp == capture.joint_state.header.stamp, tag
        assert 0 <= capture.settle_residual == pytest.approx(np.max(np.abs(capture.joint_state.velocity))), tag
        stamp = capture.stamp
    return by_time


def _pixel_rms(rd, captures, tool_mounts, offsets):
    """Independent OpenCV projection of complete views unused in the fit."""
    camera_from_base = np.linalg.inv(rd.camera_pose.to_matrix())
    errors = []
    for capture in captures:
        sample = capture.joint_state
        corrected = sample.replace(position=[value - offsets.get(name, 0.0)
                                             for name, value in zip(sample.name, sample.position, strict=True)])
        camera_from_tool = camera_from_base @ rd.tool_pose(corrected).to_matrix()
        for detection in capture.frame.detections:
            mount = tool_mounts[detection.key]
            camera_from_marker = camera_from_tool @ mount.pose.to_matrix()
            rotation, _ = cv2.Rodrigues(camera_from_marker[:3, :3])
            half = mount.marker_length / 2
            corners = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
            predicted, _ = cv2.projectPoints(corners, rotation, camera_from_marker[:3, 3], rd.intrinsics.k, None)
            errors.extend(predicted.reshape(-1, 2) - detection.corners)
    return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1))))


@pytest.mark.parametrize("seed", [1709, 4037], ids=("assembly_a", "assembly_b"))
def test_recovers_hidden_sticker_centres_and_joint_offsets_from_stock_captures(seed):
    from robot_skills.skills.calibrate.aruco_check import identify_as_built

    plan, rd = acceptance_plan()
    offsets, mounts = _hidden_world(rd, seed)
    views = _views(_capture(plan, rd, offsets, mounts, seed), rd)
    # WHY omit the joint runs: ServoState truth belongs to the independent
    # simulator. Capture rows expose only the image detections and encoder reads.
    fitting = Recording(captures={tag: capture for index, (tag, capture) in enumerate(views)
                                  if index not in HOLDOUT_STOPS})
    holdout = [capture for index, (_, capture) in enumerate(views) if index in HOLDOUT_STOPS]
    estimate = identify_as_built(rd, fitting)
    assert isinstance(estimate, AsBuilt) and estimate.ok, estimate
    assert set(estimate.joint_offsets_rad) == set(offsets)
    angular_errors = {
        name: abs(np.rad2deg(estimate.joint_offsets_rad[name] - true)) for name, true in offsets.items()
    }
    estimated_mounts = {mount.key: mount for mount in rd.fiducials}
    centre_errors = {}
    for actual in mounts:
        if actual.key in rd.surveyed_marker_keys:
            continue
        solved = estimate.sticker_poses[f"{actual.dictionary}:{actual.id}"]
        assert isinstance(solved, PoseStamped) and solved.header.frame_id == TOOL_FRAME
        centre_errors[actual.id] = 1000 * np.linalg.norm(solved.pose.position.as_array() - actual.pose.position.as_array())
        estimated_mounts[actual.key] = estimated_mounts[actual.key].replace(pose=solved.pose)
    nominal_rms = _pixel_rms(rd, holdout, {mount.key: mount for mount in rd.fiducials}, {})
    fitted_rms = _pixel_rms(rd, holdout, estimated_mounts, estimate.joint_offsets_rad)
    print(f"C3 seed {seed}: sticker errors mm {centre_errors}, encoder errors deg {angular_errors}, "
          f"held-out pixel RMS {nominal_rms:.4f} to {fitted_rms:.4f}")
    assert max(centre_errors.values()) <= STICKER_GATE_MM
    assert max(angular_errors.values()) <= OFFSET_GATE_DEG
    assert fitted_rms < nominal_rms
