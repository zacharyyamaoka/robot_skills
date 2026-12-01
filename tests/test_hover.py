"""Device-free P3 hover acceptance.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-c8 \
      bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P3 robot_skills tests/test_hover.py

The nominal copy supplies closed-chain FK/IK, gravity effort, and a measured
belt-plane prior. The sighting names one item and its fiducial. The runner gets
private plant load and camera geometry. Its physical TCP sample scores both
encoder gates at exposure. The stock camera projects tags without occlusion
physics, so the missing-item world withholds the item tag and retains a decoy.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


BASE = "base_link"
CAMERA = "overhead"
ITEM = 24
DECOY = 20
DICTIONARY = "DICT_4X4_50"
J2 = "revolute_6"
HEIGHT_M = 0.034
LATERAL_LIMIT_M = 0.006
VERTICAL_LIMIT_M = 0.003
ERROR_TOL_M = 0.0005
TWIN = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="MuJoCo hover twins are unavailable")


@cache
def _model():
    from robot_controllers.bench.fivebar import load_model

    return load_model(nominal=True)


def _tool_matrix(angles):
    import mujoco
    from robot_controllers.bench.fivebar import TOOL_SITE, closed_qpos

    model = _model()
    data = mujoco.MjData(model)
    data.qpos[:] = closed_qpos(angles)
    mujoco.mj_kinematics(model, data)
    site = data.site(TOOL_SITE)
    matrix = np.eye(4)
    matrix[:3, :3] = site.xmat.reshape(3, 3)
    matrix[:3, 3] = site.xpos
    return matrix


@dataclass(frozen=True)
class _HoverDescription:
    """Surveyed hover setup and nominal kinematics, independent of either twin.

    The item row has `centre_arm_base_m`, `fiducial_id` and
    `fiducial_dictionary`. The hover is that center plus `hover_clearance_m`
    along the plane normal, at `hover_orientation`. The identifier gets this
    description and a Recording only. It needs the public target and tag
    identity carried in the plan, for example through the capture tag or joint
    run name, since the runner does not retain the original Sighting or plan.
    """

    nominal: object
    joint_names: tuple[str, ...]
    home_positions: tuple[float, ...]
    belt_plane: object
    hover_orientation: object
    base_frame: str = BASE
    hover_clearance_m: float = HEIGHT_M
    lateral_limit_m: float = LATERAL_LIMIT_M
    vertical_limit_m: float = VERTICAL_LIMIT_M
    j2_joint: str = J2

    def joint_limits(self):
        return self.nominal.joint_limits().select(self.joint_names)

    def tool_pose(self, state):
        from robot_msgs.geometry import Pose

        measured = dict(zip(state.name, state.position, strict=True))
        return Pose.from_matrix(_tool_matrix([measured[joint] for joint in self.joint_names]))

    def solve_ik(self, pose):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        target = pose.to_matrix()
        home = np.array(self.home_positions)

        def residual(angles):
            measured = _tool_matrix(angles)
            rotation = Rotation.from_matrix(target[:3, :3].T @ measured[:3, :3]).as_rotvec()
            return np.r_[10 * (measured[:3, 3] - target[:3, 3]), rotation]

        fit = least_squares(residual, home, bounds=(home - 0.23, home + 0.23))
        if np.linalg.norm(residual(fit.x)) > 1e-6:
            raise ValueError("hover target lies outside the nominal IK patch")
        return dict(zip(self.joint_names, map(float, fit.x), strict=True))

    def gravity_effort(self, positions):
        from robot_controllers.bench.fivebar import fivebar_feedforward

        angles = np.array([positions[joint] for joint in self.joint_names])
        zero = np.zeros_like(angles)
        effort = fivebar_feedforward("gravity")(angles, zero, zero)
        return dict(zip(self.joint_names, map(float, effort), strict=True))


def _fixture():
    from robot_controllers.bench.fivebar import FIVEBAR_HOME_Q
    from robot_msgs.geometry import Pose
    from robot_msgs.shape import Plane
    from robot_msgs.vision import Sighting

    nominal, config = copy_for("fivebar")
    hover = _tool_matrix(np.array(FIVEBAR_HOME_Q) + [0.025, 0.035, 0.018, 0.0, 0.0, 0.0])
    normal = np.array([0.013, -0.021, 1.0])
    normal /= np.linalg.norm(normal)
    center = hover[:3, 3] - HEIGHT_M * normal
    description = _HoverDescription(nominal, config.joints.names, FIVEBAR_HOME_Q,
                                    Plane.from_point_normal(center, normal), Pose.from_matrix(hover).orientation)
    sighting = Sighting(items=({"id": "hover-item", "centre_arm_base_m": center.tolist(), "width_m": 0.023,
                               "fiducial_id": ITEM, "fiducial_dictionary": DICTIONARY},), base_frame=BASE, stamp=0.0)
    return description, config, sighting


def _bytes(plan):
    return json.dumps(plan.to_dict(), separators=(",", ":"), sort_keys=True).encode()


def acceptance_plan():
    from robot_skills.skills.pick_place.hover import hover_sequence

    description, config, sighting = _fixture()
    return hover_sequence(description, config, sighting, CAMERA), description


@TWIN
def test_hover_plan_is_pure_and_static_check_rejects_unsettled_capture():
    from robot_msgs.control import Capture, Condition, Elapsed, HwCommandSequence, check, run_hw_sequence
    from robot_skills.skills.pick_place import hover

    source = Path(hover.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(name.name.split(".")[0] != "robot_msgs" for name in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"

    plan, description = acceptance_plan()
    same, _ = acceptance_plan()
    assert isinstance(plan, HwCommandSequence)
    assert _bytes(plan) == _bytes(same)
    assert plan.devices[CAMERA] == "camera"
    assert check(plan, description) == []
    capture_index = next(index for index, step in enumerate(plan.steps) if isinstance(step.message, Capture))
    assert capture_index > 0
    move = plan.steps[capture_index - 1]
    primitives = move.message.primitives
    unsettled = move.message.replace(steps=(*primitives[:-1], Condition((Elapsed(duration=0.001),))))
    mutant = plan.replace(steps=(*plan.steps[:capture_index - 1], move.replace(message=unsettled),
                                 *plan.steps[capture_index:]))
    assert [reason for reason, _ in check(mutant, description)] == ["capture_settle"]
    rejected = run_hw_sequence({}, mutant)
    assert rejected.status == "aborted" and "settle" in rejected.reason.lower()


def test_detent_aim_changes_only_j2_joint_targets_and_empty_map_is_identity():
    from types import SimpleNamespace

    from robot_models.results import DetentMap
    from robot_msgs.control import Capture, Command, Condition, HwCommandSequence, HwStep, JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Settled
    from robot_skills.skills.pick_place.hover import aim_j2_detent

    c1 = "revolute_7"
    axes = (J2, c1)
    settle = Condition((Settled(joints=axes, speed=0.02, dwell=0.1),), timeout=3.0)
    start, target = 0.31, 0.39

    def moves(j2, crank):
        return Command(tuple(JointCommand.to(joint, position, speed=0.20, max_effort=7.0)
                             for joint, position in zip(axes, (j2, crank), strict=True)))

    lane = JointCommandSequence(joint_names=axes, steps=(moves(start, 0.55), settle, moves(target, 0.50), settle))
    plan = HwCommandSequence(devices={"arm": "joints", CAMERA: "camera"},
                             steps=(HwStep("arm", lane), HwStep(CAMERA, Capture("hover"))))
    description = SimpleNamespace(j2_joint=J2, joint_names=axes)
    original = _bytes(plan)
    assert _bytes(aim_j2_detent(description, plan, DetentMap())) == original

    detents = DetentMap(ok=True, joint=J2, cycles_per_rev=50, phase_rad=target, amplitude_nm=0.8)
    aimed = aim_j2_detent(description, plan, detents)
    assert _bytes(plan) == original
    assert aimed.steps[0].message.primitives[2].commands[0].position > target
    before = plan.to_dict()
    after = aimed.to_dict()
    # Ignore just the absolute J2 targets in joint steps. All other bytes are held.
    for document in (before, after):
        for step in document["steps"]:
            if step["address"] == "arm":
                for primitive in step["message"]["steps"]:
                    for command in primitive.get("commands", ()):
                        if command["joint"] == J2:
                            command["position"] = None
    assert after == before


def _run(plan, description, sighting, *, visible, payload_kg):
    from robot_msgs.control import run_hw_sequence
    from robot_msgs.fiducial import FiducialMount
    from robot_msgs.geometry import Pose
    from robot_msgs.sensor import CameraInfo
    from robot_msgs.std import Header
    from sim2real.hardware.camera_twin import CameraWorld
    from sim2real.hardware.fivebar_twin import FivebarWorld

    center = np.array(sighting.items[0]["centre_arm_base_m"])
    intrinsics = CameraInfo(width=1280, height=960, k=[[730.0, 0, 640.0], [0, 740.0, 480.0], [0, 0, 1]],
                            header=Header(frame_id="overhead_optical"))
    camera_pose = Pose.from_xyz_rpy(*(center + [-0.022, 0.012, 0.42]), math.pi, 0.0, 0.0)
    item = FiducialMount(id=ITEM, dictionary=DICTIONARY, marker_length=0.018, header=Header(frame_id=BASE),
                         pose=Pose.from_xyz_rpy(*center, math.pi, 0.0, 0.0))
    decoy = FiducialMount(id=DECOY, dictionary=DICTIONARY, marker_length=0.02, header=Header(frame_id="tool"),
                          pose=Pose.from_xyz_rpy(0.015, 0.0, 0.0, 0.0, 0.0, 0.0))
    markers = (item, decoy) if visible else (decoy,)
    arm_address = next(address for address, kind in plan.devices.items() if kind == "joints")
    with open_twin("fivebar", FivebarWorld(payload_kg=payload_kg, seed=43)) as arm:
        camera_world = CameraWorld(camera_pose, intrinsics, markers, tool_pose=arm.backend.tool_pose,
                                   clock_s=lambda: arm.read().header.stamp, pixel_noise_px=0.1, seed=41)
        with open_twin("camera", camera_world) as camera:
            recording = run_hw_sequence({arm_address: arm, CAMERA: camera}, plan)
    assert recording.status == "done", recording.reason
    assert recording.captures
    frame = tuple(recording.captures.values())[-1]
    assert frame.joint_state is not None
    assert frame.stamp == frame.joint_state.header.stamp
    sample = next(state for run in reversed(recording.runs) for state in reversed(run.states)
                  if state.header.stamp == frame.stamp)
    assert frame.settle_residual is not None and math.isfinite(frame.settle_residual)
    assert {detection.id for detection in frame.frame.detections} == ({ITEM, DECOY} if visible else {DECOY})
    tcp = np.array([sample.truth.meta[f"tool_{axis}_m"] for axis in "xyz"])
    delta = tcp - center
    normal = description.belt_plane.coef[:3]
    height = float(np.dot(delta, normal))
    expected = float(np.linalg.norm(delta - height * normal)), height - HEIGHT_M
    # WHY remove every truth sample before identification. Encoder FK must earn the error.
    sensed = tuple(replace(run, states=[state.replace(truth=None) for state in run.states]) for run in recording.runs)
    return replace(recording, runs=sensed), expected


def _assert_hover(result, expected, *, seen):
    from robot_models.results import HoverResult

    assert isinstance(result, HoverResult)
    gates = {name.upper(): value for name, value in result.gates.items()}
    lateral, vertical = expected
    assert gates["SEEN"] is seen
    assert gates["LATERAL"] == (lateral <= LATERAL_LIMIT_M)
    assert gates["VERTICAL"] == (abs(vertical) <= VERTICAL_LIMIT_M)
    assert result.lateral_error_m == pytest.approx(lateral, abs=ERROR_TOL_M)
    assert result.vertical_error_m == pytest.approx(vertical, abs=ERROR_TOL_M)


@TWIN
@pytest.mark.parametrize(("visible", "load"), [(True, 0.05), (False, 0.18)], ids=["seen", "hidden-with-decoy"])
def test_hover_reads_encoder_geometry_and_visibility_on_the_physical_twin(visible, load):
    from robot_skills.skills.pick_place.hover import hover_sequence, identify_hover

    description, config, sighting = _fixture()
    plan = hover_sequence(description, config, sighting, CAMERA)
    recording, expected = _run(plan, description, sighting, visible=visible, payload_kg=load)
    result = identify_hover(description, recording)
    lateral, vertical = expected
    print(f"Seen={visible}: physical lateral {1000*lateral:.5f} mm, vertical {1000*vertical:+.5f} mm; "
          f"encoder errors {1000*result.lateral_error_m:.5f} mm, {1000*result.vertical_error_m:+.5f} mm")
    _assert_hover(result, expected, seen=visible)

    if visible:
        assert lateral <= LATERAL_LIMIT_M and abs(vertical) <= VERTICAL_LIMIT_M, "visible hover must reach its target"
        captures = {
            tag: replace(capture, frame=capture.frame.replace(
                detections=tuple(detection for detection in capture.frame.detections if detection.id != ITEM),
            ))
            for tag, capture in recording.captures.items()
        }
        missing = identify_hover(description, replace(recording, captures=captures))
        _assert_hover(missing, expected, seen=False)
        assert missing.lateral_error_m == result.lateral_error_m
        assert missing.vertical_error_m == result.vertical_error_m
