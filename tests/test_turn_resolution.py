"""Device-free H5 acceptance on the stock six-drive five-bar and camera twins.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-c8 \
      bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/H5 robot_skills tests/test_turn_resolution.py

The skill gets surveyed camera/marker geometry, nominal working-branch FK, and
the rotor turn priors. The simulator alone gets the perturbed start and encoder
latches. Camera frames, measured joint states, and the absence of camera
agreement are scored with the same programs and physical arm starts.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


CAMERA = "overhead"
PROBE_JOINT = "revolute_7"
WRIST_JOINT = "revolute_17"
TURN_RAD = math.radians(36.0)
SEEDS = tuple(range(510, 520))
TWIN = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="MuJoCo turn-resolution twins are unavailable")


@cache
def _nominal_model():
    from robot_controllers.bench.fivebar import load_model

    return load_model(nominal=True)


@dataclass(frozen=True)
class _TurnDescription:
    """Known geometry and canonical signed correction candidates.

    A candidate adds `turns[joint] * rotor_turn_rad[joint]` to the reported
    output position. `tool_pose` expects a corrected JointState and raises
    ValueError when those angles cannot close the working five-bar assembly.
    Camera pose and fiducial mounts are base-from-camera and tool-from-marker.
    """

    limits: object
    camera_pose: object
    intrinsics: object
    fiducials: tuple
    rotor_turn_rad: Mapping[str, float]
    turn_options: tuple[int, ...] = (-1, 0, 1)
    base_frame: str = "base_link"
    probe_joint: str = PROBE_JOINT
    probe_effort_nm: float = 2.0

    def joint_limits(self):
        return self.limits

    def tool_pose(self, state):
        import mujoco
        from robot_controllers.bench.fivebar import MJCF_JOINTS, TOOL_SITE, closed_qpos
        from robot_msgs.geometry import Pose

        measured = dict(zip(state.name, state.position, strict=True))
        model = _nominal_model()
        data = mujoco.MjData(model)
        data.qpos[:] = closed_qpos([measured[joint] for joint in MJCF_JOINTS])
        mujoco.mj_kinematics(model, data)
        tool = data.site(TOOL_SITE)
        matrix = np.eye(4)
        matrix[:3, :3] = tool.xmat.reshape(3, 3)
        matrix[:3, 3] = tool.xpos
        return Pose.from_matrix(matrix)


def _nominal_copy():
    from robot_msgs.fiducial import FiducialMount
    from robot_msgs.geometry import Pose
    from robot_msgs.sensor import CameraInfo
    from robot_msgs.std import Header

    description, config = copy_for("fivebar")
    camera_pose = Pose.from_xyz_rpy(-0.46, -0.12, 0.25, *np.deg2rad([174.0, 5.0, -8.0]))
    intrinsics = CameraInfo(width=1280, height=960, k=[[730.0, 0, 634.0], [0, 748.0, 486.0], [0, 0, 1]],
                           header=Header(frame_id="overhead_optical"))
    marker_frame = Header(frame_id="tool")
    markers = (
        FiducialMount(id=20, dictionary="DICT_4X4_50", marker_length=0.044, header=marker_frame,
                      pose=Pose.from_xyz_rpy(-0.035, 0, 0.031, 0.18, 0.12, 0.0)),
        FiducialMount(id=24, dictionary="DICT_4X4_50", marker_length=0.032, header=marker_frame,
                      pose=Pose.from_xyz_rpy(0.035, 0.014, 0.006, 0.4, -0.24, 0.23)),
    )
    axes = config.joints.names
    return _TurnDescription(description.joint_limits().select(axes), camera_pose, intrinsics, markers,
                            {joint: TURN_RAD for joint in axes}), config


def acceptance_plan():
    """Build the plan from public inputs in a fresh process."""
    from robot_skills.skills.home.turn_resolution import crank_probe_sequence

    description, config = _nominal_copy()
    return crank_probe_sequence(description, config, CAMERA), description


def test_turn_probe_is_pure_and_has_only_settled_captures_in_the_unknown_frame():
    from robot_msgs.control import Capture, Condition, Elapsed, HwCommandSequence, JointCommandSequence, check, run_hw_sequence
    from robot_msgs.control.primitives import Command
    from robot_skills.skills.home import turn_resolution

    source = Path(turn_resolution.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        imported = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        assert all(name.split(".")[0] != "robot_msgs" for name in imported)

    plan, description = acceptance_plan()
    repeat, _ = acceptance_plan()
    assert isinstance(plan, HwCommandSequence)
    assert json.dumps(plan.to_dict()).encode() == json.dumps(repeat.to_dict()).encode()
    assert check(plan, description) == []
    assert list(plan.devices.values()).count("joints") == 1 and plan.devices.get(CAMERA) == "camera"
    captures = [index for index, step in enumerate(plan.steps) if isinstance(step.message, Capture)]
    assert len(captures) >= 2
    for index, step in enumerate(plan.steps):
        if isinstance(step.message, Capture):
            assert step.address == CAMERA and index > 0
            assert isinstance(plan.steps[index - 1].message, JointCommandSequence)
        else:
            assert isinstance(step.message, JointCommandSequence)
            for primitive in step.message.primitives:
                if isinstance(primitive, Command):
                    assert getattr(primitive.reduce, "define", None) is None, "turn identification cannot define a frame"
                    assert all(command.position is None and command.mode != "follow" for command in primitive.commands), (
                        "a turn probe must not drive to an absolute position before the frame is known"
                    )

    before_index = captures[0] - 1
    before = plan.steps[before_index]
    final = before.message.primitives[-1]
    assert isinstance(final, Condition)
    unsettled = before.message.replace(steps=(*before.message.primitives[:-1], final.replace(until=(Elapsed(duration=0.01),))))
    mutant = plan.replace(steps=(*plan.steps[:before_index], before.replace(message=unsettled), *plan.steps[before_index + 1:]))
    assert "capture_settle" in {kind for kind, _ in check(mutant, description)}
    refused = run_hw_sequence({}, mutant)
    assert refused.status == "aborted" and "settle" in refused.reason


def _hidden_world(description, seed):
    from robot_controllers.bench.fivebar import FIVEBAR_HOME_Q, FIVEBAR_JOINTS, MJCF_JOINTS
    from sim2real.hardware import FivebarWorld

    rng = np.random.default_rng(seed)
    names = description.limits.joint_names
    turns = {joint: int(rng.integers(-1, 2)) for joint in names}
    # Include a complementary pair so every axis tests both signs. The other
    # starts independently vary their nonzero and zero latches.
    first, second = rng.choice(names, 2, replace=False)
    turns[first], turns[second] = -1, 1
    if seed in SEEDS[:2]:
        turns = {joint: (-1 if (index + seed) % 2 else 1) for index, joint in enumerate(names)}
    start = np.asarray(FIVEBAR_HOME_Q) + np.deg2rad(rng.uniform(-1.8, 1.8, size=len(names)))
    offsets = {axis: -turns[joint] * description.rotor_turn_rad[joint]
               for joint, axis in zip(MJCF_JOINTS, FIVEBAR_JOINTS, strict=True)}
    world = FivebarWorld(start_q=dict(zip(FIVEBAR_JOINTS, start, strict=True)), encoder_offset=offsets, seed=seed)
    return world, turns


def _run_hidden(plan, description, seed):
    from robot_msgs.control import run_hw_sequence
    from robot_msgs.fiducial import FiducialArray
    from sim2real.hardware.camera_twin import CameraWorld

    world, hidden_turns = _hidden_world(description, seed)
    truths = []
    with open_twin("fivebar", world) as arm:
        def expose():
            truths.append(arm.read().truth)
            return arm.backend.tool_pose()

        camera_world = CameraWorld(description.camera_pose, description.intrinsics, description.fiducials,
                                   tool_pose=expose, clock_s=lambda: arm.read().header.stamp,
                                   pixel_noise_px=0.10, seed=seed)
        with open_twin("camera", camera_world) as camera:
            arm_address = next(address for address, kind in plan.devices.items() if kind == "joints")
            recording = run_hw_sequence({arm_address: arm, CAMERA: camera}, plan)
    assert recording.status == "done", recording.reason
    frames = tuple(recording.captures.values())
    assert len(frames) == len(truths) >= 2
    probe_positions, residuals = [], []
    for capture, truth in zip(frames, truths, strict=True):
        assert isinstance(capture.frame, FiducialArray)
        assert {tag.id for tag in capture.frame.detections} == {marker.id for marker in description.fiducials}
        assert capture.stamp == truth.header.stamp == capture.joint_state.header.stamp
        assert capture.settle_residual is not None
        observed = dict(zip(capture.joint_state.name, capture.joint_state.position, strict=True))
        for joint in truth.name:
            residuals.append(observed[joint] + hidden_turns[joint] * description.rotor_turn_rad[joint] - truth.of(joint))
        probe_positions.append(truth.of(PROBE_JOINT))
    excursion = math.degrees(max(probe_positions) - min(probe_positions))
    residual = math.degrees(max(map(abs, residuals)))
    print(f"seed {seed}: physical probe {excursion:.4f}°, encoder latch residual {residual:.6f}°")
    assert 0.25 <= excursion <= 5.0, "the settled images must span a bounded physical crank probe"
    assert residual <= 0.01
    # WHY strip truth from runs. These are all real-equivalent inputs to the fit.
    sensor_runs = tuple(replace(run, states=[state.replace(truth=None) for state in run.states]) for run in recording.runs)
    return replace(recording, runs=sensor_runs), hidden_turns


@TWIN
def test_recovers_every_joint_turn_on_ten_hidden_fivebar_starts():
    from robot_models.results import TurnResolution
    from robot_skills.skills.home.turn_resolution import identify_turns

    plan, description = acceptance_plan()
    truth_by_joint = {name: set() for name in description.limits.joint_names}
    maximum = 0
    for seed in SEEDS:
        recording, hidden = _run_hidden(plan, description, seed)
        verdict = identify_turns(description, recording)
        assert isinstance(verdict, TurnResolution) and verdict.ok, verdict
        assert not verdict.ambiguous and set(verdict.turns) == set(hidden)
        errors = {joint: verdict.turns[joint] - expected for joint, expected in hidden.items()}
        print(f"seed {seed}: signed turn errors {errors}")
        maximum = max(maximum, *map(abs, errors.values()))
        for joint, expected in hidden.items():
            truth_by_joint[joint].add(expected)
    assert all({-1, 1} <= seeded for seeded in truth_by_joint.values()), truth_by_joint
    assert maximum == 0, f"worst whole-turn error is {maximum * math.degrees(TURN_RAD):.1f}°"


@TWIN
def test_missing_camera_agreement_leaves_distinct_turn_candidates_ambiguous():
    from robot_models.results import TurnResolution
    from robot_skills.skills.home.turn_resolution import identify_turns

    plan, description = acceptance_plan()
    recording, hidden = _run_hidden(plan, description, SEEDS[0])
    first = next(iter(recording.captures.values())).joint_state
    wrist = first.name.index(WRIST_JOINT)
    corrected = np.array([angle + hidden[joint] * TURN_RAD for joint, angle in zip(first.name, first.position, strict=True)])
    alternative = corrected.copy()
    rival_turn = 0 if hidden[WRIST_JOINT] else 1
    alternative[wrist] += (rival_turn - hidden[WRIST_JOINT]) * TURN_RAD
    limits = description.joint_limits().select(first.name)
    for positions in (corrected, alternative):
        assert np.all(limits.min_position <= positions) and np.all(positions <= limits.max_position)
    nominal = description.tool_pose(first.replace(position=corrected))
    rival = description.tool_pose(first.replace(position=alternative))
    assert nominal != rival, "at least two physical wrist candidates are possible"

    # WHY remove only marker evidence. The same measured positions, times, and
    # settle witnesses must not be enough to tie-break the two candidates.
    blind = replace(recording, captures={tag: replace(capture, frame=capture.frame.replace(detections=()))
                                          for tag, capture in recording.captures.items()})
    verdict = identify_turns(description, blind)
    print(f"camera removed: {verdict.detail}, ambiguous {verdict.ambiguous}")
    assert isinstance(verdict, TurnResolution) and not verdict.ok
    assert WRIST_JOINT in verdict.ambiguous and WRIST_JOINT not in verdict.turns
