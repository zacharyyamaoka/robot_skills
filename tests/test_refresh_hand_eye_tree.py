"""Device-free C2 composition cases for the stock RefreshHandEye subtree.

Use the runtime documented in robot_skills tests/twins.py with both C2 lane
source directories on PYTHONPATH. The driver returns an in-memory recording.
The synthetic identifier results isolate the tree's score and age decisions.
"""

from pathlib import Path

import pytest

from robot_behaviour_tree.repo import Repo
from robot_behaviour_tree.run import BehaviorTree
from robot_models.results import CameraPose
from robot_msgs import from_dict
from robot_msgs.behavior import BTState
from robot_msgs.control import Capture, HwCommandSequence, HwStep, Recording
from robot_msgs.geometry import Pose, PoseStamped
from robot_msgs.robot import RobotConfig, RobotCopy
from robot_msgs.std import Header
from robot_skills.skills.calibrate import hand_eye


REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"  # skills/ tasks/ missions/
NOW_S = 100_000.0
DAY_S = 24 * 60 * 60


def _pose(x_m, age_s):
    return PoseStamped(
        pose=Pose.from_xyz_rpy(x_m, 0.1, 0.4, 0.0, 0.0, 0.0),
        header=Header(stamp=NOW_S - age_s, frame_id="base_link"),
    )


def _run_refresh(monkeypatch, prior, candidate):
    captured = Recording()
    calls = []
    robot_copy = RobotCopy("nominal arm", RobotConfig(name="test arm"), None)

    class Driver:
        def clock_s(self):
            return NOW_S

        def run(self, plan):
            calls.append(("run", plan.name))
            return captured

    driver = Driver()
    driver.robot_copy = robot_copy

    def plan(description, config, camera):
        assert description == robot_copy.description and config == robot_copy.config
        return HwCommandSequence(
            {camera: "camera"}, (HwStep(camera, Capture("refresh sample")),), name="refresh"
        )

    def identify(description, recording):
        assert description == robot_copy.description and recording is captured
        calls.append(("score", candidate.held_out_rms_px))
        return candidate

    monkeypatch.setattr(hand_eye, "hand_eye_sequence", plan)
    monkeypatch.setattr(hand_eye, "identify_hand_eye", identify)
    tree = BehaviorTree(Repo.load(REPO), "RefreshHandEye", robot=driver)
    tree.set_state(BTState(
        tree_id="RefreshHandEye",
        blackboard={"camera": "camera", "camera_pose": prior.to_dict()},
        clock_s=NOW_S,
    ))
    state = tree.run_until_done()
    saved = state.blackboard.get("camera_pose")
    saved = None if saved is None else from_dict(saved)
    return tree.result, saved.pose if isinstance(saved, CameraPose) else saved, calls


@pytest.mark.parametrize("passes_score", [True, False], ids=["passes", "fails"])
def test_held_out_score_controls_promotion(monkeypatch, passes_score):
    prior = _pose(0.27, 3600.0)
    candidate = CameraPose(
        ok=passes_score, pose=_pose(0.31, 15.0),
        held_out_rms_px=0.13 if passes_score else 2.5,
    )
    status, saved, calls = _run_refresh(monkeypatch, prior, candidate)
    assert calls and calls[0] == ("run", "refresh")
    assert ("score", candidate.held_out_rms_px) in calls
    assert saved == (candidate.pose if passes_score else prior)
    if passes_score:
        assert status == "SUCCESS"


def test_pose_older_than_a_day_cannot_be_promoted(monkeypatch):
    prior = _pose(0.27, DAY_S + 60.0)
    candidate = CameraPose(ok=True, pose=_pose(0.31, DAY_S + 1.0), held_out_rms_px=0.13)
    status, saved, _ = _run_refresh(monkeypatch, prior, candidate)
    assert status == "FAILURE"
    assert saved != candidate.pose
