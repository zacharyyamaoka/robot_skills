"""Device-free T3 tree acceptance for stopping a warm-up speed ladder.

Run with the stock runtime in robot_skills/tests/twins.py. A fake driver owns
its hidden speed limit independently from the pure rung builder.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from robot_behaviour_tree.repo import Repo
from robot_behaviour_tree.run import BehaviorTree
from robot_models.results import TrackingReport
from robot_msgs.behavior import BTState
from robot_msgs.control import JointCommandSequence
from robot_msgs.control.primitives import Delay
from robot_msgs.robot import RobotConfig, RobotCopy
from robot_msgs.trajectory import JointTrajectory

REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"  # skills/ tasks/ missions/


@pytest.mark.parametrize("hidden_limit", [0.7, 1.1], ids=["middle-rung-stops", "all-rungs-clear"])
def test_tree_reports_highest_good_speed_and_does_not_attempt_later_rungs(monkeypatch, hidden_limit):
    from robot_skills.skills.verify import speed_ladder

    description = object()
    config = RobotConfig(name="synthetic arm copy")
    tape = JointTrajectory(joint_names=("elbow",), t=[0.0, 0.5], positions=[[0.0], [0.22]])
    speeds = [0.4, 0.6, 0.8, 1.0]
    attempted = []

    def plans(rd, cfg, proposed_tape, requested):
        assert rd is description and cfg == config
        assert proposed_tape == tape or proposed_tape == tape.to_dict()
        return tuple(JointCommandSequence(name=f"rung {speed}", steps=(Delay(0.02),)) for speed in requested)

    def run(sequence):
        speed = float(sequence.name.split()[1])
        attempted.append(speed)
        if speed > hidden_limit:
            return SimpleNamespace(status="aborted", speed=speed, reason="tracking error")
        return SimpleNamespace(status="done", speed=speed, reason="finished")

    def identify(rd, recording):
        assert rd is description
        return TrackingReport(ok=recording.status == "done", detail=recording.reason, speed_scale=recording.speed)

    monkeypatch.setattr(speed_ladder, "speed_ladder_sequences", plans)
    monkeypatch.setattr(speed_ladder, "identify_rung", identify)
    robot = SimpleNamespace(robot_copy=RobotCopy(description, config, None), run=run)
    tree = BehaviorTree(Repo.load(REPO), "SpeedLadder", robot=robot)
    tree.set_state(BTState(tree_id="SpeedLadder", blackboard={"tape": tape.to_dict(), "speeds": speeds}))
    done = tree.run_until_done()
    good = [speed for speed in speeds if speed <= hidden_limit]
    expected = speeds[:len(good) + 1]
    assert attempted == expected
    assert done.blackboard["last_good_speed"] == max(good)
