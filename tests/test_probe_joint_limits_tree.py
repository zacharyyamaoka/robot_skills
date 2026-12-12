"""Device-free C12 tree acceptance for escalating only while a rung passes.

Run with robot_skills/tests/twins.py's environment. The fake driver records the
requested rungs and supplies a named trip independently of the skill planner.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from robot_behaviour_tree.repo import Repo
from robot_behaviour_tree.run import BehaviorTree
from robot_models.results import JointLimitsReport
from robot_msgs.behavior import BTState
from robot_msgs.control import JointCommandSequence
from robot_msgs.control.primitives import Delay
from robot_msgs.robot import RobotConfig, RobotCopy

REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"  # skills/ tasks/ missions/


@pytest.mark.parametrize("trip_rung", [None, 2], ids=["all-rungs-clear", "middle-rung-trips"])
def test_probe_stops_escalating_on_first_tripped_rung(monkeypatch, trip_rung):
    from robot_skills.skills.system_id import limit_probe

    nominal = object()
    config = RobotConfig(name="synthetic arm copy")
    rungs = [1, 2, 3]
    requested = []
    recordings = []

    def plan(description, actual_config, joint, rung):
        assert description is nominal and actual_config == config and joint == "elbow"
        assert rung in rungs
        requested.append(rung)
        return JointCommandSequence(name=f"measure rung {rung}", steps=(Delay(0.01),))

    def run(sequence):
        rung = requested[-1]
        assert sequence.name == f"measure rung {rung}"
        measured = SimpleNamespace(status="aborted" if rung == trip_rung else "done", rung=rung,
                                   reason="speed limit" if rung == trip_rung else "finished")
        recordings.append(measured)
        return measured

    def identify(description, runs):
        assert description is nominal
        latest = runs[-1] if isinstance(runs, (tuple, list)) else runs
        return JointLimitsReport(ok=latest.status == "done", detail=latest.reason)

    monkeypatch.setattr(limit_probe, "limit_probe_sequence", plan)
    monkeypatch.setattr(limit_probe, "identify_limits", identify)
    robot = SimpleNamespace(robot_copy=RobotCopy(nominal, config, None), run=run)
    tree = BehaviorTree(Repo.load(REPO), "ProbeJointLimits", robot=robot)
    tree.set_state(BTState(tree_id="ProbeJointLimits", blackboard={"joint": "elbow", "rungs": rungs}))
    tree.run_until_done()
    expected = rungs if trip_rung is None else rungs[:rungs.index(trip_rung) + 1]
    assert requested == expected
    assert [recording.rung for recording in recordings] == expected
