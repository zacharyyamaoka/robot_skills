"""Device-free C4 tree acceptance for the next mass-identification round.

Run with the runtime in robot_skills/tests/twins.py. A fake driver and typed
mass results isolate the decision about requesting more evidence from the fit.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from robot_behaviour_tree.repo import Repo
from robot_behaviour_tree.run import BehaviorTree
from robot_models.results import MassParameters
from robot_msgs.behavior import BTState
from robot_msgs.control import JointCommandSequence
from robot_msgs.control.primitives import Delay
from robot_msgs.robot import RobotConfig, RobotCopy

REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"  # skills/ tasks/ missions/


@pytest.mark.parametrize("partial", [False, True], ids=["all-observed", "one-link-missing"])
def test_mass_tree_requests_another_round_only_when_the_fit_is_incomplete(monkeypatch, partial):
    from robot_skills.skills.system_id import mass_id

    nominal = object()
    config = RobotConfig(name="synthetic arm copy")
    initial_poses = [[0.1, -0.3], [0.2, -0.5], [0.7, 0.1]]
    rounds = []
    first = MassParameters(ok=True, masses_kg={"upper": 0.83} if partial else {"upper": 0.83, "wrist": 0.29},
                           missing=("wrist",) if partial else ())
    complete = MassParameters(ok=True, masses_kg={"upper": 0.83, "wrist": 0.29})

    def plan(description, actual_config, poses):
        assert description is nominal and actual_config == config
        assert poses, "each round must request physical measurements"
        return JointCommandSequence(name="mass sample", steps=(Delay(0.01),))

    def run(sequence):
        assert sequence.name == "mass sample"
        measured = SimpleNamespace(status="done")
        rounds.append(measured)
        assert len(rounds) <= 2, "complete mass estimates end the outer loop"
        return measured

    def identify(description, runs):
        assert description is nominal
        latest = runs[-1] if isinstance(runs, (tuple, list)) else runs
        assert latest is rounds[-1]
        return first if len(rounds) == 1 else complete

    monkeypatch.setattr(mass_id, "mass_id_sequence", plan)
    monkeypatch.setattr(mass_id, "identify_masses", identify)
    robot = SimpleNamespace(robot_copy=RobotCopy(nominal, config, None), run=run)
    tree = BehaviorTree(Repo.load(REPO), "IdentifyMasses", robot=robot)
    tree.set_state(BTState(tree_id="IdentifyMasses", blackboard={"poses": initial_poses}))
    done = tree.run_until_done()
    assert tree.result == "SUCCESS"
    assert len(rounds) == 1 + partial
    estimate = MassParameters.from_dict(done.blackboard["mass_parameters"])
    assert estimate.ok and not estimate.missing
    assert dict(estimate.masses_kg) == {"upper": 0.83, "wrist": 0.29}
