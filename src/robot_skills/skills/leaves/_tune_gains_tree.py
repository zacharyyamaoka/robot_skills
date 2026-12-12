"""Tick one of this repo's trees to completion on a robot: what `robot_skills.skills.tune_gains.run_tune_gains` calls. Not a leaf:
the loader skips `_*` files.

    state, result = run(robot, blackboard, "TuneGains", previous=state)

WHY here: robot_bt is the tree engine, and inside skills/ only a skill's BT face (skills/leaves/) may import it (tests/test_layers.py),
so importing the skill package never needs a tree engine; this module is imported only when a run is asked for.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # src/robot_skills: the folder robot_bt loads (skills/, tasks/, missions/)


def run(robot, blackboard, tree_id, previous=None):
    """(the new BTState, "SUCCESS" | "FAILURE"): `tree_id` ticked to done from `blackboard`, on `robot`'s clock."""
    from robot_behaviour_tree.repo import Repo
    from robot_behaviour_tree.run import BehaviorTree
    from robot_msgs.behavior import BTState

    tree = BehaviorTree(Repo.load(REPO), tree_id, robot=robot)
    tick = int(getattr(previous, "tick", 0) or 0)
    clock_s = float(getattr(previous, "clock_s", 0.0) or 0.0)
    tree.set_state(BTState(tree_id=tree_id, blackboard=blackboard, tick=tick, clock_s=clock_s))
    state = tree.run_until_done()
    return state, tree.result
