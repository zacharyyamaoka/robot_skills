"""robot_skills' behaviour trees: one leaf per file, one tree per file, every tree builds, models in sync, twins agree.

The trees and leaves moved here from robot_bt on 2026-12-01 (reports/skills-tasks-missions-layout-2026-11-30.html):
skills/leaves + skills/trees (a skill's BT face, subtree skills), tasks/leaves + tasks/trees (state checks and flags,
PreflightCheck, Bringup...), tasks/acceptance/leaves + trees, missions/ (none yet). robot_bt loads the folder.
"""

import ast
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the trees (robot_skills[bt])")
from robot_bt.engine import TreeBuilder  # noqa: E402
from robot_bt.models import stale_files  # noqa: E402
from robot_bt.repo import Repo, leaf_files, tree_files  # noqa: E402
from robot_bt.run import BehaviorTree  # noqa: E402
from robot_msgs.behavior import BTState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TREES = ROOT / "src" / "robot_skills"


def test_one_leaf_per_file():
    assert leaf_files(TREES)
    for path in leaf_files(TREES):
        tree = ast.parse(path.read_text())
        assigned = [t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets
                    if isinstance(t, ast.Name)]
        assert assigned.count("ID") == 1 and assigned.count("KIND") == 1, path.name
        assert ast.get_docstring(tree), f"{path.name}: a leaf says what it does in its docstring"
        assert [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tick"] == ["tick"], path
        # WHY: a leaf file imports at most lazily, inside tick (the loader execs it; nothing heavy at load time)
        assert not [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))], f"{path.name}: lazy imports"


def test_one_tree_per_file_named_after_its_id():
    for path in tree_files(TREES):
        root = ET.parse(path).getroot()
        assert root.tag == "root" and root.get("BTCPP_format") == "4", path.name
        trees = root.findall("BehaviorTree")
        assert len(trees) == 1 and trees[0].get("ID") == path.stem, path.name
        for sub in trees[0].iter("SubTree"):
            assert sub.get("_autoremap") == "true", f"{path.name}: SubTree {sub.get('ID')} shares the blackboard"


def test_every_tree_builds_and_ids_are_unique():
    repo = Repo.load(TREES)
    assert len(repo.leaves) == len(leaf_files(TREES)) and len(repo.subtrees) == len(tree_files(TREES))
    assert set(repo.leaves).isdisjoint(repo.subtrees)
    for tree_id in repo.subtrees:
        TreeBuilder(repo).build(tree_id)  # every SubTree and leaf a tree names exists
    layers = {tree.file.split("/")[0] for tree in repo.subtrees.values()}
    assert {"skills", "tasks"} <= layers
    assert repo.subtrees["PreflightCheck"].file == "tasks/trees/PreflightCheck.xml"
    assert repo.subtrees["SpeedLadder"].file == "skills/trees/SpeedLadder.xml"
    assert repo.leaves["Home"].file == "skills/leaves/home.py" and repo.leaves["IsHomed"].file == "tasks/leaves/is_homed.py"


def test_tree_nodes_model_in_sync():
    assert stale_files(Repo.load(TREES)) == [], "run: python3 -m robot_bt models --repo src/robot_skills --write"


def _dry_run(repo, uses=(), **board):
    bt = BehaviorTree(repo, "PreflightCheck")
    bt.set_state(BTState(tree_id="PreflightCheck", blackboard={"uses": list(uses), **board}))
    state = bt.run_until_done(now_s=0.0)
    return bt.result, bt.ran, dict(state.blackboard)


@pytest.mark.parametrize("uses,board", [((), {}), (("camera",), {}), ((), {"collision_scene_id": "cell@r1"}),
                                        (("camera",), {"collision_scene_id": "cell@r1", "verified_collision_scene": "cell@r1",
                                                       "camera_calibration": "cal-7", "faulted": True})])
def test_function_leaf_twins_run_preflight_like_the_file_leaves(uses, board):
    """examples/function_leaves.py: each moved leaf as a function; swapped in, PreflightCheck's dry run is unchanged."""
    from robot_bt.function_leaf import collect, register

    spec = importlib.util.spec_from_file_location("robot_skills_function_leaves", ROOT / "examples" / "function_leaves.py")
    twins = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(twins)
    items = collect(twins)
    repo = Repo.load(TREES)
    assert {item.ID for item in items} <= set(repo.leaves)
    swapped = register(Repo.load(TREES), *items, replace=True)
    assert _dry_run(swapped, uses, **board) == _dry_run(repo, uses, **board)
    result, ran, _ = _dry_run(repo, uses, **board)
    assert result == "SUCCESS" and "Calibrate" in ran and "Home" in ran
    assert ("CalibrateCamera" in ran) is (bool(uses) and "camera_calibration" not in board)
    assert ("RecoverToReady" in ran) is bool(board.get("faulted"))
