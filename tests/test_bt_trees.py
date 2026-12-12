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
from robot_behaviour_tree.engine import TreeBuilder  # noqa: E402
from robot_behaviour_tree.models import stale_files  # noqa: E402
from robot_behaviour_tree.repo import Repo, leaf_files, tree_files  # noqa: E402
from robot_behaviour_tree.run import BehaviorTree  # noqa: E402
from robot_msgs.behavior import BTState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TREES = ROOT / "src" / "robot_skills"
# The pick trees (2026-12-02): seven subtrees that are skills, and the three loops over them (tasks).
PICK_SUBTREES = ("GetGrasp", "PlanGraspMotion", "ExecuteGraspMotion", "GoToReady", "WindDown", "RefreshProposals",
                 "PrepareProposals",
                 # the controller commands other trees made, extracted for the two-loop split (TWO_LOOPS.md 1.1)
                 "SubmitMotion", "TurnBack", "CancelQueuedPick", "SettleHand",
                 # R20's recovery, ticked by the loops' loop body (Zach, 2026-12-02; TWO_LOOPS.md 4.4)
                 "Recover")
#: The subtrees the control loop ticks (ruling R18, TWO_LOOPS.md 1.1): every call site of one in the pick trees carries
#: `_thread="control"`; ControlTree's Commands row gives them the reactive profile there.
CONTROL_SUBTREES = ("ExecuteGraspMotion", "SubmitMotion", "TurnBack", "CancelQueuedPick", "SettleHand")
#: The call-site attributes that give a subtree its address (robot_bt.lk.address.ATTRIBUTES; ruling R18: "These three
#: underscore attributes are allowed in the pick trees beside `_profile`").
ADDRESS_ATTRIBUTES = ("_computer", "_process", "_thread")
PICK_LOOPS = ("PickLoopSequential", "PickLoopContingent", "PickLoopConcurrent")
PICK_TREES = (*PICK_SUBTREES, *PICK_LOOPS)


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
        if path.stem in PICK_TREES:
            # WHY not these (Zach, 2026-12-02, pick stack redo: "all data moves through ports; subtrees are scoped"):
            # the pick trees connect every port at the call site; their rule is test_the_pick_trees_are_scoped below
            continue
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
    assert stale_files(Repo.load(TREES)) == [], "run: python3 -m robot_behaviour_tree models --repo src/robot_skills --write"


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
    from robot_behaviour_tree.function_leaf import collect, register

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


# ---- the pick trees (pick stack redo, design build step 3, 2026-12-02) ---------------------------------------------------
# Rules the ten files keep so that robot_bt's engine and stock BehaviorTree.CPP run them the same way (Zach,
# 2026-12-02: "we need to have a python and a cpp behaviour tree controller ... the input data is the same").
# Each test names the ruling it holds the files to.


def _pick_tree(tree_id):
    folder = "tasks" if tree_id in PICK_LOOPS else "skills"
    path = TREES / folder / "trees" / f"{tree_id}.xml"
    root = ET.parse(path).getroot()
    return path, root, root.find("BehaviorTree")[0]


def _is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def test_the_pick_trees_are_in_their_layers_and_build_over_the_real_leaves():
    repo = Repo.load(TREES)
    for tree_id in PICK_TREES:
        layer = "tasks" if tree_id in PICK_LOOPS else "skills"
        assert repo.subtrees[tree_id].file == f"{layer}/trees/{tree_id}.xml"
        TreeBuilder(repo).build(tree_id)  # a port the XML and a leaf disagree on, one type per key, the profile
    for tree_id in PICK_SUBTREES:
        assert repo.subtrees[tree_id].ports, f"{tree_id} declares its interface in its own file"
    for tree_id in PICK_LOOPS:
        assert not repo.subtrees[tree_id].ports, f"{tree_id} is a root: it has no ports"


def test_the_pick_trees_are_scoped():
    """Every SubTree call connects its ports itself: no `_autoremap`, and every port its file declares is given."""
    repo = Repo.load(TREES)
    for tree_id in PICK_TREES:
        path, _, body = _pick_tree(tree_id)
        for sub in body.iter("SubTree"):
            assert sub.get("_autoremap") is None, f"{path.name}: SubTree {sub.get('ID')} is scoped"
            declared = repo.subtrees[sub.get("ID")].ports
            given = {name for name in sub.attrib if name not in ("ID", "name", *ADDRESS_ATTRIBUTES)}
            assert given <= set(declared), f"{path.name}: {sub.get('ID')} has no port {sorted(given - set(declared))}"
            missing = {name for name, port in declared.items() if port["direction"] != "input"} - given
            assert not missing, f"{path.name}: {sub.get('ID')} outputs {sorted(missing)} are not connected"


def test_the_pick_trees_stay_inside_what_both_engines_agree_on():
    """Rulings R1, R10 and R11: no Timeout, no RateController, no script attribute, the compact leaf form, every
    output port connected to a key, no numeric literal on a SubTree port, no key that starts with an underscore."""
    repo = Repo.load(TREES)
    for tree_id in PICK_TREES:
        path, root, body = _pick_tree(tree_id)
        for node in [body, *body.iter()]:
            where = f"{path.name}: <{node.tag} name={node.get('name')!r}>"
            assert node.tag not in ("Timeout", "RateController", "Action", "Condition", "Script"), where
            for name, value in node.attrib.items():
                if name.startswith("_") and node.tag == "SubTree" and name in ADDRESS_ATTRIBUTES:
                    # ruling R18 (Zach, 2026-12-02): a call site may carry an address; the pick trees put one only
                    # on the control loop's subtrees, and it names that thread
                    assert (node.get("ID"), name, value) in {(sub, "_thread", "control") for sub in CONTROL_SUBTREES}, where
                elif name.startswith("_"):
                    assert (tree_id, name, value, node) == ("ExecuteGraspMotion", "_profile", "reactive", body), where
                if value.startswith("{"):
                    assert value.endswith("}") and not value[1:].startswith("_") and value != "{=}", f"{where} {name}={value}"
            if node.tag == "SubTree":
                literals = {name: value for name, value in node.attrib.items()
                            if name not in ("ID", "name") and not value.startswith("{")}
                assert not {name for name, value in literals.items() if _is_number(value)}, (
                    f"{where}: a numeric literal on a SubTree port is a number in BehaviorTree.CPP and text here")
            leaf = repo.leaves.get(node.tag)
            if leaf is not None:
                assert set(node.attrib) - {"name"} <= set(leaf.ports), f"{where}: not a port of {leaf.id}"
                for name, port in leaf.ports.items():
                    if port.get("direction") in ("output", "inout"):
                        value = node.get(name, "")
                        assert value.startswith("{") and value.endswith("}"), f"{where}: output {name} is not connected"
        for model in root.iter("TreeNodesModel"):
            for entry in model.findall("SubTree"):
                for port in entry:
                    assert not _is_number(port.get("default", "x")), (
                        f"{path.name}: SubTree {entry.get('ID')} port {port.get('name')} has a numeric default")


def test_every_leaf_output_reaches_a_key_on_stock_behaviortree_cpp():
    """robot_bt cpp/CONFORMANCE.md D6 / H1: stock BehaviorTree.CPP writes an output port only where the XML connects it
    or the leaf's default is a blackboard pointer ("{=}" or "{key}"); robot_bt's engine writes the port's own name anyway.
    WHY in every tree (2026-12-08): TuneOnTrajectories' `pid_tuned` and ProposeFromLogs' `pid_proposal` had neither, so
    on the stock engine the bench wrote nothing to the board ("kept as found, nothing written: ") and the tune-gains
    acceptance tests went red while robot_bt's engine stayed green."""
    repo = Repo.load(TREES)
    unwritten = []
    for path in tree_files(TREES):
        for body in ET.parse(path).getroot().iter("BehaviorTree"):
            for node in body.iter():
                leaf = repo.leaves.get(node.tag)
                if leaf is None:
                    continue
                for name, port in leaf.ports.items():
                    default = str(port.get("default") or "")
                    if (port.get("direction") in ("output", "inout") and name not in node.attrib
                            and not (default.startswith("{") and default.endswith("}"))):
                        unwritten.append(f"{path.name}: <{node.tag} name={node.get('name')!r}> {name}")
    assert unwritten == [], "declare the port's default \"{=}\" or connect it in the XML"


def test_monitors_are_reactive_guards_never_children_of_a_parallel():
    """Ruling R9: a Parallel never ticks a completed child again, so a condition beside an action there is asked once."""
    repo = Repo.load(TREES)

    def is_condition(node):
        if node.tag == "Inverter":
            return is_condition(node[0])
        return node.tag in repo.leaves and repo.leaves[node.tag].kind == "condition"

    parallels = 0
    for tree_id in PICK_TREES:
        path, _, body = _pick_tree(tree_id)
        for parallel in [node for node in [body, *body.iter()] if node.tag == "Parallel"]:
            parallels += 1
            for child in parallel:
                assert not is_condition(child), f"{path.name}: a condition is a child of Parallel {parallel.get('name')}"
    assert parallels == 3  # the look-ahead beside the pick, the three keep-fresh loops, the turn-back plan
    _, _, table = _pick_tree("ExecuteGraspMotion")
    assert not list(table.iter("Parallel")), "the reaction table's rows are re-checked every tick"


def test_the_reaction_table_is_in_the_reactive_profile_and_its_callers_wait_outside_it():
    """Decision D16 and ruling R13: ExecuteGraspMotion answers SUCCESS or FAILURE every tick; "still moving" is the
    node behind it in a ReactiveSequence, at every call site."""
    _, _, table = _pick_tree("ExecuteGraspMotion")
    assert table.tag == "ReactiveSequence" and table.get("_profile") == "reactive"
    allowed = {"ReactiveSequence", "ReactiveFallback", "Inverter", "ForceSuccess", "ForceFailure", "UnsetBlackboard"}
    repo = Repo.load(TREES)
    for node in table.iter():
        leaf = repo.leaves.get(node.tag)
        if leaf is None:
            assert node.tag in allowed, node.tag
        else:
            assert leaf.kind == "condition" or leaf.module.REACTIVE is True, leaf.id
    calls = 0
    for tree_id in PICK_TREES:
        path, _, body = _pick_tree(tree_id)
        for parent in [body, *body.iter()]:
            children = list(parent)
            for index, child in enumerate(children):
                if child.tag == "SubTree" and child.get("ID") == "ExecuteGraspMotion":
                    calls += 1
                    assert parent.tag == "ReactiveSequence" and index == 0, f"{path.name}: the table is the guard"
                    assert [node.tag for node in children[1:]] == ["StillMoving"], path.name
    assert calls == 5  # the three loops, and the wind-down's two (turn back, finish the pick)


def test_clearing_is_the_stock_node_on_an_entry_the_tree_owns():
    """Ruling R5: a value is cleared with UnsetBlackboard, which removes an entry of the tree's OWN blackboard only.
    So no pick tree unsets one of its own ports (that is the caller's entry and would stay)."""
    repo = Repo.load(TREES)
    unsets = 0
    for tree_id in PICK_TREES:
        path, _, body = _pick_tree(tree_id)
        ports = repo.subtrees[tree_id].ports
        for node in [body, *body.iter()]:
            if node.tag == "UnsetBlackboard":
                unsets += 1
                assert node.get("key") not in ports, f"{path.name}: {node.get('key')} is the caller's entry"
            if node.tag == "SetBlackboard":
                assert node.get("value", "").startswith("{"), f"{path.name}: SetBlackboard copies an entry here"
    assert unsets >= 12
    assert "TakeValue" not in repo.leaves


def test_the_camera_source_gives_its_two_numbers_the_same_value_wherever_it_uses_them():
    """A photo is used, and its detection kept going, while it is younger than ONE age; a request is awaited, or
    triggered again, at ONE age (else a tag would be awaited twice or never)."""
    _, _, prepare = _pick_tree("PrepareProposals")
    _, _, refresh = _pick_tree("RefreshProposals")
    by_name = {node.get("name"): node for node in [*prepare.iter(), *refresh.iter()] if node.get("name")}
    assert by_name["PhotoWaiting"].get("max_age_s") == by_name["PhotoStillFresh"].get("max_age_s") == "10.0"
    (await_photo,) = prepare.iter("AwaitPhoto")
    assert by_name["RequestOnItsWay"].get("max_age_s") == await_photo.get("max_wait_s") == "1.5"


def test_the_new_files_do_not_say_slot():
    """Ruling R8: the wiring table is name -> implementation; a leaf names the parts it uses."""
    for tree_id in PICK_TREES:
        path, _, _ = _pick_tree(tree_id)
        assert "slot" not in path.read_text().lower(), path.name
