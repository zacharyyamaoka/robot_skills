"""The split of the one tree description into two loops (tasks/two_loops.py), checked on the real files.

WHY (Zach, 2026-12-02, ruling R18: "we do have like this very small behavior tree that we are running within the
control loop. And so it kind of looks like one continuous behavior tree if you expand it all ... But actually ... the
higher level behavior trees are ticking at a slower rate"; contract TWO_LOOPS.md 1-2): the tree files stay ONE
description. Five subtrees carry `_thread="control"` at their call sites; thread `control` ticks them under
`tasks/two_loops/ControlTree.xml`, thread `planning` ticks the pick tree with each of those five bodies swapped at load
for one hand-down leaf. ControlTree lives beside the hand-down bodies, outside every `trees/` folder (dispatcher ruling
C3, STAGE_1_SPLIT addendum 2026-12-02 14:00), so the repo's tree-file rules never apply to it; its own rules are here.

Pinned here, each with a planted case that must be refused:
- S1 `planning_repo` swaps exactly the five bodies and changes no call site;
- S2 each committed hand-down body has the ports of its subtree's model;
- S2b a port added to one subtree's model makes `check` fail on ControlTree's row and on the hand-down body;
- S3 `check` refuses a tree that writes {outcome} on both threads and a planning leaf that uses the controller, and
  passes the three roots; every rule of TWO_LOOPS 2.4 has its own planted case (a part only thread control reaches,
  each key the planning period writes from up, a hand-down leaf out of its subtree's port order, ...);
- S4 ControlTree loads in both tree controllers and its reactive profile refuses an async leaf in the Commands row;
  it is loaded by tasks/two_loops.py from its own home, holds only stock nodes, leaves and the five subtrees, and its
  model is in sync;
- S5 robot_bt.lk's `subtree_placement` reads the five back on `control` and the root on `planning`, and "same thread"
  when everything is on `control`;
- the data file `tasks/two_loops.json` (what the wiring view draws the hand-off from) is what the code generates.
"""

from __future__ import annotations

import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads the trees (robot_skills[bt])")
from robot_behaviour_tree.engine import TreeBuilder  # noqa: E402
from robot_behaviour_tree.repo import Repo  # noqa: E402
from robot_behaviour_tree.swap import TreeRefused  # noqa: E402
from robot_skills.pick_loop.bt_handoff import ADDRESSED, CONTROL_PORTS, down_key  # noqa: E402
from robot_skills.tasks import two_loops  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "robot_skills"
ROOTS = ("PickLoopSequential", "PickLoopContingent", "PickLoopConcurrent")
HANDDOWN = PACKAGE / "tasks" / "two_loops" / "handdown"
CPP_BUILD = Path("/archive/datasets/build/robot_bt_cpp")
CONTROL_TREE_FILE = PACKAGE / "tasks" / "two_loops" / "ControlTree.xml"
EXTRACTED = ("SubmitMotion", "TurnBack", "CancelQueuedPick", "SettleHand")


def repo() -> Repo:
    return Repo.load(PACKAGE)


def copy_package(tmp_path: Path) -> Path:
    """The pick leaves, trees and hand-down bodies, copied so a test may plant a change."""
    target = tmp_path / "robot_skills"
    for part in ("skills/leaves", "skills/trees", "tasks/trees", "tasks/two_loops"):
        shutil.copytree(PACKAGE / part, target / part, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def call_sites(subtree_repo: Repo, tree_id: str) -> list[tuple[str, str, dict]]:
    """(the tree whose file holds it, the SubTree ID, its attributes) for every call site the tree reaches."""
    found, seen = [], set()

    def walk(tree: str) -> None:
        if tree in seen:
            return
        seen.add(tree)
        for node in subtree_repo.subtrees[tree].element.iter("SubTree"):
            found.append((tree, node.get("ID"), dict(node.attrib)))
            walk(node.get("ID"))

    walk(tree_id)
    return found


# ------------------------------------------------------------------------------------------------ S1, S2


@pytest.mark.parametrize("root_id", ROOTS)
def test_s1_planning_repo_swaps_exactly_the_five_bodies_and_no_call_site(root_id):
    original = repo()
    planning = two_loops.planning_repo(original, root_id)
    swapped = {name for name in original.subtrees if planning.subtrees[name] is not original.subtrees[name]}
    reached = {name for _, name, _ in call_sites(original, root_id)}
    assert swapped == set(ADDRESSED) & reached and {"ExecuteGraspMotion", "SubmitMotion"} <= swapped
    assert set(planning.subtrees) == set(original.subtrees) and planning.leaves == original.leaves
    for name in swapped:
        body = planning.subtrees[name].element
        assert body.tag == f"HandDown{name}" and len(body) == 0, name
        assert planning.subtrees[name].file == f"tasks/two_loops/handdown/{name}.xml"
    # the call sites themselves are the description's, untouched: the same trees reach the same calls
    unswapped = [site for site in call_sites(original, root_id) if site[0] not in swapped]
    assert call_sites(planning, root_id) == unswapped
    for _, name, attrs in unswapped:
        if name in ADDRESSED:
            assert attrs.get("_thread") == "control", f"{name}'s call site says which thread ticks it"
    control = two_loops.control_repo(original)
    assert set(control.subtrees) == {*original.subtrees, "ControlTree"} and control.leaves == original.leaves
    assert all(control.subtrees[name] is original.subtrees[name] for name in original.subtrees)
    # nothing addressed elsewhere: a root that is itself on control swaps nothing
    everything_on_control = two_loops.planning_repo(original, root_id, address={root_id: {"thread": "control"}})
    assert all(everything_on_control.subtrees[name] is original.subtrees[name] for name in original.subtrees)


#: The planning-only ports a hand-down body adds after its subtree's model (ruling R24, dispatcher 2026-12-03:
#: ExecuteGraspMotion's body names the primary it handed down on {handed_down}, thread planning's only key).
BODY_PLANNING_PORTS = {"ExecuteGraspMotion": {"handed_down": "output"}}


def test_s2_each_hand_down_body_has_the_ports_of_its_subtree_s_model():
    """Every port of the subtree's model, one for one; then the body's planning-only ports (R24), and no other."""
    original = repo()
    assert sorted(path.stem for path in HANDDOWN.glob("*.xml")) == sorted(ADDRESSED)
    for name in ADDRESSED:
        model = original.subtrees[name].ports
        own = BODY_PLANNING_PORTS.get(name, {})
        body = two_loops.handdown_subtree(original, name)
        assert {port: spec["direction"] for port, spec in body.ports.items()} == {
            **{port: spec["direction"] for port, spec in model.items()}, **own}, name
        assert body.element.tag == f"HandDown{name}"
        assert dict(body.element.attrib) == {port: "{" + port + "}" for port in [*model, *own]}, f"{name}: every port 1:1"
        for port in own:  # unconnected at the call site: the caller's own entry, the root's blackboard
            assert body.ports[port].get("default") == "{" + port + "}", (name, port)


def plant_port(package: Path, subtree: str, port: str) -> None:
    """Add an input port to `subtree`'s declared interface (its own file's model) and to every call site of it in the
    trees the roots reach, as a developer adding a port would; ControlTree and the hand-down body are left stale."""
    model_file = package / "skills" / "trees" / f"{subtree}.xml"
    text = model_file.read_text()
    head = f'    <SubTree ID="{subtree}">\n'
    assert text.count(head) == 1
    model_file.write_text(text.replace(head, head + f'      <input_port name="{port}" type="">planted</input_port>\n'))
    for path in [*(package / "skills" / "trees").glob("*.xml"), *(package / "tasks" / "trees").glob("PickLoop*.xml")]:
        text = path.read_text()
        call = f'<SubTree ID="{subtree}" _thread="control"'
        if call in text:
            path.write_text(text.replace(call, f'{call} {port}="{{{port}}}"'))


def test_s2b_a_port_added_to_one_subtree_leaves_control_tree_and_its_hand_down_body_stale_and_check_says_so(tmp_path):
    """Critique 23's failing case: a port added at a call site with ControlTree not updated."""
    package = copy_package(tmp_path)
    two_loops.check(Repo.load(package), "PickLoopSequential", handdown=package / "tasks" / "two_loops" / "handdown")
    plant_port(package, "SubmitMotion", "speed_scale")
    with pytest.raises(two_loops.SplitRefused) as refused:
        two_loops.check(Repo.load(package), "PickLoopSequential", handdown=package / "tasks" / "two_loops" / "handdown")
    text = str(refused.value)
    assert "ControlTree" in text and down_key("SubmitMotion", "speed_scale") in text
    assert "hand-down body" in text and "SubmitMotion" in text and "speed_scale" in text


# ------------------------------------------------------------------------------------------------ S3


@pytest.mark.parametrize("root_id", ROOTS)
def test_s3_check_passes_each_root(root_id):
    two_loops.check(repo(), root_id)


def test_s3_check_refuses_a_key_written_on_both_threads(tmp_path):
    """{outcome} is ScoreAttempt's on the control thread; the planning period copies it up. A planning-side scorer
    would be a second writer."""
    package = copy_package(tmp_path)
    root_file = package / "tasks" / "trees" / "PickLoopSequential.xml"
    text = root_file.read_text()
    tally = '<Tally outcome="{outcome}" history="{history}" picks_done="{picks_done}"/>'
    assert text.count(tally) == 1
    root_file.write_text(text.replace(tally, '<ScoreAttempt plan="{plan}" point="lost" outcome="{outcome}" '
                                             'attempt="{attempt}"/>\n                ' + tally))
    with pytest.raises(two_loops.SplitRefused, match="outcome.*both threads"):
        two_loops.check(Repo.load(package), "PickLoopSequential", handdown=package / "tasks" / "two_loops" / "handdown")


def test_s3_check_counts_an_erase_as_a_write(tmp_path):
    """An UnsetBlackboard erases an entry, so it writes it: the planning tree erasing {outcome}, which ScoreAttempt
    writes on thread control and the up record carries, is a second writer (TWO_LOOPS 2.4, one writer per key)."""
    package = copy_package(tmp_path)
    root_file = package / "tasks" / "trees" / "PickLoopSequential.xml"
    text = root_file.read_text()
    tally = '<Tally outcome="{outcome}" history="{history}" picks_done="{picks_done}"/>'
    assert text.count(tally) == 1
    root_file.write_text(text.replace(tally, '<UnsetBlackboard key="outcome"/>\n                ' + tally))
    with pytest.raises(two_loops.SplitRefused, match="'outcome' is written on both threads.*UnsetBlackboard"):
        two_loops.check(Repo.load(package), "PickLoopSequential", handdown=package / "tasks" / "two_loops" / "handdown")


def test_s3_check_refuses_a_planning_leaf_that_uses_the_controller(tmp_path):
    package = copy_package(tmp_path)
    leaf = package / "skills" / "leaves" / "start_from_rest.py"
    leaf.write_text(leaf.read_text().replace("USES = ()", 'USES = ("jtc",)'))
    with pytest.raises(two_loops.SplitRefused, match="StartFromRest.*jtc"):
        two_loops.check(Repo.load(package), "PickLoopSequential", handdown=package / "tasks" / "two_loops" / "handdown")


def test_wind_down_raises_its_flag_by_copying_the_cell_s_true_never_a_literal():
    """Ruling C2 (STAGE_1_SPLIT addendum, 2026-12-02 14:00): {winding_down} is a bool (TWO_LOOPS 2.4), and a literal
    is text in robot_bt's engine and a converted value in BehaviorTree.CPP (robot_bt README), so WindDown's first node
    copies an entry the cell seeds with True, as {nothing_pending} / {no_contingencies} name entries the cell owns.
    Every root hands WindDown that entry and takes the flag back."""
    wind_down = repo().subtrees["WindDown"]
    first = wind_down.element[0]
    assert (first.tag, first.get("value"), first.get("output_key")) == ("SetBlackboard", "{always_true}", "winding_down")
    assert wind_down.ports["always_true"]["direction"] == "input" and wind_down.ports["always_true"]["type"] == "bool"
    for root_id in ROOTS:
        (call,) = [attrs for _, name, attrs in call_sites(repo(), root_id) if name == "WindDown"]
        assert (call.get("always_true"), call.get("winding_down")) == ("{always_true}", "{winding_down}"), root_id


def checked(package: Path, root_id: str = "PickLoopSequential", **options) -> None:
    """`two_loops.check` on a planted copy of the package: its hand-down bodies and its ControlTree."""
    two_loops.check(Repo.load(package), root_id, handdown=package / "tasks" / "two_loops" / "handdown",
                    control_tree=package / "tasks" / "two_loops" / "ControlTree.xml", **options)


def plant(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, f"{path.name}: {old!r}"
    path.write_text(text.replace(old, new))


TALLY = '<Tally outcome="{outcome}" history="{history}" picks_done="{picks_done}"/>'


@pytest.mark.parametrize("key", ["fault_point", "submission", "ExecuteGraspMotion_answer", "SubmitMotion_due"])
def test_s3_check_refuses_a_planning_leaf_that_reads_a_key_only_thread_control_has(tmp_path, key):
    """TWO_LOOPS 2.4: {fault_point}, {submission}, the rows' answers and due flags live on the control blackboard and
    are read across the cut by nobody (the up record carries what planning may read). A planning leaf reading one
    would read a key nothing on its thread writes."""
    package = copy_package(tmp_path)
    checked(package)  # the unplanted copy fits
    plant(package / "tasks" / "trees" / "PickLoopSequential.xml", TALLY,
          f'<ForceSuccess><IsTrue value="{{{key}}}"/></ForceSuccess>\n                ' + TALLY)
    with pytest.raises(two_loops.SplitRefused, match=f"IsTrue .*reads '{key}' on thread planning"):
        checked(package)


@pytest.mark.parametrize("part", ["jtc", "hw", "grasp_monitor"])
def test_s3_check_refuses_a_planning_leaf_that_uses_any_part_only_thread_control_reaches(tmp_path, part):
    """TWO_LOOPS 1.2 and 2.4: a planning-thread leaf whose USES names the controller, the plant or the grasp monitor
    is refused at build; those three are the control loop's alone (checker defect 5 of the stage-1 fix: only `jtc`
    had a planted case, so a check that forgot `hw` and `grasp_monitor` stayed green)."""
    package = copy_package(tmp_path)
    checked(package)  # the unplanted copy fits
    plant(package / "skills" / "leaves" / "start_from_rest.py", "USES = ()", f'USES = ("{part}",)')
    refused = rf"StartFromRest at .* runs on thread planning and uses \['{part}'\]"
    with pytest.raises(two_loops.SplitRefused, match=refused):
        checked(package)


#: What the planning period writes from ONE up record before every planning tick, as the contract lists it
#: (TWO_LOOPS 2.3), written out here so the check's own list cannot drift from it unseen.
CONTRACT_UP_KEYS = ("state", "grasp_status", "jtc", "executing", "outcome", "attempt", "writes_refused",
                    "stop_requested", "stop_reason", "recover_fault", "planning_lead_s")


def test_the_check_s_up_keys_are_the_contract_s():
    assert sorted(two_loops.UP_KEYS) == sorted(CONTRACT_UP_KEYS)


@pytest.mark.parametrize("key", CONTRACT_UP_KEYS)
def test_s3_check_refuses_a_planning_node_that_writes_a_key_the_planning_period_writes_from_up(tmp_path, key):
    """TWO_LOOPS 2.3 and 2.4: the planning period is the only writer of the up record's keys on thread planning, so
    a node of the planning tree that writes one is a second writer, also for the keys no control-side NODE writes
    (`writes_refused`, `planning_lead_s`, `recover_fault`: the periods' own; checker defect 5 of the stage-1 fix)."""
    package = copy_package(tmp_path)
    checked(package)
    plant(package / "tasks" / "trees" / "PickLoopSequential.xml", TALLY,
          f'<SetBlackboard value="{{always_true}}" output_key="{key}"/>\n                ' + TALLY)
    with pytest.raises(two_loops.SplitRefused, match=f"'{key}' is written on both threads"):
        checked(package)


def test_s3_check_refuses_a_hand_down_leaf_whose_ports_are_out_of_its_subtree_s_order(tmp_path):
    """TWO_LOOPS 2.1 and 2.4: a hand-down leaf has its subtree's ports one for one and in the model's order, as its
    generated body declares them (checker defect 5 of the stage-1 fix: the rule had no planted case)."""
    package = copy_package(tmp_path)
    checked(package)
    leaf = package / "skills" / "leaves" / "hand_down_turn_back.py"
    lines = leaf.read_text().splitlines(keepends=True)
    (motion,) = [line for line in lines if line.startswith('    "motion": ')]
    (jtc,) = [line for line in lines if line.startswith('    "jtc": ')]
    plant(leaf, motion + jtc, jtc + motion)
    refused = "the leaf HandDownTurnBack must have TurnBack's ports in its order"
    with pytest.raises(two_loops.SplitRefused, match=refused):
        checked(package)


def test_s3_check_refuses_a_control_tree_that_reads_a_key_nobody_gives_it(tmp_path):
    package = copy_package(tmp_path)
    marker = '<Inverter name="WritesTaken">'
    plant(package / "tasks" / "two_loops" / "ControlTree.xml", marker,
          '<IsTrue value="{a_key_nobody_gives}"/>\n              ' + marker)
    with pytest.raises(two_loops.SplitRefused, match="ControlTree reads 'a_key_nobody_gives'"):
        checked(package)


def test_s3_check_refuses_a_control_tree_that_touches_a_key_of_thread_planning_only(tmp_path):
    """TWO_LOOPS 2.4's "planning only" row (R24 adds {handed_down}): never on the control blackboard."""
    package = copy_package(tmp_path)
    marker = '<Inverter name="WritesTaken">'
    plant(package / "tasks" / "two_loops" / "ControlTree.xml", marker,
          '<IsTrue value="{handed_down}"/>\n              ' + marker)
    with pytest.raises(two_loops.SplitRefused, match="ControlTree touches 'handed_down'.*thread planning's only"):
        checked(package)


def test_s3_check_refuses_a_control_tree_row_with_a_port_its_subtree_does_not_declare(tmp_path):
    package = copy_package(tmp_path)
    call = '<SubTree ID="SubmitMotion" motion='
    plant(package / "tasks" / "two_loops" / "ControlTree.xml", call,
          f'<SubTree ID="SubmitMotion" speed_scale="{{{down_key("SubmitMotion", "speed_scale")}}}" motion=')
    with pytest.raises(two_loops.SplitRefused, match=r"row SubmitMotion gives \['speed_scale'\]"):
        checked(package)


def test_s3_check_refuses_a_hand_down_body_that_remaps_a_port_elsewhere(tmp_path):
    """Every port of the hand-down body is remapped 1:1 to the call site's entry of the same name (TWO_LOOPS 2.1)."""
    package = copy_package(tmp_path)
    plant(package / "tasks" / "two_loops" / "handdown" / "ExecuteGraspMotion.xml", 'plan="{plan}"', 'plan="{other}"')
    with pytest.raises(two_loops.SplitRefused, match="hand-down body .* of ExecuteGraspMotion"):
        checked(package)


def test_s3_check_refuses_a_wiring_table_without_a_hand_off_or_with_a_part_a_planning_leaf_uses_unbound():
    from dataclasses import replace

    from robot_skills.pick_loop import bt_parts

    names = (*bt_parts.LOOP_PARTS, *bt_parts.DEVICE_PARTS, *bt_parts.FUNCTION_PARTS)
    bound = bt_parts.CellWiring(**{name: object() for name in names})
    for root_id in ROOTS:
        two_loops.check(repo(), root_id, wiring=bound)
    with pytest.raises(two_loops.SplitRefused, match="binds a handoff"):
        two_loops.check(repo(), "PickLoopSequential", wiring=replace(bound, handoff=None))
    with pytest.raises(two_loops.SplitRefused, match="DetectGrasps .*uses 'detect'.* does not bind"):
        two_loops.check(repo(), "PickLoopSequential", wiring=replace(bound, detect=None))
    # the controller is never a planning leaf's part: a planning wiring built with jtc=None still fits
    two_loops.check(repo(), "PickLoopSequential", wiring=replace(bound, jtc=None))


# ------------------------------------------------------------------------------------------------ S4


def control_folder(tmp_path: Path, control_tree: str | None = None) -> Path:
    """A tree folder holding the pick leaves, the five control subtrees and ControlTree (links to the package's
    files), as the cell's control loop loads it."""
    folder = tmp_path / "control"
    (folder / "skills" / "leaves").mkdir(parents=True)
    (folder / "skills" / "trees").mkdir(parents=True)
    (folder / "tasks" / "trees").mkdir(parents=True)
    for path in sorted((PACKAGE / "skills" / "leaves").glob("*.py")):
        if path.name.startswith("_") or "\nUSES = " in path.read_text():
            os.symlink(path, folder / "skills" / "leaves" / path.name)
    for name in ADDRESSED:
        os.symlink(PACKAGE / "skills" / "trees" / f"{name}.xml", folder / "skills" / "trees" / f"{name}.xml")
    target = folder / "tasks" / "trees" / "ControlTree.xml"
    if control_tree is None:
        os.symlink(CONTROL_TREE_FILE, target)
    else:
        target.write_text(control_tree)
    return folder


def unbound_wiring():
    """A wiring table that binds only a clock: with nothing due and no fault, no row reaches for a part."""
    from types import SimpleNamespace

    from robot_skills.pick_loop import bt_parts

    names = (*bt_parts.LOOP_PARTS, *bt_parts.DEVICE_PARTS, *bt_parts.FUNCTION_PARTS)
    return bt_parts.CellWiring(**{name: None for name in names if name != "clock"},
                               clock=SimpleNamespace(now_s=lambda: 0.0))


def test_s4_control_tree_loads_in_the_python_tree_controller_and_never_answers(tmp_path):
    """With the real leaves (tree_controller's own scripted stand-ins drop REACTIVE, so robot_bt's engine refuses any
    profiled tree with them: the strict xfail in test_bt_trees_two_engines.py names it)."""
    from robot_behaviour_tree.cpp_controller import tree_controller

    folder = control_folder(tmp_path)
    controller = tree_controller(folder, "ControlTree", engine="python", robot=unbound_wiring())
    for tick in range(3):
        assert controller.tick_once(0.002 * tick) == "RUNNING", "the control loop's tree never ends on its own"
    assert controller.nodes[0]["tag"] == "KeepRunningUntilFailure"


def test_s4_control_tree_loads_in_stock_behaviortree_cpp(tmp_path):
    if not CPP_BUILD.is_dir():
        print("BehaviorTree.CPP is not built here: run /home/bam/robot_behaviour_tree/cpp/build.sh")
        pytest.skip("BehaviorTree.CPP is not built here: run /home/bam/robot_behaviour_tree/cpp/build.sh")
    from robot_behaviour_tree.cpp_controller import Scripted, tree_controller

    folder = control_folder(tmp_path)
    python = tree_controller(folder, "ControlTree", engine="python", robot=unbound_wiring())
    cpp = tree_controller(folder, "ControlTree", engine="cpp", scripted=Scripted.for_repo(folder))
    assert [(node["path"], node["tag"]) for node in python.nodes] == [(node["path"], node["tag"]) for node in cpp.nodes]
    for tick in range(3):
        assert cpp.tick_once(0.002 * tick) == python.tick_once(0.002 * tick) == "RUNNING"


def test_s4_the_commands_row_is_in_the_reactive_profile_and_refuses_an_async_leaf(tmp_path):
    text = CONTROL_TREE_FILE.read_text()
    body = ET.fromstring(text).find("BehaviorTree")[0]
    (commands,) = [node for node in body.iter() if node.get("name") == "Commands"]
    assert commands.tag == "ReactiveSequence" and commands.get("_profile") == "reactive"
    TreeBuilder(Repo.load(control_folder(tmp_path))).build("ControlTree")
    marker = '<ReactiveSequence name="Commands" _profile="reactive">'
    assert text.count(marker) == 1
    planted = text.replace(marker, marker + '\n          <StillMoving jtc="{jtc}" executing="{executing}"/>')
    with pytest.raises(TreeRefused, match="StillMoving.*REACTIVE = True"):
        TreeBuilder(Repo.load(control_folder(tmp_path / "planted", planted))).build("ControlTree")


def test_s4_control_tree_rows_remap_every_handed_down_port_by_the_one_name_rule():
    original = repo()
    body = two_loops.control_repo(original).subtrees["ControlTree"].element
    calls = {node.get("ID"): node for node in body.iter("SubTree")}
    assert set(calls) == set(ADDRESSED)
    for name, call in calls.items():
        for port in original.subtrees[name].ports:
            wanted = port if port in CONTROL_PORTS else down_key(name, port)
            assert call.get(port) == "{" + wanted + "}", f"{name}.{port}"
        assert "_thread" not in call.attrib, "ControlTree's own calls run in its tick"


def test_s4_control_tree_lives_beside_the_hand_down_bodies_and_two_loops_loads_it():
    """Ruling C3: `tasks/two_loops/ControlTree.xml`, not under a `trees/` folder, so `Repo.load` never scans it as a
    repo tree (it is no pick tree and no task); `tasks/two_loops.py` loads it for thread control."""
    assert CONTROL_TREE_FILE.is_file()
    assert not list(PACKAGE.rglob("trees/ControlTree.xml")), "ControlTree is not a repo tree"
    original = repo()
    assert "ControlTree" not in original.subtrees
    control = two_loops.control_repo(original).subtrees["ControlTree"]
    assert control.file == "tasks/two_loops/ControlTree.xml" and control.element.tag == "KeepRunningUntilFailure"


def test_s4_control_tree_holds_only_stock_nodes_leaves_and_the_five_subtrees_and_its_model_is_in_sync():
    """Ruling C3's own rules for ControlTree (the repo's tree-file rules do not reach it): every node is a stock
    BehaviorTree.CPP node, a leaf of the repo or a call of one of the five addressed subtrees, scoped (no
    `_autoremap`) and with no address of its own; the only underscore attribute is the Commands row's profile; its
    TreeNodesModel is what robot_bt's model writer would write."""
    from robot_behaviour_tree.engine import ACTIONS, CONTROLS, DECORATORS
    from robot_behaviour_tree.models import stale_files

    control = two_loops.control_repo(repo())
    body = control.subtrees["ControlTree"].element
    stock = {*CONTROLS, *DECORATORS, *ACTIONS}
    for node in [body, *body.iter()]:
        if node.tag == "SubTree":
            assert node.get("ID") in ADDRESSED and node.get("_autoremap") is None, node.attrib
        else:
            assert node.tag in stock or node.tag in control.leaves, node.tag
        for name, value in node.attrib.items():
            if name.startswith("_"):
                assert (node.get("name"), name, value) == ("Commands", "_profile", "reactive"), (node.tag, name)
    assert "tasks/two_loops/ControlTree.xml" not in stale_files(control), "run python -m robot_skills.tasks.two_loops --write"


def test_the_planning_loop_s_lead_reaches_view_clears_at_through_prepare_and_refresh_proposals():
    """Ruling C9 (STAGE_1_SPLIT addendum, 2026-12-02; TWO_LOOPS 3.4 and 5.1, "arming ahead"): ViewClearsAt arms the
    photo when the view clears within {planning_lead_s} of now, so a planning loop slower than the control loop
    triggers for the clear instant instead of up to T_p + T_c after it. PrepareProposals and RefreshProposals take the
    lead as an input, RefreshProposals passes it on, and the roots that call either directly connect it (Contingent's
    PrepareProposals, Concurrent's RefreshProposals). At N = 1 the lead is 0: today's ViewIsClear + trigger now."""
    original = repo()
    (view,) = original.subtrees["PrepareProposals"].element.iter("ViewClearsAt")
    assert view.get("within_s") == "{planning_lead_s}"
    for name in ("PrepareProposals", "RefreshProposals"):
        port = original.subtrees[name].ports["planning_lead_s"]
        assert (port["direction"], port["type"]) == ("input", "double"), name
    (prepare,) = original.subtrees["RefreshProposals"].element.iter("SubTree")
    assert (prepare.get("ID"), prepare.get("planning_lead_s")) == ("PrepareProposals", "{planning_lead_s}")
    direct = [(root_id, name) for root_id in ROOTS for tree, name, attrs in call_sites(original, root_id)
              if tree == root_id and name in ("PrepareProposals", "RefreshProposals")
              and attrs.get("planning_lead_s") == "{planning_lead_s}"]
    assert ("PickLoopContingent", "PrepareProposals") in direct and ("PickLoopConcurrent", "RefreshProposals") in direct
    assert len(direct) == len([1 for root_id in ROOTS for tree, name, _ in call_sites(original, root_id)
                               if tree == root_id and name in ("PrepareProposals", "RefreshProposals")])


def view_clears_at_leads(root_id: str, lead_s: float) -> dict[str, object]:
    """{node path: the `within_s` it reads} for every ViewClearsAt the planning tree of `root_id` reaches, built over
    a root blackboard that holds `planning_lead_s = lead_s` (the key the planning period writes, TWO_LOOPS 2.3), with
    the port values the engine itself gives the leaf on a tick."""
    from robot_behaviour_tree.blackboard import Blackboard
    from robot_behaviour_tree.engine import resolve_params

    board = Blackboard({"planning_lead_s": lead_s})
    found: dict[str, object] = {}

    def walk(node) -> None:
        if node.leaf is not None and node.leaf.id == "ViewClearsAt":
            found[node.path] = resolve_params(node, node.board, 0.0)["within_s"]
        for child in node.children:
            walk(child)

    walk(TreeBuilder(two_loops.planning_repo(repo(), root_id), board).build(root_id))
    return found


@pytest.mark.parametrize("root_id", ROOTS)
def test_every_view_clears_at_a_root_reaches_reads_the_lead_the_planning_period_writes(root_id):
    """Ruling C9 ("so Sequential and Concurrent get the lead too"), held on every path and not only on the call sites
    in the root files: each ViewClearsAt the planning tree reaches, GetGrasp's look included, reads the root's
    {planning_lead_s}. A subtree call that leaves the port unconnected reads that subtree's own unset entry, a lead of
    0, so at a planning rate of 5 Hz the photo would be triggered up to T_p + T_c after the view clears (checker
    defect 1 of the stage-1 fix)."""
    leads = view_clears_at_leads(root_id, 0.2)
    assert leads, f"{root_id} reaches no ViewClearsAt"
    assert {path: lead for path, lead in leads.items() if lead != 0.2} == {}, "these read another lead than the root's"


def view_clears_at_reads(root_id: str, **root_keys) -> dict[str, dict]:
    """{node path: the ports the engine gives it on a tick} for every ViewClearsAt the planning tree of `root_id`
    reaches, over a root blackboard holding `root_keys`."""
    from robot_behaviour_tree.blackboard import Blackboard
    from robot_behaviour_tree.engine import resolve_params

    board = Blackboard(root_keys)
    found: dict[str, dict] = {}

    def walk(node) -> None:
        if node.leaf is not None and node.leaf.id == "ViewClearsAt":
            found[node.path] = resolve_params(node, node.board, 0.0)
        for child in node.children:
            walk(child)

    walk(TreeBuilder(two_loops.planning_repo(repo(), root_id), board).build(root_id))
    return found


def test_the_look_ahead_beside_the_hand_down_reads_the_primary_the_planning_tree_handed_down():
    """Ruling R24 (dispatcher, 2026-12-03; TWO_LOOPS 2.4): the planning-side ExecuteGraspMotion body writes
    {handed_down} on the root's blackboard, and the ViewClearsAt of the look-ahead beside it (Contingent's
    PrepareProposals, in the same Parallel) reads that entry. PrepareProposals' port defaults to the caller's own
    entry, so a ViewClearsAt reached through another subtree (GetGrasp's look) reads that subtree's unset one."""
    original = repo()
    port = original.subtrees["PrepareProposals"].ports.get("handed_down", {})
    assert (port.get("direction"), port.get("default")) == ("input", "{handed_down}")
    (view,) = original.subtrees["PrepareProposals"].element.iter("ViewClearsAt")
    assert view.get("handed_down") == "{handed_down}"
    reads = view_clears_at_reads("PickLoopContingent", handed_down="pick-680")
    beside = {path: ports.get("handed_down") for path, ports in reads.items() if "LookAhead" in path}
    assert beside and set(beside.values()) == {"pick-680"}, reads
    body = two_loops.handdown_subtree(original, "ExecuteGraspMotion")
    assert body.element.get("handed_down") == "{handed_down}"


@pytest.mark.parametrize("root_id", ROOTS)
def test_handed_down_is_written_and_read_on_thread_planning_only(root_id):
    """TWO_LOOPS 2.4 (R24): {handed_down} is in the "planning only" row; check passes on every root with it, and
    ControlTree neither reads nor writes it."""
    assert "handed_down" in getattr(two_loops, "PLANNING_ONLY", ())
    two_loops.check(repo(), root_id)
    control = (PACKAGE / "tasks" / "two_loops" / "ControlTree.xml").read_text()
    assert "handed_down" not in control


# ------------------------------------------------------------------------------------------------ the planning folder


def swapped_in(root_id: str) -> set[str]:
    original = repo()
    planning = two_loops.planning_repo(original, root_id)
    return {name for name in original.subtrees if planning.subtrees[name] is not original.subtrees[name]}


@pytest.mark.parametrize("root_id", ROOTS)
def test_the_planning_folder_holds_the_hand_down_bodies_where_the_swapped_subtrees_were(tmp_path, root_id):
    """`planning_folder` (TWO_LOOPS 2.1) is `planning_repo` as files, for a planning tree that BehaviorTree.CPP ticks
    (it reads files): each swapped subtree's file is its hand-down body, everything else links to the package."""
    out = two_loops.planning_folder(PACKAGE, root_id, tmp_path / "planning")
    original, swapped = repo(), swapped_in(root_id)
    assert {"ExecuteGraspMotion", "SubmitMotion"} <= swapped
    for name, tree in original.subtrees.items():
        path = out / tree.file
        if name in swapped:
            assert not path.is_symlink() and path.read_text() == (HANDDOWN / f"{name}.xml").read_text(), name
        else:
            assert path.is_symlink() and path.resolve() == (PACKAGE / tree.file).resolve(), name
    for leaf in original.leaves.values():
        assert (out / leaf.file).resolve() == (PACKAGE / leaf.file).resolve(), leaf.id
    loaded = Repo.load(out)
    assert set(loaded.subtrees) == set(original.subtrees) and set(loaded.leaves) == set(original.leaves)
    for name in swapped:
        assert loaded.subtrees[name].element.tag == f"HandDown{name}", name
    TreeBuilder(loaded).build(root_id)


def test_the_planning_folder_loads_in_stock_behaviortree_cpp_as_the_planning_repo_does_in_python(tmp_path):
    if not CPP_BUILD.is_dir():
        print("BehaviorTree.CPP is not built here: run /home/bam/robot_behaviour_tree/cpp/build.sh")
        pytest.skip("BehaviorTree.CPP is not built here: run /home/bam/robot_behaviour_tree/cpp/build.sh")
    from robot_behaviour_tree.cpp_controller import Scripted, tree_controller

    for root_id in ROOTS:
        out = two_loops.planning_folder(PACKAGE, root_id, tmp_path / root_id)
        cpp = tree_controller(out, root_id, engine="cpp", scripted=Scripted.for_repo(out))
        python = tree_controller(two_loops.planning_repo(repo(), root_id), root_id, engine="python",
                                 robot=unbound_wiring())
        assert [(node["path"], node["tag"]) for node in cpp.nodes] == [
            (node["path"], node["tag"]) for node in python.nodes], root_id
        tags = {node["tag"] for node in cpp.nodes}
        assert {f"HandDown{name}" for name in swapped_in(root_id)} <= tags and "SubmitTrajectory" not in tags, root_id


# ------------------------------------------------------------------------------------------------ S5


@pytest.mark.parametrize("root_id", ROOTS)
def test_s5_the_placement_reads_back_control_for_the_five_and_planning_for_the_root(root_id):
    from robot_behaviour_tree.lk import subtree_placement

    where = subtree_placement(PACKAGE, root_id, address={root_id: {"thread": "planning"}})
    assert where[root_id] == {"computer": "this", "process": "main", "thread": "planning"}
    reached = {name for _, name, _ in call_sites(repo(), root_id)}
    for name in set(ADDRESSED) & reached:
        assert where[name] == {"computer": "this", "process": "main", "thread": "control",
                               "from_tree": "across threads"}, name
    for name in reached - set(ADDRESSED):
        assert where[name] == "inline", name
    same = subtree_placement(PACKAGE, root_id, address={root_id: {"thread": "control"}})
    for name in set(ADDRESSED) & reached:
        assert same[name]["from_tree"] == "same thread", name


# ------------------------------------------------------------------------------------------------ the data file


def test_the_hand_off_data_file_is_what_the_code_generates():
    """`tasks/two_loops.json` is generated, never hand-kept: the wiring view draws the hand-off from it, so it must
    say what the trees and the record types say. Regenerate: python -m robot_skills.tasks.two_loops --write"""
    written = json.loads(two_loops.MANIFEST.read_text())
    assert written == two_loops.manifest(repo()), "stale: run python -m robot_skills.tasks.two_loops --write"
    assert set(written["subtrees"]) == set(ADDRESSED)
    execute = written["subtrees"]["ExecuteGraspMotion"]
    assert execute["thread"] == "control" and set(execute["handed_down"]) == {"plan", "stopping", "decision_lead_ticks"}
    assert any(site.startswith("skills/trees/WindDown.xml:") for site in execute["call_sites"])
    assert execute["control_tree_row"].startswith("tasks/two_loops/ControlTree.xml:")
    assert execute["ports"]["output"] == ["submission"] and "plan" in execute["ports"]["input"]
    down = {field["name"]: field for field in written["down"]["fields"]}
    up = {field["name"]: field for field in written["up"]["fields"]}
    assert written["down"]["type"] == "HandedDown" and written["up"]["type"] == "ReportedUp"
    assert down["execute"]["kind"] == "call_site_port" and down["stamp_s"]["kind"] == "loop_value"
    assert up["outcome"]["kind"] == "call_site_port" and up["writes_refused"]["kind"] == "loop_value"
    assert "ExecuteGraspMotion.outcome" in up["outcome"]["ports"]
    # the check can fail: a drifted file is caught
    drifted = json.loads(two_loops.MANIFEST.read_text())
    drifted["down"]["fields"].pop()
    assert drifted != two_loops.manifest(repo())


# ------------------------------------------------------------------------------------------------ ControlTree's rows, ticked
# Stage 1's carried holes P17, P18, P19b, P20b, P21b (STAGE_2_LOOPS.md A10): stage 1 loaded ControlTree and ticked it
# with nothing due; these tick its rows alone, with the control blackboard set by hand, a recording controller and the
# real leaves (TWO_LOOPS 1.2, 4.3, 4.4).


def control_tick(tmp_path: Path, periods: int = 1, **board):
    """Tick ControlTree `periods` times on a hand-set control blackboard. Returns (controller, events, blackboard)."""
    from types import SimpleNamespace

    import numpy as np
    from robot_behaviour_tree.cpp_controller import tree_controller
    from robot_msgs.sensor import JointState
    from robot_skills.pick_loop import bt_parts
    from robot_skills.pick_loop.bt_types import Executing
    from test_pick_bt_functions import JOINTS, status
    from test_pick_bt_leaves import Controller, Events

    controller, events = Controller(), Events()
    names = (*bt_parts.LOOP_PARTS, *bt_parts.DEVICE_PARTS, *bt_parts.FUNCTION_PARTS)
    table = bt_parts.CellWiring(**{name: None for name in names if name not in ("jtc", "events", "clock")},
                                jtc=controller, events=events, clock=SimpleNamespace(now_s=lambda: 1.0))
    given = {"jtc": status("done"), "state": JointState(name=JOINTS, position=np.array([0.1, 0.2]),
                                                        velocity=np.zeros(2)),
             "executing": Executing(), "writes_refused": False, "fault_point": "", "outcome": None, "attempt": None,
             "grasp_status": None, **{down_key(name, "due"): False for name in ADDRESSED}}
    given.update(board)
    tree = tree_controller(control_folder(tmp_path), "ControlTree", engine="python", robot=table, blackboard=given)
    for _ in range(periods):
        assert tree.tick_once(1.0) == "RUNNING"
    return controller, events, tree.blackboard


def test_control_tree_a_trip_holds_at_the_measured_joints_and_runs_no_command_row(tmp_path):
    from test_pick_bt_functions import bundle_for

    motion = bundle_for()
    due = {"SubmitMotion_due": True, "SubmitMotion_motion": motion, "SubmitMotion_from_rest": "false",
           "SubmitMotion_after_abort": "false"}
    controller, _, board = control_tick(tmp_path / "tripped", writes_refused=True, **due)
    assert len(controller.submits) == 1, controller.submits
    name, at_s, measured, hold = controller.submits[0]
    assert name.startswith("hold-") and at_s is None and measured is board["state"]
    assert hold.positions.tolist() == [[0.1, 0.2]]
    controller, _, _ = control_tick(tmp_path / "taken", writes_refused=False, **due)
    assert [submit[0] for submit in controller.submits] == [motion.primary.name]


def test_control_tree_holds_nothing_while_writes_are_taken_whatever_the_fault_point(tmp_path):
    from test_pick_bt_functions import status

    for fault_point in ("tripped", "aborted"):
        controller, _, _ = control_tick(tmp_path / fault_point, writes_refused=False, fault_point=fault_point,
                                        jtc=status("aborted"))
        assert controller.submits == [], fault_point


@pytest.mark.parametrize("after_abort", ["true", "false"])
def test_control_tree_submit_motion_starts_from_the_abort_hold_only_with_after_abort(tmp_path, after_abort):
    from test_pick_bt_functions import bundle_for, status

    ready = bundle_for()
    controller, _, board = control_tick(tmp_path, jtc=status("aborted"), SubmitMotion_due=True,
                                        SubmitMotion_motion=ready, SubmitMotion_from_rest="true",
                                        SubmitMotion_after_abort=after_abort)
    if after_abort == "true":
        assert [(name, at_s) for name, at_s, _, _ in controller.submits] == [(ready.primary.name, None)]
        assert controller.submits[0][2] is board["state"] and board["SubmitMotion_answer"] == "SUCCESS"
    else:
        assert controller.submits == [] and board["SubmitMotion_answer"] == "FAILURE"
        assert board["submission"].reason == "not_at_rest"


def test_control_tree_settle_hand_places_from_the_abort_hold(tmp_path):
    from test_pick_bt_functions import bundle_for, status

    place = bundle_for()
    controller, _, board = control_tick(tmp_path, jtc=status("aborted"), SettleHand_due=True,
                                        SettleHand_motion=place)
    assert [(name, at_s) for name, at_s, _, _ in controller.submits] == [(place.primary.name, None)]
    assert controller.submits[0][2] is board["state"]


def test_control_tree_closes_an_open_attempt_on_an_abort_once_and_never_a_closed_one(tmp_path):
    from robot_skills.pick_loop.bt_types import PickOutcome
    from test_pick_bt_functions import EMPTY, bundle_for, status

    plan = bundle_for()
    _, events, board = control_tick(tmp_path / "open", periods=2, jtc=status("aborted"), attempt=plan,
                                    outcome=PickOutcome(bundle_id=plan.id), fault_point="aborted", grasp_status=EMPTY)
    outcome = board["outcome"]
    assert outcome.result == "fail" and [scored.stage_failed for scored in outcome.attempts] == ["aborted"]
    assert len(events.decisions) == 1
    closed = PickOutcome(bundle_id=plan.id, result="success")
    _, events, board = control_tick(tmp_path / "closed", jtc=status("aborted"), attempt=plan, outcome=closed,
                                    fault_point="aborted", grasp_status=EMPTY)
    assert board["outcome"] is closed and events.decisions == []
