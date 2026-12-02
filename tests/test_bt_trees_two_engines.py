"""Both tree controllers, one description: every pick-tree scenario through robot_bt's Python engine and through stock
BehaviorTree.CPP 4.9.1, required to behave identically (pick stack redo, design build step 3c, 2026-12-02).

WHY (Zach, 2026-12-02: "we need to have a python and a cpp behaviour tree controller ... the input data is the same
... its a run time decision in most cases"): the tree XML is the shared input, so the ten pick trees must tick the
same in either engine. Both are created through `robot_bt.cpp_controller.tree_controller(folder, tree, engine=...)`.

How a scenario gets through both. The C++ controller ticks scripted stand-ins, not the Python leaves, and its
blackboard holds plain values. So each scenario of `tasks/scenarios/pick_trees/*.json` is first run on the scripted
cell with the REAL leaves (`test_bt_subtree_scenarios.py`), recording what every leaf node answered on each of its
ticks and what the owner loop published before each tick. That record is then replayed as scripts in both engines:
the same tree, the same leaf answers in the same order, the same owner writes, the same halts. A value that is an
object in the real run (a bundle, a photo) is replayed as a small integer naming it.

What must be identical, per control period: the root's answer, which leaf was ticked with which input values and what
it answered, which running leaf was halted, and the root blackboard. Trace rows may differ (robot_bt
cpp/CONFORMANCE.md rows D1-D3, D14) and are not compared. The Python replay is also compared with the real-leaf run,
so "both engines agree" cannot mean "both did nothing".

Three things the stand-ins cannot do today, each pinned here by a strict xfail that names it (a peer session is
changing `robot_bt/cpp_controller.py` and `cpp/`; none of it is edited from here):
- the Python stand-ins of `tree_controller(..., scripted=)` are built with no module, so the engine refuses every
  tree with an Action under `_profile="reactive"`; the replays here bind their own stand-ins, which keep REACTIVE;
- the C++ stand-in registers a port that is both read and written (inout) as an input only: its write is dropped;
- the C++ stand-in cannot write "no value" (None) to a port.
The replays therefore leave out writes to inout ports (the two takes are among them) in BOTH engines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the trees (robot_skills[bt])")
from robot_bt.cpp_controller import (  # noqa: E402
    CPP_DIR,
    CppStale,
    CppTreeError,
    CppUnavailable,
    LeafEvent,
    Scripted,
    load_library,
    tree_controller,
)
from robot_bt.repo import Leaf, Repo, RepoError  # noqa: E402
from robot_bt.swap import TreeRefused  # noqa: E402
from test_bt_subtree_scenarios import (  # noqa: E402, F401 - tree_folder is the shared fixture
    HARNESSES,
    PICK_LOOPS,
    PICK_SUBTREES,
    SCENARIOS,
    repo_of,
    run_scenario,
    tree_folder,
)

#: The trees whose own nodes, or a subtree's, are under the reactive profile.
PROFILED_TREES = ("ExecuteGraspMotion", "WindDown", *PICK_LOOPS, "RunGraspMotionHarness", "FinishThePickHarness")
BUILD = CPP_DIR / "build.sh"


def cpp_skip_reason() -> str:
    """"" when the C++ controller is built here, else why not. A stale library is an error, never a skip."""
    try:
        load_library()
    except CppStale:
        raise
    except CppUnavailable as error:
        return f"{error} (build it once with {BUILD})"
    return ""


CPP_MISSING = cpp_skip_reason()
needs_cpp = pytest.mark.skipif(bool(CPP_MISSING), reason=CPP_MISSING or "built")


# ------------------------------------------------------------------------------------------------ recording a real run


class Tokens:
    """Plain stand-ins for the values of a real run: a number, a bool and text stay what they are (a number that is
    not finite becomes a very large one); any other object becomes a small integer, the same one every time."""

    def __init__(self) -> None:
        self._seen: dict[int, tuple[object, int]] = {}

    def of(self, value):
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else math.copysign(1e300, value)
        known = self._seen.get(id(value))
        if known is None:
            known = self._seen[id(value)] = (value, len(self._seen) + 1)  # the object is kept: its id stays its own
        return known[1]


@dataclass
class Recording:
    """One real-leaf run of a scenario, as what a scripted replay needs."""

    tree: str
    initial: dict  # the root blackboard before the first tick, as plain values
    periods: list[dict]  # per control period: now_s, owner writes, ticked, halted
    scripts: dict[str, list]  # node path -> [(status, {output port: plain value})] in the order the node was ticked
    statuses: list  # the real run's root answer per period (None: not ticked)
    leaf_ticks: list[tuple]  # the real run's (tick number, path, tick | halt, status)
    leaf_ids: dict = field(default_factory=dict)  # node path -> the leaf it is
    skipped_writes: dict = field(default_factory=dict)  # {"inout": n, "none": n}: what the replay leaves out


_RECORDINGS: dict[str, Recording] = {}


def recording_of(folder: Path, name: str) -> Recording:
    if name in _RECORDINGS:
        return _RECORDINGS[name]
    scenario = SCENARIOS[name]
    tokens = Tokens()
    run = run_scenario(folder, scenario)
    initial = {key: tokens.of(value) for key, value in run.initial_board.items() if value is not None}
    leaves = repo_of(folder).leaves
    skipped = {"inout": 0, "none": 0}
    scripts: dict[str, list] = {}
    for _, path, what, status, outputs in run.leaf_log:
        if what != "tick":
            continue
        leaf = leaves[run.leaf_ids[path]]
        writes = {}
        for port, value in outputs.items():
            if value is None:
                skipped["none"] += 1
            elif leaf.ports[port].get("direction") == "inout":
                skipped["inout"] += 1
            else:
                writes[port] = tokens.of(value)
        scripts.setdefault(path, []).append((status, writes))
    last_ticked = max((index for index, status in enumerate(run.statuses) if status is not None), default=-1)
    periods = []
    clock = 0.0
    late = {event["at_tick"]: event["periods"] for event in run.events if event["do"] == "late"}
    for index in range(last_ticked + 1):
        writes = {key: tokens.of(value) for key, value in run.owner_writes[index].items()}
        writes["stop_reason"] = writes.get("stop_reason") or ""
        periods.append({"now_s": clock, "writes": writes, "ticked": run.statuses[index] is not None,
                        "halted": (index + 1) in run.halted_on})
        clock += run.dt * late.get(index + 1, 1)
    _RECORDINGS[name] = Recording(
        tree=scenario["tree"], initial=initial, periods=periods, scripts=scripts, statuses=run.statuses[:last_ticked + 1],
        leaf_ticks=[(tick, path, what, status) for tick, path, what, status, _ in run.leaf_log],
        leaf_ids=dict(run.leaf_ids), skipped_writes=skipped)
    return _RECORDINGS[name]


# ------------------------------------------------------------------------------------------------ replaying it


class Owner:
    """What a scripted tree gets as its `robot`: its presence puts the engine in owner-driven mode."""


class Placeholder:
    """The module of a stand-in leaf until its node is bound: all the engine reads of it when a tree is built."""

    def __init__(self, reactive: bool) -> None:
        if reactive:
            self.REACTIVE = True


class BoundScript:
    """One node's scripted stand-in for the Python engine: answers its script, records what it read, keeps the real
    leaf's REACTIVE."""

    def __init__(self, replay: "Replay", path: str, spec, reactive: bool) -> None:
        self._replay, self._path, self._spec, self._ticks = replay, path, spec, 0
        if reactive:
            self.REACTIVE = True
        if spec.kind == "action":
            self.halt = self._halt

    def tick(self, blackboard, params):
        scripted, controller = self._replay.scripted, self._replay.controller
        status, writes = scripted.step(self._path, self._spec.id, self._ticks)
        self._ticks += 1
        scripted.events.append(LeafEvent(controller.tick_no, self._path, "tick", status, controller.now_s,
                                         {name: params.get(name) for name in self._spec.inputs}))
        return (status, dict(writes)) if writes else status

    def _halt(self, blackboard, params) -> None:
        scripted, controller = self._replay.scripted, self._replay.controller
        scripted.events.append(LeafEvent(controller.tick_no, self._path, "halt", "IDLE", controller.now_s, {}))


@dataclass
class Replay:
    """A recording ticked through one tree controller."""

    folder: Path
    recording: Recording
    engine: str
    stand_ins: str = "bound"  # "bound": this file's own (they keep REACTIVE); "scripted": tree_controller(scripted=)
    statuses: list = field(default_factory=list)
    boards: list = field(default_factory=list)
    error: str = ""

    def __post_init__(self) -> None:
        repo = repo_of(self.folder)
        self.scripted = Scripted.for_repo(repo, self.recording.scripts)
        options = {"blackboard": dict(self.recording.initial)}
        if self.engine == "python" and self.stand_ins == "bound":
            leaves = {spec.id: Leaf(id=spec.id, kind=spec.kind, file="<scripted>", doc="scripted stand-in",
                                    ports=spec.ports(), mock_duration_s=0.0,
                                    module=Placeholder(getattr(repo.leaves[spec.id].module, "REACTIVE", False) is True))
                      for spec in self.scripted.leaves.values()}
            view = Repo(root=repo.root, leaves=leaves, subtrees=repo.subtrees)
            self.controller = tree_controller(view, self.recording.tree, engine="python", robot=Owner(), **options)
            self._bind(self.controller.simulator.root)
        else:
            self.controller = tree_controller(self.folder, self.recording.tree, engine=self.engine,
                                              scripted=self.scripted, **options)

    def _bind(self, node) -> None:
        if node.leaf is not None:
            spec = self.scripted.leaves[node.leaf.id]
            node.leaf = replace(node.leaf, module=BoundScript(self, node.path, spec, hasattr(node.leaf.module, "REACTIVE")))
        for child in node.children:
            self._bind(child)

    def go(self) -> "Replay":
        controller = self.controller
        for index, period in enumerate(self.recording.periods):
            for key, value in period["writes"].items():
                controller.blackboard[key] = value
            if not period["ticked"]:
                self.statuses.append(None)
                self.boards.append(None)
                continue
            try:
                self.statuses.append(controller.tick_once(period["now_s"]))
            except (RepoError, CppTreeError) as thrown:
                self.error = f"period {index + 1}: {thrown}"
                break
            self.boards.append({key: controller.blackboard[key] for key in sorted(controller.blackboard)
                                if controller.blackboard[key] is not None})
            if period["halted"]:
                controller.halt()
        return self

    def leaf_events(self) -> list[tuple]:
        return [(event.tick, event.path, event.what, event.status, event.t_s, event.inputs)
                for event in self.scripted.events]


def first_difference(left: list, right: list, what: str) -> str:
    for index, (one, other) in enumerate(zip(left, right)):
        if one != other:
            return f"{what} differ at entry {index}: {one!r} != {other!r}"
    return "" if len(left) == len(right) else f"{what}: {len(left)} entries against {len(right)}"


SCENARIO_NAMES = sorted(SCENARIOS)


# ------------------------------------------------------------------------------------------------ the comparison


@needs_cpp
@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_both_tree_controllers_run_the_scenario_identically(tree_folder, name):
    """Root status per tick, every leaf tick with the port values it read and its answer, every halt, and the root
    blackboard after every tick: robot_bt's engine against stock BehaviorTree.CPP 4.9.1."""
    recording = recording_of(tree_folder, name)
    python = Replay(tree_folder, recording, "python").go()
    cpp = Replay(tree_folder, recording, "cpp").go()
    assert (python.error, cpp.error) == ("", ""), "an engine threw"
    assert python.statuses == cpp.statuses, first_difference(python.statuses, cpp.statuses, "root answers")
    assert not first_difference(python.leaf_events(), cpp.leaf_events(), "leaf ticks and halts")
    assert not first_difference(python.boards, cpp.boards, "blackboards")
    assert sum(1 for status in python.statuses if status is not None) >= 1


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_the_replay_ticks_what_the_real_leaves_ticked(tree_folder, name):
    """The scripted replay in robot_bt's engine against the run it was recorded from: the same root answer on every
    tick and the same leaves ticked and halted, in the same order. Without this, agreement between two replays could
    be agreement on a different run."""
    recording = recording_of(tree_folder, name)
    python = Replay(tree_folder, recording, "python").go()
    assert python.error == ""
    assert python.statuses == recording.statuses, first_difference(python.statuses, recording.statuses, "root answers")
    replayed = [(tick, path, what, status) for tick, path, what, status, _, _ in python.leaf_events()]
    assert not first_difference(replayed, recording.leaf_ticks, "leaf ticks and halts")


@needs_cpp
def test_the_node_paths_are_the_same_in_both_engines(tree_folder):
    for tree in (*PICK_SUBTREES, *PICK_LOOPS, *HARNESSES):
        scripted = Scripted.for_repo(repo_of(tree_folder))
        leaves = {spec.id: Leaf(id=spec.id, kind=spec.kind, file="<scripted>", doc="", ports=spec.ports(),
                                mock_duration_s=0.0, module=Placeholder(True)) for spec in scripted.leaves.values()}
        view = Repo(root=repo_of(tree_folder).root, leaves=leaves, subtrees=repo_of(tree_folder).subtrees)
        python = tree_controller(view, tree, engine="python", robot=Owner())
        cpp = tree_controller(tree_folder, tree, engine="cpp", scripted=scripted)
        assert [(node["path"], node["kind"], node["tag"]) for node in python.nodes] == [
            (node["path"], node["kind"], node["tag"]) for node in cpp.nodes], tree


@needs_cpp
def test_stock_behaviortree_cpp_loads_a_root_that_carries_the_profile_attribute(tree_folder):
    """An open point of the design (risk R9): `_profile="reactive"` is robot_bt's attribute; stock BehaviorTree.CPP
    4.9.1 must load the file and tick it as if it were not there."""
    scripted = Scripted.for_repo(repo_of(tree_folder), {"JtcIs": ["FAILURE"]})
    controller = tree_controller(tree_folder, "ExecuteGraspMotion", engine="cpp", scripted=scripted)
    assert controller.nodes[0]["tag"] == "ReactiveSequence" and controller.nodes[0]["label"] == "ExecuteGraspMotion"
    assert controller.tick_once(0.0) == "FAILURE"  # the first guard failed, as scripted


# ------------------------------------------------------------------------------------------------ what blocks more


def _profile_xfail(name: str):
    if SCENARIOS[name]["tree"] in PROFILED_TREES:
        return pytest.param(name, marks=pytest.mark.xfail(strict=True, raises=TreeRefused, reason=(
            "robot_bt.cpp_controller.PythonTreeController builds its scripted stand-ins with module=None, so "
            "TreeBuilder._check_profiles refuses every Action leaf under _profile='reactive' (profile_violation: "
            "'an Action leaf needs REACTIVE = True'). A peer session is fixing cpp_controller.py; until then these "
            "scenarios run on this file's own stand-ins (test_both_tree_controllers_run_the_scenario_identically).")))
    return name


@pytest.mark.parametrize("name", [_profile_xfail(name) for name in SCENARIO_NAMES])
def test_the_scenario_runs_on_tree_controller_s_own_scripted_stand_ins(tree_folder, name):
    """The same replay through `tree_controller(folder, tree, engine="python", scripted=...)` exactly as a caller
    would write it. It passes for the trees with no reactive profile in them; for the others it is blocked by the
    stand-ins dropping REACTIVE, and says so."""
    recording = recording_of(tree_folder, name)
    python = Replay(tree_folder, recording, "python", stand_ins="scripted").go()
    assert python.error == ""
    assert python.statuses == recording.statuses


def _two_leaf_folder(tmp_path: Path) -> Path:
    """Two leaves and one tree: Put writes its port `value`, Read reads the entry it wrote."""
    (tmp_path / "leaves").mkdir()
    (tmp_path / "subtrees").mkdir()
    (tmp_path / "leaves" / "put.py").write_text(
        '"""Put."""\nID = "Put"\nKIND = "action"\nPORTS = {"value": {"direction": "DIRECTION", "type": ""}}\n'
        'MOCK_DURATION_S = 0.0\n\n\ndef tick(blackboard, params):\n    return "SUCCESS"\n')
    (tmp_path / "leaves" / "read.py").write_text(
        '"""Read."""\nID = "Read"\nKIND = "action"\nPORTS = {"seen": {"type": ""}}\nMOCK_DURATION_S = 0.0\n\n\n'
        'def tick(blackboard, params):\n    return "SUCCESS"\n')
    (tmp_path / "subtrees" / "T.xml").write_text(
        '<root BTCPP_format="4">\n  <BehaviorTree ID="T">\n    <Sequence><Put value="{entry}"/>'
        '<Read seen="{entry}"/></Sequence>\n  </BehaviorTree>\n</root>\n')
    return tmp_path


def _read_values(folder: Path, engine: str, steps: list) -> list:
    scripted = Scripted.for_repo(folder, {"Put": steps})
    controller = tree_controller(folder, "T", engine=engine, scripted=scripted)
    for tick in range(len(steps)):
        controller.tick_once(0.01 * tick)
    return [event.inputs.get("seen") for event in scripted.events if event.path.endswith("Read")]


@needs_cpp
@pytest.mark.xfail(strict=True, reason=(
    "robot_bt cpp/src/scripted_leaf.cpp portsOf() inserts a port named in both the inputs and the outputs of a "
    "stand-in as an InputPort and then cannot insert the OutputPort under the same name: the port is an input only, "
    "so BehaviorTree.CPP's setOutput reports an error and the write is dropped. robot_bt's stand-in writes it. Until "
    "the C++ stand-in declares a BidirectionalPort, the two-engine replays leave out writes to inout ports."))
def test_a_scripted_write_to_an_inout_port_lands_in_both_engines(tmp_path):
    folder = _two_leaf_folder(tmp_path)
    put = folder / "leaves" / "put.py"
    put.write_text(put.read_text().replace("DIRECTION", "inout"))
    steps = [("SUCCESS", {"value": 7}), ("SUCCESS", {"value": 8})]
    python, cpp = _read_values(folder, "python", steps), _read_values(folder, "cpp", steps)
    assert python == [7, 8]
    assert cpp == python


@needs_cpp
@pytest.mark.xfail(strict=True, raises=CppTreeError, reason=(
    "The second open point of the design (risk R9: may a key hold 'no value' after a typed one, in stock "
    "BehaviorTree.CPP?) cannot be asked through the scripted stand-ins: robot_bt cpp/src/scripted_leaf.cpp "
    "writeOutput() throws 'has no writable value type' for None. robot_bt's stand-in writes None. The trees do not "
    "depend on the answer for anything they own (they clear with the stock UnsetBlackboard); the two leaves that "
    "take their input write None through an inout port, which the replays leave out."))
def test_a_scripted_write_of_no_value_lands_in_both_engines(tmp_path):
    folder = _two_leaf_folder(tmp_path)
    put = folder / "leaves" / "put.py"
    put.write_text(put.read_text().replace("DIRECTION", "output"))
    steps = [("SUCCESS", {"value": 7}), ("SUCCESS", {"value": None})]
    assert _read_values(folder, "python", steps) == [7, None]
    assert _read_values(folder, "cpp", steps) == [7, None]


def test_the_replays_say_what_they_leave_out(tree_folder):
    """Not a silent gap: across all scenarios the replays skip writes to inout ports, and every None a real leaf
    wrote was on one of those (the two takes)."""
    skipped = {"inout": 0, "none": 0}
    for name in SCENARIO_NAMES:
        for kind, count in recording_of(tree_folder, name).skipped_writes.items():
            skipped[kind] += count
    assert skipped["inout"] > 0 and skipped["none"] > 0
    takes = 0
    for name in SCENARIO_NAMES:
        recording = recording_of(tree_folder, name)
        takes += sum(1 for _, path, what, status in recording.leaf_ticks
                     if what == "tick" and status == "SUCCESS" and recording.leaf_ids[path] in ("AwaitPhoto", "DetectGrasps"))
        takes += sum(1 for _, path, what, status in recording.leaf_ticks
                     if what == "tick" and status == "FAILURE" and recording.leaf_ids[path] == "DetectGrasps")
    assert skipped["none"] <= takes
