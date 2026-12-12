"""The one tree description, split into the two loops at load: what thread `planning` ticks, what thread `control`
ticks, and the check that the two halves still fit.

WHY (Zach, 2026-12-02, ruling R18: "we do have like this very small behavior tree that we are running within the
control loop. And so it kind of looks like one continuous behavior tree if you expand it all. Particularly from the
outside as it's all wired up. But actually ... the higher level behavior trees are ticking at a slower rate";
contract TWO_LOOPS.md 1-2):
- the tree files stay one description; five subtrees carry `_thread="control"` at their call sites (`ADDRESSED`);
- `planning_repo(repo, root)`: the repo thread `planning` ticks, in which each of those five subtrees has its committed
  hand-down body (`tasks/two_loops/handdown/<S>.xml`, one `HandDown<S>` leaf, every port 1:1). The call sites are
  untouched; only the bodies are swapped. Every address is read through robot_bt.lk.address (no second reader);
- `control_repo(repo)`: the repo plus `tasks/two_loops/ControlTree.xml`, the root thread control ticks, which calls the
  five. It lives beside the hand-down bodies, outside every `trees/` folder, so `Repo.load` never scans it and the
  repo's tree-file rules never apply to it (dispatcher ruling C3, 2026-12-02); its own rules are pinned in
  tests/test_two_loops_split.py, and `--write` keeps its TreeNodesModel in sync;
- `check(repo, root)`: one writer per key, one name rule, the bodies in step with the subtrees' models, and no
  planning-thread leaf that reaches the controller. Run in the tests on all three roots and at every cell build;
- `manifest(repo)`: the hand-off as data, `tasks/two_loops.json`, generated, never hand-kept (the wiring view draws
  the hand-off from it).

Regenerate the hand-down bodies, ControlTree's model and the data file after changing a subtree's ports or a record
type:
`python -m robot_skills.tasks.two_loops --write`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import typing
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from robot_behaviour_tree.blackboard import Blackboard, key_of
from robot_behaviour_tree.engine import TreeBuilder
from robot_behaviour_tree.models import synced_text
from robot_behaviour_tree.repo import Repo, Subtree, subtree_ports

from robot_skills.pick_loop import bt_types
from robot_skills.pick_loop.bt_handoff import ADDRESSED, CONTROL_PORTS, down_key

HERE = Path(__file__).resolve().parent
HANDDOWN_DIR = HERE / "two_loops" / "handdown"
MANIFEST = HERE / "two_loops.json"
CONTROL_TREE = "ControlTree"
CONTROL_TREE_FILE = HERE / "two_loops" / f"{CONTROL_TREE}.xml"
PLANNING, CONTROL = "planning", "control"
#: What the planning period writes on the planning blackboard from ONE up record before every planning tick
#: (TWO_LOOPS.md 2.3): the only writers of these keys on that thread.
UP_KEYS = ("state", "grasp_status", "jtc", "executing", "outcome", "attempt", "writes_refused", "stop_requested",
           "stop_reason", "recover_fault", "planning_lead_s")
#: What the control period writes on the control blackboard itself, beside the handed-down ports and the due flags.
CONTROL_OWN = (*CONTROL_PORTS, "writes_refused", "fault_point", "stop_requested", "stop_reason")
#: Parts a planning-thread leaf may never use: the controller, and what the control loop keeps to itself.
CONTROL_ONLY_PARTS = ("jtc", "hw", "grasp_monitor")
#: Keys written and read on thread planning only (TWO_LOOPS.md 2.4, the "planning only" row): never handed down, never
#: published up, never on the control blackboard. `check` refuses one that ControlTree reads or writes.
PLANNING_ONLY = ("handed_down",)
#: The planning-only ports a hand-down body adds after its subtree's model ports (leaf and body, in this order).
#: WHY (ruling R24, dispatcher 2026-12-03, on Zach's R18 "N = 1 must reproduce the single-loop behaviour exactly",
#: 2026-12-02): between the hand-down and the control loop's submit, `{executing}` does not yet name the primary, and
#: the look-ahead photographed a tray the arm was about to reach into. The body names the primary it handed down on
#: `{handed_down}`, a key of thread planning only, and ViewClearsAt reads it beside `{executing}`. The body never
#: writes `{executing}`: that is the controller's, written by thread control only (P3).
BODY_PLANNING_PORTS = {"ExecuteGraspMotion": ("handed_down",)}


class SplitRefused(ValueError):
    """The two halves of the description do not fit; every reason is listed, each with what to do."""


# ------------------------------------------------------------------------------------------------ the two repos


def _subtree_file(repo: Repo, path: Path, name: str) -> Subtree:
    """The one tree `name` of the file at `path` (outside the repo's `trees/` folders) as a Subtree of `repo`."""
    document = ET.parse(path).getroot()
    trees = document.findall("BehaviorTree")
    if len(trees) != 1 or trees[0].get("ID") != name or len(trees[0]) != 1:
        raise SplitRefused(f"{path}: expected one <BehaviorTree ID={name!r}> with one node")
    try:
        file = path.resolve().relative_to(Path(repo.root).resolve()).as_posix()
    except ValueError:
        file = path.resolve().relative_to(HERE.parent).as_posix()
    return Subtree(id=name, file=file, element=trees[0][0], ports=subtree_ports(document, name))


def handdown_subtree(repo: Repo, name: str, handdown: str | Path = HANDDOWN_DIR) -> Subtree:
    """The committed hand-down body of addressed subtree `name`, as a Subtree of `repo` (its ports: its own model)."""
    return _subtree_file(repo, Path(handdown) / f"{name}.xml", name)


def threads(repo: Repo, root_id: str, address: dict | None = None) -> tuple[str, dict[str, str | None]]:
    """(the thread that ticks the root, {SubTree ID: the thread an address gives it, or None: ticked with its
    caller}), read through robot_bt.lk.address with the root on thread `planning` unless `address` says otherwise."""
    from robot_behaviour_tree.lk.address import resolve

    resolved = resolve(repo, root_id, {root_id: {"thread": PLANNING}, **(address or {})})
    return resolved.root.thread, {name: None if where is None else where.thread
                                  for name, where in resolved.subtrees.items()}


def planning_repo(repo: Repo, root_id: str, address: dict | None = None, *,
                  handdown: str | Path = HANDDOWN_DIR) -> Repo:
    """The repo thread planning ticks `root_id` from: every addressed subtree whose thread differs from the root's has
    its hand-down body. Pure: `repo` is not changed, and every other subtree is the same object."""
    root_thread, placed = threads(repo, root_id, address)
    swapped = {name: handdown_subtree(repo, name, handdown) for name, thread in placed.items()
               if name in ADDRESSED and thread is not None and thread != root_thread}
    return Repo(root=repo.root, leaves=repo.leaves, subtrees={**repo.subtrees, **swapped})


def control_repo(repo: Repo, control_tree: str | Path = CONTROL_TREE_FILE) -> Repo:
    """The repo thread control ticks ControlTree from: the description as it is (ControlTree calls the real five),
    plus ControlTree itself, read from its own home (ruling C3: not a repo tree). Pure: every other subtree is the
    same object."""
    control = _subtree_file(repo, Path(control_tree), CONTROL_TREE)
    return Repo(root=repo.root, leaves=repo.leaves, subtrees={**repo.subtrees, CONTROL_TREE: control})


def planning_folder(repo_root: str | Path, root_id: str, out_dir: str | Path, address: dict | None = None, *,
                    handdown: str | Path = HANDDOWN_DIR) -> Path:
    """`planning_repo` as a folder, for a planning tree ticked by BehaviorTree.CPP (which reads files): links to every
    leaf and tree of `repo_root`, with the swapped subtrees' files replaced by their hand-down bodies."""
    repo_root, out_dir = Path(repo_root).resolve(), Path(out_dir)
    repo = Repo.load(repo_root)
    planning = planning_repo(repo, root_id, address, handdown=handdown)
    swapped = {name for name in repo.subtrees if planning.subtrees[name] is not repo.subtrees[name]}
    files = [repo_root / leaf.file for leaf in repo.leaves.values()]
    files += [repo_root / tree.file for name, tree in repo.subtrees.items() if name not in swapped]
    for path in files:
        target = out_dir / path.relative_to(repo_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.symlink(path, target)
    for name in swapped:
        target = out_dir / repo.subtrees[name].file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((Path(handdown) / f"{name}.xml").read_text())
    return out_dir


# ------------------------------------------------------------------------------------------------ the hand-down bodies


def body_ports(repo: Repo, name: str) -> dict[str, dict]:
    """The ports the hand-down body of `name` declares: its subtree's model, then its planning-only ports
    (`BODY_PLANNING_PORTS`) as the HandDown leaf declares them."""
    leaf = repo.leaves.get(f"HandDown{name}")
    extra = {port: (leaf.ports.get(port, {}) if leaf is not None else {}) for port in BODY_PLANNING_PORTS.get(name, ())}
    return {**repo.subtrees[name].ports, **extra}


def handdown_text(repo: Repo, name: str) -> str:
    """The hand-down body file of addressed subtree `name`, generated from its model and its HandDown leaf."""
    leaf = repo.leaves[f"HandDown{name}"]
    ports = body_ports(repo, name)
    remaps = " ".join(f"{port}={quoteattr('{' + port + '}')}" for port in ports)

    def port_lines(declared: dict, indent: str) -> list[str]:
        lines = []
        for port, spec in declared.items():
            direction = spec.get("direction", "input")
            attrs = f"name={quoteattr(port)} type={quoteattr(str(spec.get('type', '')))}"
            if spec.get("default") not in (None, ""):
                attrs += f" default={quoteattr(str(spec['default']))}"
            lines.append(f"{indent}<{direction}_port {attrs}>{escape(spec.get('description', ''))}</{direction}_port>")
        return lines

    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- The planning thread's body of {name}: thread control ticks the subtree itself (ControlTree), and this",
        "     leaf hands the call site's ports down and mirrors its answer (TWO_LOOPS.md 2.1). Generated from the",
        "     subtree's model by tasks/two_loops.py (its write command); never edited by hand. -->",
        '<root BTCPP_format="4">',
        f'  <BehaviorTree ID="{name}">',
        f"    <HandDown{name} {remaps}/>",
        "  </BehaviorTree>",
        "  <TreeNodesModel>",
        f'    <Action ID="HandDown{name}" _mock_duration_ms="0">',
        *port_lines(leaf.ports, "      "),
        "    </Action>",
        f'    <SubTree ID="{name}">',
        *port_lines(ports, "      "),
        "    </SubTree>",
        "  </TreeNodesModel>",
        "</root>",
        "",
    ])


# ------------------------------------------------------------------------------------------------ the check


def _flow(root, board: Blackboard) -> tuple[dict, dict, list]:
    """({root key: [who writes it]}, {root key: [who reads it]}, [every leaf node]) of a built tree."""
    writes: dict[str, list[str]] = {}
    reads: dict[str, list[str]] = {}
    leaves = []

    def at_root(node, key: str | None) -> str | None:
        if key is None:
            return None
        home, name = node.board.home(key)
        return name if home is board else None

    def note(table: dict, key: str | None, who: str) -> None:
        if key is not None:
            table.setdefault(key, []).append(who)

    def walk(node) -> None:
        if node.leaf is not None:
            leaves.append(node)
            for port, spec in node.leaf.ports.items():
                direction = spec.get("direction", "input")
                if direction in ("output", "inout"):
                    note(writes, at_root(node, node.outputs.get(port)), f"{node.leaf.id} at {node.path}")
                if direction != "output":
                    note(reads, at_root(node, key_of(node.attrs.get(port, spec.get("default")))),
                         f"{node.leaf.id} at {node.path}")
        elif node.tag == "SetBlackboard":
            target = node.attrs.get("output_key", "")
            if key_of(target) is None:
                note(writes, at_root(node, target), f"SetBlackboard at {node.path}")
            note(reads, at_root(node, key_of(node.attrs.get("value"))), f"SetBlackboard at {node.path}")
        elif node.tag == "UnsetBlackboard":
            # an erase writes the entry, and only the node's OWN blackboard's (robot_bt engine.py: never through a
            # remap), so it counts when the node sits in the root's own tree
            if node.board is board:
                note(writes, node.attrs.get("key"), f"UnsetBlackboard at {node.path}")
        for child in node.children:
            walk(child)

    walk(root)
    return writes, reads, leaves


def problems(repo: Repo, root_id: str, address: dict | None = None, wiring=None, *,
             handdown: str | Path = HANDDOWN_DIR, control_tree: str | Path = CONTROL_TREE_FILE) -> list[str]:
    """Every reason the split of `root_id` does not fit (empty: it fits). TWO_LOOPS.md 2.4."""
    found: list[str] = []
    regenerate = "run python -m robot_skills.tasks.two_loops --write"
    # 1. each hand-down body has its subtree's ports, one for one, then its planning-only ports (R24)
    for name in ADDRESSED:
        model = repo.subtrees[name].ports
        own = BODY_PLANNING_PORTS.get(name, ())
        try:
            body = handdown_subtree(repo, name, handdown)
        except (OSError, ET.ParseError, SplitRefused) as error:
            found.append(f"the hand-down body of {name} cannot be read ({error}): {regenerate}")
            continue
        declared = {port: spec.get("direction") for port, spec in body.ports.items()}
        wanted = {port: spec.get("direction") for port, spec in body_ports(repo, name).items()}
        if declared != wanted or dict(body.element.attrib) != {port: "{" + port + "}" for port in [*model, *own]}:
            found.append(f"the hand-down body {body.file} of {name} has ports {sorted(declared)}, {name}'s model "
                         f"and its planning-only ports {sorted(wanted)}: {regenerate}")
        leaf = repo.leaves.get(f"HandDown{name}")
        if leaf is None or list(leaf.ports) != [*model, *own]:
            found.append(f"the leaf HandDown{name} must have {name}'s ports in its order, then its planning-only "
                         f"ports: {[*model, *own]}")
    # 2. ControlTree: one row per addressed subtree, every port by the one name rule
    try:
        control_side = control_repo(repo, control_tree)
    except (OSError, ET.ParseError, SplitRefused) as error:
        found.append(f"there is no {CONTROL_TREE} to read at {control_tree} ({error}): thread control has nothing to tick")
        return found
    control = control_side.subtrees[CONTROL_TREE]
    calls = {node.get("ID"): node for node in control.element.iter("SubTree")}
    for name in ADDRESSED:
        call = calls.get(name)
        if call is None:
            found.append(f"{CONTROL_TREE} has no row calling {name}")
            continue
        model = repo.subtrees[name].ports
        for port in model:
            wanted = "{" + (port if port in CONTROL_PORTS else down_key(name, port)) + "}"
            if call.get(port) != wanted:
                found.append(f"{CONTROL_TREE}'s row {name}: port {port} is {call.get(port)!r}, expected {wanted} "
                             f"(bt_handoff.down_key)")
        extra = sorted(set(call.attrib) - set(model) - {"ID", "name"})
        if extra:
            found.append(f"{CONTROL_TREE}'s row {name} gives {extra}, which {name}'s model does not declare")
    # 3. who writes and reads what, on each thread
    planning = planning_repo(repo, root_id, address, handdown=handdown)
    planning_board, control_board = Blackboard(), Blackboard()
    try:
        planning_writes, planning_reads, planning_leaves = _flow(
            TreeBuilder(planning, planning_board).build(root_id), planning_board)
        control_writes, control_reads, _ = _flow(TreeBuilder(control_side, control_board).build(CONTROL_TREE),
                                                 control_board)
    except Exception as error:  # a tree that does not build cannot be split
        found.append(f"a tree does not build: {type(error).__name__}: {error}")
        return found
    for node in planning_leaves:
        used = sorted(set(getattr(node.leaf.module, "USES", ())) & set(CONTROL_ONLY_PARTS))
        if used:
            found.append(f"{node.leaf.id} at {node.path} runs on thread planning and uses {used}: only thread control "
                         f"reaches those parts")
    for key in sorted(set(planning_writes) & (set(control_writes) | set(UP_KEYS))):
        control_side = control_writes.get(key, ["the control period, through the up record"])
        found.append(f"{key!r} is written on both threads: control ({control_side[0]}) and planning "
                     f"({planning_writes[key][0]}); one writer per key")
    handed = {down_key(name, port) for name in ADDRESSED for port in repo.subtrees[name].ports} | {
        f"{name}_due" for name in ADDRESSED}
    for key in sorted((set(control_reads) | set(control_writes)) & set(PLANNING_ONLY)):
        found.append(f"{CONTROL_TREE} touches {key!r} ({(control_writes.get(key) or control_reads[key])[0]}), which is "
                     f"thread planning's only (TWO_LOOPS 2.4)")
    for key in sorted(set(control_reads) - set(control_writes) - set(CONTROL_OWN) - handed):
        found.append(f"{CONTROL_TREE} reads {key!r} ({control_reads[key][0]}), which the control loop neither "
                     f"publishes nor is handed down")
    mirrored = {f"HandDown{name}" for name in ADDRESSED}
    crossing = {key: [who for who in readers if who.split(" at ")[0] not in mirrored]
                for key, readers in planning_reads.items()}
    # the control blackboard's own keys: what its nodes write, what the control period writes, what is handed down
    # to it; the planning thread reads only what the up record carries (TWO_LOOPS 2.4: read across the cut by nobody)
    control_side_keys = set(control_writes) | set(CONTROL_OWN) | handed
    for key in sorted(key for key, readers in crossing.items() if readers and key in control_side_keys
                      and key not in UP_KEYS and key not in planning_writes):
        found.append(f"{crossing[key][0]} reads {key!r} on thread planning, which only thread control writes and the "
                     f"up record does not carry")
    # 4. the wiring the planning tree is given: a hand-off, and every part its leaves use
    if wiring is not None:
        if getattr(wiring, "handoff", None) is None:
            found.append("a two-loop cell binds a handoff in its wiring table")
        for node in planning_leaves:
            for part in getattr(node.leaf.module, "USES", ()):
                if part not in CONTROL_ONLY_PARTS and getattr(wiring, part, None) is None:
                    found.append(f"{node.leaf.id} at {node.path} uses {part!r}, which the wiring table does not bind")
    return found


def check(repo: Repo, root_id: str, address: dict | None = None, wiring=None, *,
          handdown: str | Path = HANDDOWN_DIR, control_tree: str | Path = CONTROL_TREE_FILE) -> None:
    """Refuse a split that does not fit (TWO_LOOPS.md 2.4): every reason in one SplitRefused."""
    found = problems(repo, root_id, address, wiring, handdown=handdown, control_tree=control_tree)
    if found:
        raise SplitRefused(f"the two-loop split of {root_id} does not fit:\n- " + "\n- ".join(found))


# ------------------------------------------------------------------------------------------------ the data file


def _call_sites(repo: Repo, name: str) -> tuple[list[str], str]:
    """(file:line of every call site of `name` in the trees, ControlTree's row for it), from the files' text."""
    sites, row = [], ""
    marker = f'<SubTree ID="{name}"'
    for tree in sorted(repo.subtrees.values(), key=lambda tree: tree.file):
        text = (Path(repo.root) / tree.file).read_text()
        body = text.split("<TreeNodesModel>")[0]
        for number, line in enumerate(body.splitlines(), start=1):
            if marker in line:
                where = f"{tree.file}:{number}"
                if tree.id == CONTROL_TREE:
                    row = where
                else:
                    sites.append(where)
    return sites, row


def _fields(record: type, ports_of: dict[str, list[str]], loop_values: set[str]) -> list[dict]:
    hints = typing.get_type_hints(record, vars(bt_types))
    rows = []
    for field in dataclasses.fields(record):
        kind = "loop_value" if field.name in loop_values else "call_site_port"
        row = {"name": field.name, "type": _type_name(hints[field.name]), "kind": kind}
        if kind == "call_site_port":
            row["ports"] = ports_of[field.name]
        rows.append(row)
    return rows


def _type_name(hint) -> str:
    text = str(hint) if not isinstance(hint, type) else hint.__name__
    for prefix in ("robot_skills.pick_loop.bt_types.", "typing.", "collections.abc."):
        text = text.replace(prefix, "")
    return text


def manifest(repo: Repo) -> dict:
    """The hand-off as data: the five control-addressed subtrees (call sites, ports by direction, which go down), and
    the DOWN (HandedDown) and UP (ReportedUp) fields with their types, each a call-site port or the loop's own value."""
    subtrees = {}
    with_control_tree = control_repo(repo)
    for name in ADDRESSED:
        ports = repo.subtrees[name].ports
        sites, row = _call_sites(with_control_tree, name)
        by_direction = {direction: [port for port, spec in ports.items() if spec.get("direction") == direction]
                        for direction in ("input", "inout", "output")}
        subtrees[name] = {
            "thread": CONTROL, "call_sites": sites, "control_tree_row": row, "ports": by_direction,
            "handed_down": [port for port in ports if port not in CONTROL_PORTS],
            "control_published": [port for port in ports if port in CONTROL_PORTS],
            "down_keys": {port: down_key(name, port) for port in ports if port not in CONTROL_PORTS},
        }
    one_shot_ports = [f"{name}.{port}" for name in ADDRESSED[1:] for port in subtrees[name]["handed_down"]]
    down_ports = {"execute": [f"{ADDRESSED[0]}.{port}" for port in subtrees[ADDRESSED[0]]["handed_down"]],
                  "one_shots": one_shot_ports}
    up_ports = {port: [f"{name}.{port}" for name in ADDRESSED if port in repo.subtrees[name].ports]
                for port in CONTROL_PORTS}
    up_ports["answers"] = [f"{name}.submission" for name in ADDRESSED if "submission" in repo.subtrees[name].ports]
    down_loop = {"stamp_s", "tick", "stopping", "camera_trigger", "cleared_faults"}
    up_loop = {"period", "stamp_s", "faults", "writes_refused", "stop_requested", "stop_reason", "photos",
               "planning_stalled"}
    return {
        "generated_by": "python -m robot_skills.tasks.two_loops --write",
        "contract": "TWO_LOOPS.md (2026-12-02, round 2)",
        "down_key": down_key("<subtree>", "<port>"),
        "subtrees": subtrees,
        "down": {"type": "HandedDown", "writer": PLANNING, "fields": _fields(bt_types.HandedDown, down_ports, down_loop)},
        "up": {"type": "ReportedUp", "writer": CONTROL, "fields": _fields(bt_types.ReportedUp, up_ports, up_loop)},
    }


def generated(repo: Repo) -> dict[Path, str]:
    """{file: the text the code generates for it}: the hand-down bodies, ControlTree with its model in sync (robot_bt's
    model writer; `robot_bt models` does not see ControlTree, which is not a repo tree), and the data file."""
    outputs = {HANDDOWN_DIR / f"{name}.xml": handdown_text(repo, name) for name in ADDRESSED}
    outputs[CONTROL_TREE_FILE] = synced_text(control_repo(repo), CONTROL_TREE)
    outputs[MANIFEST] = json.dumps(manifest(repo), indent=2) + "\n"
    return outputs


def write(repo: Repo) -> list[Path]:
    """Write the hand-down bodies, ControlTree's model and the data file from the code; returns the files that
    changed."""
    changed = []
    HANDDOWN_DIR.mkdir(parents=True, exist_ok=True)
    for path, text in generated(repo).items():
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
            changed.append(path)
    return changed


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    repo = Repo.load(HERE.parent)
    if "--write" in argv:
        for path in write(repo):
            print(f"updated {path.relative_to(HERE.parent)}")
        return 0
    stale = [path for path, text in generated(repo).items() if not path.exists() or path.read_text() != text]
    for path in stale:
        print(f"stale: {path.relative_to(HERE.parent)}")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ADDRESSED", "CONTROL_TREE", "CONTROL_TREE_FILE", "HANDDOWN_DIR", "MANIFEST", "SplitRefused", "UP_KEYS",
           "BODY_PLANNING_PORTS", "PLANNING_ONLY", "body_ports",
           "check", "control_repo", "generated", "handdown_subtree", "handdown_text", "manifest", "planning_folder",
           "planning_repo", "problems", "threads", "write"]
