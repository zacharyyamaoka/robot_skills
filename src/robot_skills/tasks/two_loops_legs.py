"""Leg level of the two loops: thread control's own body of ExecuteGraspMotion, which commands an attempt ONE LEG AT A
TIME - each motion leg submitted to the controller by the control tree, the claw's close and release run as the control
tree's own action nodes - instead of submitting one whole pick and waiting on it.

    repo = Repo.load(two_loops.HERE.parent)
    control = leg_control_repo(repo)                      # ControlTree as it is, ExecuteGraspMotion's body swapped
    check_legs(repo, "PickLoopConcurrent", address, wiring)  # two_loops.check, then the same rules on the leg body

What changes and what does not (the frozen contract, TWO_LOOPS.md and the lane brief of 2026-12-06):
- ControlTree.xml, the PickLoop* roots, their port names and blackboard keys, the hand-off (bt_handoff.Handoff) and the
  planning side are untouched. The ControlTree row still calls `<SubTree ID="ExecuteGraspMotion">` with the same ports
  (`two_loops.check`'s row rule); only the BODY thread control ticks for it is this file's
  `two_loops/legs/ExecuteGraspMotion.xml`, swapped in exactly as `planning_repo` swaps the planning side's hand-down
  bodies. Its model is ExecuteGraspMotion's, port for port (`check_legs` refuses one that differs).
- The legs travel down inside the bundle: the primary's trajectory carries them (``legs``: a tuple of leg trajectories,
  each with ``role``, ``kind`` - "motion", "hold", "close" or "release" - and ``when`` - "always", "held" or "empty").
  The control tree picks the next one (`next_leg`) from what the controller reports done and, after the close, from this
  period's grasp verdict, and submits it.
- The leaves are new files under `two_loops/legs/nodes/` (a folder the repo loader never scans, as ControlTree's own
  home: ruling C3), loaded only into the leg-level control repo.

WHY (Zach's end state, 2026-12-06: one pick program whose only sim / real difference is the robot_msgs
HardwareInterface; the owner's brief for lane 5 v2): at attempt level the control tree waits while a whole attempt plays,
so a stop, a fault or a decision cannot reach the arm between the close and the park. Commanded leg by leg, every
command the controller turns into motion is one the control tree gave it, and a stop reaches the live leg within one
control period (`CancelLegOnStop`).
"""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from robot_bt.blackboard import Blackboard
from robot_bt.engine import TreeBuilder
from robot_bt.repo import Leaf, Repo

from robot_skills.tasks import two_loops

LEGS_DIR = two_loops.HERE / "two_loops" / "legs"
LEG_BODY_FILE = LEGS_DIR / "ExecuteGraspMotion.xml"
NODES_DIR = LEGS_DIR / "nodes"
BODY = "ExecuteGraspMotion"
LEG_KINDS = ("motion", "hold", "close", "release")
WHENS = ("always", "held", "empty", "refused")
#: The leaves the leg body must hold (`check_legs`): the control tree's own leg commands.
LEG_NODES = ("SubmitLeg", "CloseClaw", "ReleaseClaw", "CancelLegOnStop", "LegDone", "LegsLeft")


class LegsRefused(ValueError):
    """The leg-level body does not fit the description; every reason listed."""


# ------------------------------------------------------------------------------------------------ the next leg


def legs_of(plan: Any) -> tuple:
    """The bundle's legs: its primary trajectory's ``legs`` (empty for a bundle planned without legs)."""
    primary = getattr(plan, "primary", None)
    return tuple(getattr(getattr(primary, "trajectory", None), "legs", ()) or ())


def verdict_of(grasp_status: Any) -> str:
    """"held" or "empty" from a grasp verdict (bt_functions.is_held: no status is held)."""
    from robot_skills.pick_loop import bt_functions as rules

    return "held" if rules.is_held(grasp_status) else "empty"


def next_leg(legs: Sequence[Any], done: Iterable[str], live: str, grasp_status: Any, *, refused: Any = "") -> Any | None:
    """The leg to command now, or None: nothing while a leg is live; else the first leg not done whose ``when`` is
    "always", or - once the close is done - matches this period's grasp verdict. Legs are in the order they fly; a
    branch leg ("held" / "empty") lies after the close.

    ``refused`` is the controller's branch for the attempt: "" (none), "refused" (a gate refused the attempt before
    its close: only the "refused" legs fly - the leg home), "cancelled" (a stop cancelled the rest: nothing)."""
    if live or refused == "cancelled":
        return None
    done = set(done)
    if refused:
        return next((leg for leg in legs if getattr(leg, "when", "") == "refused" and getattr(leg, "role", "") not in done), None)
    closed = any(getattr(leg, "kind", "") == "close" and getattr(leg, "role", "") in done for leg in legs)
    # a branch once taken is kept: the verdict after the close picks it, a later verdict (held at the top, or not) never switches it
    taken = next((getattr(leg, "when", "") for leg in legs if getattr(leg, "role", "") in done and getattr(leg, "when", "") in ("held", "empty")), None)
    verdict = taken or (verdict_of(grasp_status) if closed else None)
    for leg in legs:
        role, when = getattr(leg, "role", ""), getattr(leg, "when", "always")
        if role in done:
            continue
        if when == "always":
            return leg
        if verdict is not None and when == verdict:
            return leg
    return None


# ------------------------------------------------------------------------------------------------ the repos


def load_nodes(repo: Repo, nodes_dir: str | Path = NODES_DIR) -> dict[str, Leaf]:
    """The leg body's leaves (one .py per leaf, robot_bt's leaf format) from `nodes_dir`, by id."""
    from robot_bt.repo import _load_leaf

    nodes_dir = Path(nodes_dir)
    root = Path(repo.root).resolve()
    out: dict[str, Leaf] = {}
    for path in sorted(nodes_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            leaf = _load_leaf(root, path.resolve())
        except ValueError:  # a nodes folder outside the repo: loaded by file, named by its stem
            spec = importlib.util.spec_from_file_location(f"robot_skills_leg_node_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            leaf = Leaf(id=module.ID, kind=module.KIND, file=str(path), doc=(module.__doc__ or "").strip(),
                        ports=dict(getattr(module, "PORTS", {})), mock_duration_s=float(getattr(module, "MOCK_DURATION_S", 0.0)),
                        module=module)
        if leaf.id in repo.leaves or leaf.id in out:
            raise LegsRefused(f"{path}: leaf id {leaf.id!r} is defined already")
        out[leaf.id] = leaf
    return out


def leg_control_repo(repo: Repo, *, control_tree: str | Path = two_loops.CONTROL_TREE_FILE,
                     body: str | Path = LEG_BODY_FILE, nodes_dir: str | Path = NODES_DIR) -> Repo:
    """The repo thread control ticks ControlTree from at leg level: `two_loops.control_repo` with ExecuteGraspMotion's
    body swapped for the leg body and the leg leaves added. Pure: `repo` is not changed."""
    control = two_loops.control_repo(repo, control_tree)
    swapped = two_loops._subtree_file(repo, Path(body), BODY)
    return Repo(root=control.root, leaves={**control.leaves, **load_nodes(repo, nodes_dir)},
                subtrees={**control.subtrees, BODY: swapped})


def problems(repo: Repo, root_id: str, address: dict | None = None, wiring: Any = None, *,
             body: str | Path = LEG_BODY_FILE, nodes_dir: str | Path = NODES_DIR) -> list[str]:
    """Every reason the leg-level split does not fit: `two_loops.problems` first (the frozen split), then the leg
    body's own rules - its model is ExecuteGraspMotion's port for port, it holds every leg node, it builds, and it
    writes no key the planning side writes or that is the planning side's only."""
    found = list(two_loops.problems(repo, root_id, address, wiring))
    try:
        legs = leg_control_repo(repo, body=body, nodes_dir=nodes_dir)
    except (OSError, ET.ParseError, two_loops.SplitRefused, LegsRefused) as error:
        return [*found, f"the leg body cannot be read: {error}"]
    model = repo.subtrees[BODY].ports
    swapped = legs.subtrees[BODY].ports
    if {port: spec.get("direction") for port, spec in swapped.items()} != {port: spec.get("direction") for port, spec in model.items()}:
        found.append(f"the leg body's model {sorted(swapped)} is not {BODY}'s {sorted(model)}: same ports, same directions")
    leaf_ids = {node.get("ID") or node.tag for node in legs.subtrees[BODY].element.iter()} | {
        node.tag for node in legs.subtrees[BODY].element.iter()}
    missing = [name for name in LEG_NODES if name not in leaf_ids]
    if missing:
        found.append(f"the leg body holds no {missing}: the control tree's own leg commands")
    board = Blackboard()
    try:
        writes, reads, _ = two_loops._flow(TreeBuilder(legs, board).build(two_loops.CONTROL_TREE), board)
    except Exception as error:  # noqa: BLE001 - a tree that does not build cannot run
        return [*found, f"the leg-level ControlTree does not build: {type(error).__name__}: {error}"]
    planning = two_loops.planning_repo(repo, root_id, address)
    planning_board = Blackboard()
    planning_writes, _, _ = two_loops._flow(TreeBuilder(planning, planning_board).build(root_id), planning_board)
    for key in sorted(set(writes) & (set(planning_writes) | set(two_loops.UP_KEYS)) - set(two_loops.CONTROL_OWN)):
        if key in two_loops.UP_KEYS and key in ("executing", "outcome", "attempt"):
            continue  # the controller's and the latch's: ExecuteGraspMotion writes them on thread control as it did
        found.append(f"the leg body writes {key!r} ({writes[key][0]}), which thread planning writes: one writer per key")
    for key in sorted((set(writes) | set(reads)) & set(two_loops.PLANNING_ONLY)):
        found.append(f"the leg body touches {key!r}, which is thread planning's only")
    return found


def check_legs(repo: Repo, root_id: str, address: dict | None = None, wiring: Any = None, **kwargs: Any) -> None:
    found = problems(repo, root_id, address, wiring, **kwargs)
    if found:
        raise LegsRefused(f"the leg-level split of {root_id} does not fit:\n- " + "\n- ".join(found))


__all__ = ["BODY", "LEG_BODY_FILE", "LEG_KINDS", "LEG_NODES", "LegsRefused", "NODES_DIR", "WHENS", "check_legs",
           "leg_control_repo", "legs_of", "load_nodes", "next_leg", "problems", "verdict_of"]
