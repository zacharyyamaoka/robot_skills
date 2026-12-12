"""two_loops' split check and robot_bt's hand-written engine (robot_bt_agent/feedback/2026-12-02-the-tree-engine-is-not-
ours-to-hand-roll.md): which caller still needs engine.py, and for what.

`two_loops.problems` does not tick a tree: it reads, per thread, which root blackboard key each node writes and reads
(a leaf's output port through its SubTree remaps, SetBlackboard's output_key, UnsetBlackboard's key on the node's own
scope), from `robot_bt.engine.TreeBuilder`'s built nodes and their scopes (`node.board.home(key)`). Stock
BehaviorTree.CPP resolves the same thing (TreeNode::getRemappedKey, the entry a port lands on), but robot_bt exposes it
only privately and only for host leaves (cpp_controller `_check_types`: `_host.port_key` + `rbt_node_entry`), not for
stock SetBlackboard / UnsetBlackboard nodes. Until a public "which root entry does each port of each node of a built
C++ tree land on" exists, the check keeps engine.py's static build; the test below goes red (XPASS) the day it does
not need it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("robot_bt", reason="robot_bt builds the trees")

import robot_bt.engine  # noqa: E402
from robot_behaviour_tree.repo import Repo  # noqa: E402

import robot_skills  # noqa: E402
from robot_skills.tasks import two_loops  # noqa: E402

PACKAGE = Path(robot_skills.__file__).resolve().parent


def test_the_check_passes_today():
    two_loops.check(Repo.load(PACKAGE), "PickLoopSequential")


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="two_loops.problems reads blackboard scopes off engine.TreeBuilder's nodes; stock exposes "
                          "port->root-entry resolution only privately and only for host leaves")
def test_gap_the_check_needs_no_hand_written_engine(monkeypatch):
    def refused(*_args, **_kwargs):
        raise AssertionError("two_loops built a tree with robot_bt.engine.TreeBuilder")

    monkeypatch.setattr(two_loops, "TreeBuilder", refused)
    monkeypatch.setattr(robot_bt.engine, "TreeBuilder", refused)
    found = two_loops.problems(Repo.load(PACKAGE), "PickLoopSequential")
    assert not any("does not build" in line for line in found), found
