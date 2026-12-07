"""Leg level of the two loops (tasks/two_loops_legs.py, lane tree-leg-executor-v2, 2026-12-06): thread control's own body of
ExecuteGraspMotion commands an attempt leg by leg; ControlTree, the roots, the hand-off and the planning side are untouched.

- the leg body fits the split on all three roots, its model is ExecuteGraspMotion's, and it holds the control tree's leg commands;
- `next_leg`: nothing while a leg is live; legs in order; after the close the grasp verdict picks the branch; a refused gate flies only
  its leg home; a cancelled attempt nothing;
- the leaves on a stand-in controller: SubmitLeg submits only motion / hold legs, CloseClaw only the close, ReleaseClaw only the release,
  CancelLegOnStop cancels only when the loop asked the controller to stop, LegDone answers on the leg that owns the point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from robot_bt.repo import Repo
from robot_skills.tasks import two_loops

two_loops_legs = pytest.importorskip("robot_skills.tasks.two_loops_legs")

ROOTS = ("PickLoopSequential", "PickLoopContingent", "PickLoopConcurrent")


@dataclass(frozen=True)
class FakeLeg:
    role: str
    kind: str
    when: str = "always"
    point: str = ""


LEGS = (FakeLeg("park->hover", "motion"), FakeLeg("hover->grasp", "motion"), FakeLeg("close", "close", point="bottom"),
        FakeLeg("grasp->lift", "motion", "held", "top"), FakeLeg("release", "release", "held", "release"),
        FakeLeg("lift->park", "motion", "held"), FakeLeg("release (missed)", "release", "empty"),
        FakeLeg("grasp->retreat", "motion", "empty"), FakeLeg("hover->park (refused)", "motion", "refused", "refused"))
HELD, EMPTY = SimpleNamespace(state="held"), SimpleNamespace(state="empty")


@pytest.fixture(scope="module")
def repo():
    return Repo.load(two_loops.HERE.parent)


@pytest.mark.parametrize("root", ROOTS)
def test_the_leg_body_fits_the_split(repo, root):
    assert two_loops_legs.problems(repo, root, {root: {"thread": "planning"}}) == []


def test_the_leg_body_has_executegraspmotions_model_and_the_leg_commands(repo):
    control = two_loops_legs.leg_control_repo(repo)
    body = control.subtrees["ExecuteGraspMotion"]
    assert {p: s.get("direction") for p, s in body.ports.items()} == {p: s.get("direction") for p, s in repo.subtrees["ExecuteGraspMotion"].ports.items()}
    tags = {node.tag for node in body.element.iter()}
    assert set(two_loops_legs.LEG_NODES) <= tags
    assert control.subtrees[two_loops.CONTROL_TREE].file == repo.subtrees.get(two_loops.CONTROL_TREE, control.subtrees[two_loops.CONTROL_TREE]).file
    assert "SubmitLeg" not in repo.leaves  # the repo itself is unchanged: the leaves live with the leg body only


def test_next_leg_in_order_branch_after_the_close_refused_and_cancelled():
    nxt = two_loops_legs.next_leg
    assert nxt(LEGS, (), "", None).role == "park->hover"
    assert nxt(LEGS, ("park->hover",), "hover->grasp", None) is None
    assert nxt(LEGS, ("park->hover", "hover->grasp"), "", HELD).role == "close"
    done = ("park->hover", "hover->grasp", "close")
    assert nxt(LEGS, done, "", HELD).role == "grasp->lift"
    assert nxt(LEGS, done, "", EMPTY).role == "release (missed)"
    assert nxt(LEGS, (*done, "release (missed)"), "", EMPTY).role == "grasp->retreat"
    assert nxt(LEGS, (*done, "grasp->lift"), "", EMPTY).role == "release"  # dropped in the lift: the held branch goes on, never switches
    assert nxt(LEGS, ("park->hover",), "", None, refused="refused").role == "hover->park (refused)"
    assert nxt(LEGS, ("park->hover",), "", None, refused="cancelled") is None


@dataclass
class StandIn:
    done: tuple = ()
    live: str = ""
    branch: str = ""
    stop_requested: str = ""
    submitted: list = field(default_factory=list)
    cancelled: list = field(default_factory=list)

    def leg_state(self, name):
        return self.done, self.live, self.branch

    def submit(self, trajectory, *, at_s=None, name="", measured=None):
        self.submitted.append((name, trajectory.role))
        return SimpleNamespace(accepted=True, reason="", detail="", at_s=at_s, replaced="")

    def cancel_legs(self, name, reason):
        self.cancelled.append((name, reason))
        return True


def _plan():
    return SimpleNamespace(primary=SimpleNamespace(name="pick-1", trajectory=SimpleNamespace(legs=LEGS)))


def _tick(repo, leaf_id, controller, **params):
    leaf = two_loops_legs.load_nodes(repo)[leaf_id]
    result = leaf.module.tick({}, {"robot": SimpleNamespace(jtc=controller), "plan": _plan(), "now_s": 0.0, **params})
    return result if isinstance(result, str) else result[0]


def test_the_leaves_command_only_their_kind_of_leg(repo):
    at_close = StandIn(done=("park->hover", "hover->grasp"))
    assert _tick(repo, "SubmitLeg", at_close, grasp_status=HELD) == "SUCCESS" and at_close.submitted == []
    assert _tick(repo, "CloseClaw", at_close, grasp_status=HELD) == "SUCCESS" and at_close.submitted == [("pick-1", "close")]
    held = StandIn(done=("park->hover", "hover->grasp", "close", "grasp->lift"))
    assert _tick(repo, "ReleaseClaw", held, grasp_status=HELD) == "SUCCESS" and held.submitted == [("pick-1", "release")]
    start = StandIn()
    assert _tick(repo, "SubmitLeg", start, grasp_status=None) == "SUCCESS" and start.submitted == [("pick-1", "park->hover")]


def test_cancel_only_on_a_stop_and_legdone_on_the_owning_leg(repo):
    quiet, asked = StandIn(live="hover->grasp"), StandIn(live="hover->grasp", stop_requested="stop file")
    assert _tick(repo, "CancelLegOnStop", quiet) == "FAILURE" and quiet.cancelled == []
    assert _tick(repo, "CancelLegOnStop", asked) == "SUCCESS" and asked.cancelled == [("pick-1", "stop file")]
    assert _tick(repo, "LegDone", StandIn(done=("park->hover", "hover->grasp", "close")), point="bottom") == "SUCCESS"
    assert _tick(repo, "LegDone", StandIn(done=("park->hover", "hover->grasp")), point="bottom") == "FAILURE"
