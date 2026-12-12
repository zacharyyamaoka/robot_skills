"""S4 and R2 accept a VERIFIED empty home for a joint its deployment declares free (draft, docs/peps: free-joint empty home).

Zach's rule (2026-11-29, bam_ws memory feedback-deployment-folder-specific-only; the One Dof Test Rack's config/homing.py):
"the homing for a free joint with no load should just be empty/void as its symmetrical so anything can be the home" -
no skill, no define, no limp hold. So a free joint passes S4 (homes repeatably) and counts READY for R2 when five empty-home
calls each sent no command, wrote no define and left the reference where it was. Every way that can lie is a must-fail here;
a joint NOT declared free still needs a real home.
"""

from __future__ import annotations

import pytest

from robot_skills.tasks.acceptance import gates as G
from robot_skills.tasks.acceptance.empty_home import REQUIRED_CALLS, EmptyHomeCall, empty_home_verdict, station_ready
from robot_skills.tasks.acceptance.tree import all_model_xml

CLEAN = EmptyHomeCall(commands_sent=0, defines=0, reference_before=0.25, reference_after=0.25)


def five(**change) -> list[EmptyHomeCall]:
    """Five clean empty-home calls; `change` alters the third (one bad call among good ones must still fail)."""
    calls = [CLEAN] * REQUIRED_CALLS
    if change:
        calls[2] = EmptyHomeCall(**{**CLEAN.__dict__, **change})
    return calls


def test_five_matches_s4s_five_homes():
    assert REQUIRED_CALLS == 5
    assert "5 homes" in next(g for g in G.SERVO if g.id == "S4").title


def test_verified_empty_home_passes_s4_and_counts_ready():
    verdict = empty_home_verdict(declared_free=True, plan=None, calls=five())
    assert verdict["status"] == "pass", verdict
    assert verdict["evidence"]["calls"] == REQUIRED_CALLS
    assert {m["name"] for m in verdict["measurements"]} >= {"commands_sent", "defines", "reference_changed"}
    assert all(m["outcome"] == "pass" for m in verdict["measurements"])
    assert station_ready(declared_free=True, homed=False, empty_home=verdict) is True


def test_none_is_the_only_empty_plan():
    """config/homing.py's free joint maps to None; robot_msgs refuses a JointCommandSequence with no steps, so any
    sequence at all is a plan (and fails, below)."""
    from robot_msgs.control import JointCommandSequence

    with pytest.raises(ValueError):
        JointCommandSequence(name="nothing", steps=[])


@pytest.mark.parametrize("fault", [{"commands_sent": 1}, {"defines": 1}, {"reference_after": 0.2500001},
                                   {"reference_after": float("nan")}],
                         ids=["injected command", "injected define", "changed reference", "unreadable reference"])
def test_must_fail_injected_faults_turn_s4_and_r2_red(fault):
    verdict = empty_home_verdict(declared_free=True, plan=None, calls=five(**fault))
    assert verdict["status"] == "fail", verdict
    assert station_ready(declared_free=True, homed=False, empty_home=verdict) is False


def test_must_fail_a_non_empty_plan_for_a_declared_free_joint():
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.helpers import limp

    plan = JointCommandSequence(name="a limp hold is still a plan", steps=[limp("wrist_free")])
    verdict = empty_home_verdict(declared_free=True, plan=plan, calls=five())
    assert verdict["status"] == "fail" and "plan" in verdict["evidence"]["reason"]
    assert station_ready(declared_free=True, homed=False, empty_home=verdict) is False


def test_fewer_than_five_calls_is_never_a_pass():
    assert empty_home_verdict(declared_free=True, plan=None, calls=())["status"] == "not_run"
    partial = empty_home_verdict(declared_free=True, plan=None, calls=five()[:4])
    assert partial["status"] == "partial"
    assert station_ready(declared_free=True, homed=False, empty_home=partial) is False


def test_a_joint_not_declared_free_still_needs_a_real_home():
    verdict = empty_home_verdict(declared_free=False, plan=None, calls=five())
    assert verdict["status"] == "fail" and "not declared free" in verdict["evidence"]["reason"]
    # R2 for a non-free station is exactly what it was: homed or not, an empty-home pass never stands in
    forged = {"status": "pass", "evidence": {}, "measurements": []}
    assert station_ready(declared_free=False, homed=False, empty_home=forged) is False
    assert station_ready(declared_free=False, homed=True, empty_home=None) is True
    assert station_ready(declared_free=False, homed=False, empty_home=None) is False


def test_a_free_joint_is_not_ready_without_the_evidence():
    assert station_ready(declared_free=True, homed=False, empty_home=None) is False


def test_s4_and_r2_name_the_empty_home_rule_without_touching_any_threshold():
    s4 = next(g for g in G.SERVO if g.id == "S4")
    r2 = next(g for g in G.PENDULUM_RACK if g.id == "R2")
    assert "empty_home" in s4.check and "empty_home" in r2.check
    assert "free" in s4.target and "free" in r2.target
    # the real-home rule and its numbers stay as they were
    assert "sigma of 5 homes <= STOP_ALLOCATION_MRAD[can id] (3.6 / 6.7 / 10 mrad)" in s4.target
    assert s4.budget_s == 150 and r2.budget_s == 600
    assert "every installed station READY" in r2.target


def test_trees_do_not_change():
    """The gate text is not in the trees (ids and budgets are): the committed trees stay byte for byte."""
    from pathlib import Path

    folder = Path(G.__file__).resolve().parent / "trees"
    for name, xml in all_model_xml().items():
        assert (folder / name).read_text() == xml, name
