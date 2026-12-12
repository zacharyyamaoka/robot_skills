"""`run_acceptance_test(deployment)`: tick a deployment's acceptance tree and save its `robot_acceptance/1` result.

    result = run_acceptance_test("pendulum_can11")             # mock: the tree on robot_bt's simulated clock
    result = run_acceptance_test(("pendulum_can11", "pendulum"), robot=ARM)   # real: ARM.run_gate(gate_id) per gate
    result.verdict, result.counts, result.save()

WHY this shape (Zach, Daily Note - Nov 30 2026: "result = run_acceptance_test(Deployment..)"). A mock run proves the
TREE (stage order, a red stage stops the run, every injected fault is caught, the time budget), never the robot: the
file says mode="mock" and Deployment DB shows it as "tree checked in mock, not run on the robot". On a robot, a gate
with no check or a driver without `run_gate` reports not_run, never pass.

robot_bt is imported lazily, so the gate data (gates.py, models.py) stays importable without it; tasks may import
robot_bt (tests/test_layers.py), and robot_bt no longer imports robot_skills. deployment_db is optional: when importable it supplies a deployment's rung; nothing here needs it.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

from dataclasses import replace

from . import links
from .gates import RUNGS
from .models import (BASE_MODEL, COMPOSITIONS, DEPLOYMENT_MODELS, MODELS, Node, default_node, model, ordered, plan,
                     slotted_node, walk)
from .slot_credit import credit
from .result import STAMP_FORMAT, AcceptanceResult, ChildResult, GateResult, load_latest, now_stamp, verdict_of
from .tree import generate, selected, tree_id

# Mock runs start from a robot left ready by its last PreflightCheck, so PreflightCheck runs nothing and the mock clock
# is the gates' budgets alone. WHY: "comes up from cold" is gate P2/A2/... itself on a robot, and robot_bt's own tests
# cover PreflightCheck from cold; here the tree is under test, and duration_s == the budgets of the gates that ran.
READY = {"calibrated": True, "homed": True, "warmed_up": True, "electrical_checked": True}


def _deployment_db_rung(deployment_id: str) -> str | None:
    try:
        from deployment_db.catalog_data import OVERLAYS  # optional: never a hard dependency
    except Exception:  # noqa: BLE001 - not installed, or it failed to import: fall back to what the caller gave
        return None
    overlay = OVERLAYS.get(deployment_id)
    return getattr(overlay, "rung", None)


def resolve(deployment, *, rung: str | None = None, model_name: str | None = None) -> Node:
    """A deployment's composition, with its unit's serial when Deployment DB's installs name one (see _resolve)."""
    node = _resolve(deployment, rung=rung, model_name=model_name)
    if node.unit is None:
        unit = links.unit_of(node.id)
        if unit is not None:
            node = replace(node, unit=unit)
    return node


def _resolve(deployment, *, rung: str | None = None, model_name: str | None = None) -> Node:
    """A deployment composition from: a Node; a Deployment DB record/overlay (has .rung, and .id); a
    (deployment_id, rung-or-model-or-record) pair; or a plain id string."""
    if isinstance(deployment, Node):
        return deployment
    deployment_id = None
    if isinstance(deployment, str):
        deployment_id = deployment
    elif isinstance(deployment, tuple) and len(deployment) == 2:
        deployment_id, second = deployment
        if isinstance(second, str):
            if second in MODELS and second not in RUNGS:
                model_name = model_name or second
            else:
                rung = rung or second
        else:
            rung = rung or getattr(second, "rung", None)
            model_name = model_name or getattr(second, "model", None)
    else:
        deployment_id = getattr(deployment, "id", None) or getattr(deployment, "deployment_id", None)
        rung = rung or getattr(deployment, "rung", None)
        model_name = model_name or getattr(deployment, "model", None)
    if not deployment_id:
        raise ValueError(f"cannot tell the deployment id of {deployment!r}: pass (deployment_id, rung)")
    if model_name is None and deployment_id in COMPOSITIONS and not links.slots_of(deployment_id):
        return COMPOSITIONS[deployment_id]
    model_name = model_name or DEPLOYMENT_MODELS.get(deployment_id)
    if model_name is None:
        rung = rung or _deployment_db_rung(deployment_id)
        if rung is None:
            raise ValueError(f"{deployment_id}: no rung known (pass --rung; deployment_db not importable or no row)")
        if rung not in BASE_MODEL:
            raise ValueError(f"{deployment_id}: rung {rung!r} not in {RUNGS}")
        model_name = BASE_MODEL[rung]
    if rung is not None and model(model_name).rung != rung:
        raise ValueError(f"{deployment_id}: model {model_name!r} is on rung {model(model_name).rung!r}, not {rung!r}")
    if links.slots_of(deployment_id):  # Linked Deployments: its children are its slots and the units in them
        return slotted_node(deployment_id, model_name)
    if deployment_id in COMPOSITIONS and COMPOSITIONS[deployment_id].model == model_name:
        return COMPOSITIONS[deployment_id]
    return default_node(deployment_id, model_name)


def _robot_bt_repo():
    """robot_skills' tree folder (skills/ tasks/ missions/: the leaves, PreflightCheck, RunGate, IsStageGreen), loaded by
    robot_bt. WHY the old name: tests and callers knew it as robot_bt's stock repo, which it was before 2026-12-01."""
    from robot_behaviour_tree.repo import Repo

    return Repo.load(Path(__file__).resolve().parents[2])


def _with_tree(repo, xml: str):
    from robot_behaviour_tree.repo import Repo, Subtree

    tree = ET.fromstring(xml).find("BehaviorTree")
    subtree = Subtree(id=tree.get("ID"), file="(generated by robot_skills.tasks.acceptance)", element=list(tree)[0])
    return Repo(root=repo.root, leaves=repo.leaves, subtrees={**repo.subtrees, subtree.id: subtree})


def _thaw(value):
    if hasattr(value, "items"):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(v) for v in value]
    return value


def _age_s(stamp: str) -> float | None:
    from datetime import UTC, datetime

    try:
        return time.time() - datetime.strptime(stamp, STAMP_FORMAT).replace(tzinfo=UTC).timestamp()
    except (TypeError, ValueError):
        return None


def _unit(robot) -> dict | None:
    """What the driver can say about the unit under test ({firmware, config_hash, station, serial}), else None."""
    describe = getattr(robot, "unit", None)
    if not callable(describe):
        return None
    try:
        return dict(describe() or {}) or None
    except Exception:  # noqa: BLE001 - not knowing the unit is null, not a failed test
        return None


def _iso_s(text: str) -> float | None:
    from datetime import UTC, datetime

    for fmt in (STAMP_FORMAT, "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC).timestamp()
        except (TypeError, ValueError):
            continue
    return None


def _trusted(mode: str) -> str | None:
    """The stored mode a run of `mode` may read a child's isolated gates from (None: any). WHY (2026-12-02, the first real
    run on the rack read the servo's MOCK S6-S9 as passes): a mock proves the tree, never the unit, so a real run reads only
    real results and a twin run only twin ones; a mock run reads anything (it proves nothing about the robot either way)."""
    return None if mode == "mock" else mode


def _through_slot(item, mode: str = "mock"):
    """A child's isolated gate read through its slot: the unit installed there now, that unit's newest result.

    not_run when the slot is empty or that unit has no stored result (a swapped-in unit never inherits its
    predecessor's green); stale when the result predates this install and the gate does not survive an install.
    A real (twin) run reads only the unit's real (twin) results."""
    install = links.unit_in(item.slot_parent, item.slot)
    where = {"slot": f"{item.slot_parent}:{item.slot}"}
    if install is None:
        return "not_run", {**where, "reason": "isolated: the slot is empty (no unit installed)"}, 0.0, (), False
    where.update({"serial": install.unit, "installed_at": install.installed_at})
    stored = links.latest_for_unit(install.unit, mode=_trusted(mode))
    match = next((g for g in stored.gates if g.id == item.source_id), None) if stored else None
    if match is None:
        why = (f"no stored {mode + ' ' if _trusted(mode) else ''}result for unit {install.unit}" if stored is None
               else f"{item.source_id} not in unit {install.unit}'s result")
        return "not_run", {**where, "reason": f"isolated: {why}"}, 0.0, (), False
    measured, installed = _iso_s(stored.stamp), _iso_s(install.installed_at)
    before = measured is not None and installed is not None and measured < installed
    stale = match.stale or (match.status == "pass" and before and not item.gate.survives_install)
    age = _age_s(stored.stamp)
    if match.status == "pass" and item.gate.valid_for_s is not None and age is not None and age > item.gate.valid_for_s:
        stale = True
    evidence = {**match.evidence, **where, "from": stored.deployment, "from_stamp": stored.stamp,
                "from_mode": stored.mode, "carried": "survives install" if item.gate.survives_install else
                ("measured after this install" if not before else "measured before this install: stale")}
    return match.status, evidence, match.duration_s, match.measurements, stale


def _slot_of(node, item) -> tuple[str, str] | None:
    """(parent, slot) a planned gate belongs to: the slot it is read through, or the slot its child fills; else None."""
    if item.slot:
        return item.slot_parent, item.slot
    child = next((c for c in node.children if c.slot and item.id.startswith(c.label + ".")), None)
    return (node.id, child.slot) if child else None


def _unit_of(node, robot) -> dict | None:
    """The unit under test: the driver's own words (real), else the serial Deployment DB's installs give it."""
    known = _unit(robot) if robot is not None else None
    if node.unit is None and known is None:
        return None
    return {"firmware": None, "config_hash": None, "station": node.slot or None, "serial": node.unit, **(known or {})}


def run_acceptance_test(deployment, *, robot=None, inject: Iterable[str] = (), save: bool = True,
                        rung: str | None = None, model_name: str | None = None, repo=None,
                        accepted_by: str | None = None, first_install: bool = False,
                        only: Iterable[str] = ()) -> AcceptanceResult:
    """Tick `deployment`'s acceptance tree once and return (and by default save) its result.

    robot=None: mock (gates pass unless their id is in `inject`). A robot: `robot.run_gate(gate_id)` per gate.
    A child's isolated gates are read from its stored latest.json (not_run when there is none; a pass older than the
    gate's valid_for_s is marked stale). `accepted_by` is the human sign-off a facility or a first install needs.

    `only`: a partial run that ticks just these gates (ids, or their tails: "S1" selects "servo.S1"); every other tree
    gate reads not_run, so a partial run is never green. WHY (2026-12-02, the rack's 3-lane push): the read-only gates
    (identity, health, the stamped state) run on the real rack while motion is scheduled elsewhere; the stages left
    out are not ticked at all, so a read-only selection never reaches PreflightCheck (which homes, and so moves)."""
    from robot_behaviour_tree.run import BehaviorTree
    from robot_msgs.behavior import BTState

    node = resolve(deployment, rung=rung, model_name=model_name)
    inject = tuple(inject)
    only = tuple(only)
    planned = ordered(plan(node))
    known = {p.id for p in planned}
    unknown = [g for g in inject if g not in known]
    if unknown:
        raise ValueError(f"{node.id}: cannot inject unknown gates {unknown}; its gates: {', '.join(sorted(known))}")
    unmatched = [name for name in only if not any(selected(p.id, (name,)) for p in planned if p.run == "tree")]
    if unmatched:
        raise ValueError(f"{node.id}: --only names no gate of its tree: {unmatched}")
    tid = tree_id(node.model)
    # WHY a driver may say "twin" (2026-12-02): the real driver on a simulated plant (sim first) is neither the mock tree nor
    # the robot, and Deployment DB must never show it as the robot
    mode = "mock" if robot is None else str(getattr(robot, "acceptance_mode", "real"))
    bt_repo = _with_tree(repo or _robot_bt_repo(), generate(node, tid, only=only))
    if robot is None:
        blackboard = dict(READY)
    else:
        from robot_behaviour_tree.run import bt_state_of
        from robot_behaviour_tree.session import load_state

        blackboard = _thaw(bt_state_of(load_state(node.id)).blackboard)
    blackboard.update({"gates": {}, "inject_fail": list(inject)})
    bt = BehaviorTree(bt_repo, tid, robot=robot)
    bt.set_state(BTState(tree_id=tid, blackboard=blackboard))
    wall_start = time.time()
    after = bt.run_until_done(now_s=0.0) if robot is None else bt.run_until_done()
    duration_s = round(after.clock_s, 6) if robot is None else round(time.time() - wall_start, 3)
    recorded = _thaw(after.blackboard).get("gates") or {}

    results: list[GateResult] = []
    budget_s = 0.0
    for item in planned:
        gate = item.gate
        measurements, stale = (), False
        if item.run == "tree" and not selected(item.id, only):
            status, evidence, took = "not_run", {"reason": f"not selected in this partial run (only: {', '.join(only)})"}, 0.0
        elif item.run == "tree":
            budget_s += gate.budget_s
            row = recorded.get(item.id)
            if row is None:
                status, evidence, took = "not_run", {"reason": "an earlier stage was not green"}, 0.0
            else:
                status, evidence, took = row["status"], dict(row.get("evidence") or {}), float(row.get("duration_s") or 0)
                measurements = tuple(row.get("measurements") or ())
        elif item.slot:
            status, evidence, took, measurements, stale = _through_slot(item, mode)
        else:
            stored = load_latest(item.source)
            if stored is not None and _trusted(mode) and stored.mode != mode:
                stored, distrusted = None, stored.mode
            else:
                distrusted = None
            match = next((g for g in stored.gates if g.id == item.source_id), None) if stored else None
            if match is None:
                why = (f"no stored result for {item.source}" if stored is None and distrusted is None else
                       f"{item.source}'s stored result is {distrusted}, and a {mode} run counts only {mode} results"
                       if distrusted else f"{item.source_id} not in it")
                status, evidence, took = "not_run", {"reason": f"isolated: {why}", "from": item.source}, 0.0
            else:
                status, took, measurements = match.status, match.duration_s, match.measurements
                evidence = {**match.evidence, "from": item.source, "from_stamp": stored.stamp, "from_mode": stored.mode}
                age = _age_s(stored.stamp)
                stale = match.stale or (status == "pass" and gate.valid_for_s is not None and age is not None
                                        and age > gate.valid_for_s)
        where = _slot_of(node, item)
        if where:
            status, evidence = credit(status, evidence, links.drives_of(*where))
        results.append(GateResult(item.id, item.subject, gate.title, gate.stage, status, evidence, round(took, 6),
                                  gate.budget_s, measurements, stale))
    children = tuple(
        ChildResult(child.id, child.rung,
                    verdict_of([g.status for g in results if g.id.startswith(child.label + ".")],
                               [g.stale for g in results if g.id.startswith(child.label + ".")]))
        for child in node.children)
    result = AcceptanceResult(deployment=node.id, rung=node.rung, mode=mode,
                              gates=tuple(results), duration_s=duration_s, budget_s=round(budget_s, 6),
                              stamp=now_stamp(), model=node.model, children=children, injected=inject,
                              unit=_unit_of(node, robot), accepted_by=accepted_by,
                              first_install=first_install, only=only)
    if save:
        result.save()
    return result


def run_ladder(deployment, *, robot=None, inject: Iterable[str] = (), save: bool = True, accepted_by: str | None = None,
               **options) -> list[AcceptanceResult]:
    """Run every sub-assembly bottom-up, then the deployment (so isolated child gates have a stored result to read).

    `inject` applies to the top deployment only. Returns the results, top last."""
    node = resolve(deployment, **options)
    # children before parents; an empty slot (no unit installed) has nothing to run
    order = [n for n in walk(node) if not (n.slot and n.unit is None)][::-1]
    out = []
    for item in order:
        out.append(run_acceptance_test(item, robot=robot, inject=inject if item is node else (), save=save,
                                       accepted_by=accepted_by if item is node else None))
    return out


__all__ = ["READY", "resolve", "run_acceptance_test", "run_ladder"]
