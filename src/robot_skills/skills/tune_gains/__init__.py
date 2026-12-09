"""TuneGains: the PD auto-tune as a behaviour-tree skill you drop onto a robot and run, at the bench and at deployment.

    state = run_tune_gains(robot, targets_path=path, stage="bench").state                      # tune, write the board, remember
    run = run_tune_gains(robot, targets_path=path, stage="deployed", state=state, logs=traces)   # propose from logs, canary next time

Zach, 2026-12-02 ("finish PID", condensed): the PID auto-tune as a skill/subtree "we can just drop and run on the robot", with two
parts, at BENCH and at DEPLOYMENT; verified in simulation; data from real deployments must be able to improve the gains further.
Kinematics and inertia are already calibrated: the tuner may NOT touch the model, only the PD parameters (ki 0, no integrator). It
does the best it can with whatever feed-forward is running, so FF only / FB only / FF+FB can be compared. Start from the model,
compute the analytic seed, then tune on trajectories. Save results to the robot's memory and update the boards.

The spec is docs/TUNE_GAINS_CONTRACT.md (frozen); the ruler tests/acceptance/test_tune_gains_skill.py. The tuning maths is pidtuna's
(analytic seed, `tune`, `finetune.fine_tune` + `Proposal.canary`, `tiers` records); this package wraps it and reimplements none.

- `targets`: the model, read-only (`save_targets`, `load_targets`, `model_digest`).
- `plant`: pidtuna's plant seam on the robot: one JointCommandSequence per tape through `robot.run(plan)`.
- `bench`: seed, FF+FB tune, FB-only tune, the comparison on held-out tapes.
- `deployed`: `propose` (fine_tune on the robot's own logs, twin = the GIVEN model), the canary, the logs folder.
- `board`: read, write (refused on a real board without `allow_board_write`), back up, restore; EFFECTIVE gains (stored x the targets
  entry's `command_gain_scale`, §11 R4), the integral a gain carries (PD: off).

Real boards (contract §11, the CAN 11 rehearsal): a tape aborts only by pidtuna ServoSim's envelope and overspeed rules, and the joint is
held until at rest after one (R1); every tape plays the candidate's whole controller, the board's integral off for PD and as found for
the as-found reference (R2); when the board as found wins, nothing is written and memory says `kept_as_found` (R3).
- `record`: one ledger record per result, memory to match. `steps`: what each leaf does. `memory`: the blackboard keys.
- The trees: skills/trees/TuneGains.xml (stage bench | deployed), TuneGainsBench.xml, TuneGainsDeployed.xml, and the bring-up form
  tasks/trees/EnsureGainsTuned.xml; the leaves in skills/leaves/.

WHY `run_tune_gains` ticks the tree through skills/leaves/_tune_gains_tree.py: only a skill's BT face may import robot_bt
(tests/test_layers.py), and importing this package must not need a tree engine; it is imported only when a run is asked for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import deployed
from .board import BoardWriteRefused, FeedforwardOnlyRefused, read_board_gains, restore_board_gains, write_board_gains
from .memory import (ALLOW, CANARY_KEEP, COMPARE, FF_ONLY, JOINTS, LEDGER, LOGS, OBJECTIVE, PROPOSAL, PROPOSAL_CHANGES, REPORT, STAGES,
                     TARGETS, TUNED, objective_dict, objective_of, thawed)
from .targets import load_policies, load_targets, model_digest, save_targets

TREE = "TuneGains"
REFUSALS = {"BoardWriteRefused": BoardWriteRefused, "FeedforwardOnlyRefused": FeedforwardOnlyRefused}


@dataclass(frozen=True)
class TuneGainsRun:
    """One run of the TuneGains tree: the NEW state (robot_msgs BTState; the one passed in is untouched), the tree's result and the
    run's report (`pid_tuning_report`)."""

    state: Any
    result: str
    report: dict = field(default_factory=dict)


def _logs_by_joint(logs: Any, targets_path: str | Path, joints: Any) -> dict[str, list]:
    if isinstance(logs, Mapping):
        return {str(joint): list(traces) for joint, traces in logs.items()}
    scope = list(load_targets(targets_path)) if joints is None else ([joints] if isinstance(joints, str) else list(joints))
    if len(scope) != 1:
        raise ValueError(f"logs for {len(scope)} joints ({scope}) are given as {{joint: [traces]}}, not one list")
    return {scope[0]: list(logs)}


def run_tune_gains(robot: Any, *, targets_path: str | Path, stage: str, state: Any = None, ledger_path: str | Path | None = None,
                   logs: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None, objective: Any = None, allow_board_write: bool = False,
                   compare_feedforward: bool = True, ff_only: bool | None = None, joints: Any = None) -> TuneGainsRun:
    """Tick the TuneGains tree once to completion on `robot` (a robot_bt SequenceRobot) and return the new state.

    `stage` bench | deployed; `state` the robot's memory (a BTState, e.g. the last run's); `ledger_path` overrides memory's
    `pid_tuning_ledger` (default: a ledger beside the targets file); `logs` the deployed stage's pidtuna Traces (a list for a one-joint
    run, else {joint: [traces]}), written to a folder the tree reads (`pid_deployment_logs`); `objective` a pidtuna Objective or a dict
    of its fields; `allow_board_write` lets a real board be written; `compare_feedforward` adds the FB-only tune and the comparison;
    `ff_only` None (score FF only on a simulated backend), True (insist: refused on a real one) or False; `joints` limits the run.

    Raises `FeedforwardOnlyRefused` (before anything moves) for `ff_only=True` on a real backend, and the tree's own refusal
    (`BoardWriteRefused`) when a write to a real board was not allowed."""
    from robot_skills.skills.leaves import _tune_gains_tree  # noqa: PLC0415  WHY lazy: robot_bt only when a run is asked for

    from .board import simulated  # noqa: PLC0415
    from .steps import run_folder  # noqa: PLC0415

    if stage not in STAGES:
        raise ValueError(f"stage {stage!r} is not one of {STAGES}")
    if ff_only is True and not simulated(robot):
        # WHY first (contract §7): FF only on a real board holds the joint with nothing but its friction
        raise FeedforwardOnlyRefused("FF only (kp = kd = 0) runs on a simulated backend only; nothing moved")
    blackboard = thawed(dict(state.blackboard)) if state is not None else {}
    for key in (REPORT, TUNED, PROPOSAL, PROPOSAL_CHANGES, CANARY_KEEP, "last_error"):
        blackboard.pop(key, None)  # WHY: one run's working values never leak into the next
    blackboard.update({"stage": stage, TARGETS: str(targets_path), ALLOW: bool(allow_board_write), COMPARE: bool(compare_feedforward)})
    ledger = ledger_path or blackboard.get(LEDGER) or Path(targets_path).with_name("pid_tuning_ledger.jsonl")
    blackboard[LEDGER] = str(ledger)
    for key, value in ((OBJECTIVE, None if objective is None else objective_dict(objective_of(objective))), (FF_ONLY, ff_only),
                       (JOINTS, None if joints is None else ([joints] if isinstance(joints, str) else list(joints)))):
        if value is None:
            blackboard.pop(key, None)
        else:
            blackboard[key] = value
    blackboard.pop(LOGS, None)  # WHY: a canary is judged on the logs made since the proposal, never on an earlier run's
    if logs is not None:
        folder = run_folder(Path(ledger).parent / "pid_deployment_logs")
        blackboard[LOGS] = str(deployed.save_logs(folder, _logs_by_joint(logs, targets_path, joints)))
    new_state, result = _tune_gains_tree.run(robot, blackboard, TREE, previous=state)
    report = dict(new_state.blackboard.get(REPORT) or {})
    error = new_state.blackboard.get("last_error")
    if not report:
        report = {"stage": stage, "result": "nothing to do: tuned for this model and the board holds memory's gains", "tuned": False,
                  "notes": [], "joints": {}}
    if result != "SUCCESS":
        report = {**report, "result": f"FAILURE: {error or 'the tree failed'}"}
    new_state = new_state.replace(blackboard={**dict(new_state.blackboard), REPORT: report})
    if result != "SUCCESS" and error:
        for name, refusal in REFUSALS.items():
            if f": {name}: " in str(error):
                raise refusal(str(error))
    return TuneGainsRun(state=new_state, result=result, report=thawed(report))


__all__ = ["BoardWriteRefused", "FeedforwardOnlyRefused", "TuneGainsRun", "deployed", "load_targets", "model_digest", "read_board_gains",
           "restore_board_gains", "run_tune_gains", "save_targets", "write_board_gains", "load_policies"]
