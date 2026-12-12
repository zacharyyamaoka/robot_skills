---
type: decision
id: "0001"
title: "A cell without an arm is brought up by its own controller preflight, and a line's L2 by its children's stored C2, while every model with an arm keeps the arm PreflightCheck unchanged"
package: robot_skills
status: accepted
date: 2026-12-11
decided_by: the roadmap coordinator / dispatcher (lane "North Shore M2 (Calibrated) in sim"), under Zach's standing "ask forgiveness" rule
supersedes:
superseded_by:
related: []
tags: [decision]
---

# 0001 · A cell without an arm is brought up by its own controller preflight, and a line's L2 by its children's stored C2, while every model with an arm keeps the arm PreflightCheck unchanged

## Context
North Shore M2 ("every machine calibrated and homed; the facility comes up from cold to READY in one tree") records its
gates through the stock acceptance tree. The generator (`tasks/acceptance/tree.py`) put `SubTree PreflightCheck` at the
head of EVERY model's bringup stage. PreflightCheck is an arm preflight (homing, the warm-up speed ramp, a bus-voltage
check that fails closed): a VRC lift or a baler has none of it, and while the five-bar cannot cold-home (A2 red in sim,
the Milestone 2 owner's) the whole stage refused, so baler C2 and L2 could never be recorded although driver_moteus
`tools/north_shore_m2_acceptance.py` measures them (2026-12-11). The coordinator's brief: keep the arm's PreflightCheck
exactly for every model with an arm; give arm-less cells their own controller preflight (supply voltage, controller
identity, the machine's own e-stop/interlock when its description has one; never an empty preflight); a line composes
L2 from its children's stored C2, partial while any child is not_run.

## Options
- **Keep one PreflightCheck for every model** (status quo): arm-less machines can never record a bringup gate while
  any arm in the deployment cannot home. Lost: it couples unrelated machines.
- **Let a driver answer the arm verbs for a baler** (home = laser read, warm-up = a ram stroke, a made-up bus voltage):
  invents measurements. Lost.
- **A `Uses`-style capability switch inside PreflightCheck**: changes the arm preflight every arm tree runs. Lost: the
  arm's gating must stay byte-identical.
- **A per-model preflight choice in the generator** (chosen): arm models untouched, arm-less cells get a read-only
  controller preflight, lines tick none.

## Decision
`ModelType.preflight` (`tasks/acceptance/models.py`): "PreflightCheck" (default: every model with an arm or servo),
"CellPreflightCheck" for `staircase_cell` and `baler_cell`, "" for `line` and `sorting_line`. `tree.py`
(`_preflight_groups`, `_group`) groups a bringup stage's gates by their owner's preflight: when only arm gates are there
the output is byte-identical to before; otherwise the arm group (its PreflightCheck at the head of bringup), one group per
arm-less cell (`CheckCellSupply`, `CheckCellIdentity`, `CheckCellInterlock`, each asking `robot.cell_preflight(cell)` and
failing closed) and the line's compositions (no preflight) each sit in a ForceSuccess, so one group's refusal never stops
another's while `IsStageGreen` still needs every gate. `leaves/run_gate.py`: the driver's `motion_refused` excuses only the
arm's PreflightCheck; a failed cell preflight (read-only) is a fail. L2's composition of the children's stored C2 lives in
its check, driver_moteus `tools/north_shore_m2_acceptance.py`.

## Consequences
- Arm gating is unchanged: `tests/test_cell_preflight.py` pins the servo / pendulum / pendulum_rack / arm / station /
  cell / pick_cell / sorting_row_cell trees byte-identical to robot_skills 855a873, and a failing arm PreflightCheck
  still refuses every arm bringup gate in North Shore's tree.
- An arm-less cell records its bringup gates on its own controller's word; its must-fail control (controller absent,
  identity wrong, supply missing or out of range, interlock open or unstated) refuses them.
- A driver for an arm-less cell must implement `cell_preflight(cell) -> {supply_v, supply_min_v, supply_max_v,
  identity_ok, interlock}` (interlock None only when the machine's description has none).
- L2 ticks no preflight: it is as good as its children's stored C2 (partial while any is not_run, never pass).
- Changed committed trees: StaircaseCell, BalerCell, Line, SortingLine, Facility, TransferStation.
- Landed: robot_skills a5ed309 (tests first) + ab2d7a5 (generator, leaves, trees); driver_moteus 903aa05 + 36629be
  (North Shore's cell_preflight, L2 from stored C2). North Shore M2 re-recorded 2026-12-12T06-00Z: baler C2 pass, L2
  partial, lift C2 not_run (its page prints no homing), arm bringup gates refused as before.
- Undo: `git -C /home/bam/robot_skills revert --no-edit ab2d7a5 a5ed309` (the committed trees revert with it; nothing to
  regenerate), and on the driver side `git -C /home/bam/driver_moteus revert --no-edit 36629be 903aa05`.
