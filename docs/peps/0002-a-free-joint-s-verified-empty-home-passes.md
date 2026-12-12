---
type: decision
id: "0002"
title: "A free joint's verified empty home passes S4 and counts READY for R2"
package: robot_skills
status: proposed
date: 2026-12-12
decided_by: proposed, awaiting Zach
supersedes:
superseded_by:
related: ["0001"]
tags: [decision, acceptance]
---

# 0002 · A free joint's verified empty home passes S4 and counts READY for R2

**Status: proposed, awaiting Zach.** On branch `claude/free-joint-empty-home`, not merged.

## Context
Zach, 2026-11-29 (relayed; bam_ws memory `feedback-deployment-folder-specific-only`, and the One Dof Test Rack's
`config/homing.py`): "the homing for a free joint with no load should just be empty/void as its symmetrical so anything
can be the home". The rack's `HOMING` maps `wrist_free` (CAN 14) and `shoulder_free` (CAN 12) to `None`: no skill, no
define, no limp hold. S4 (sigma of 5 homes within the stop allocation) and R2 (every installed station READY) had no way
to pass such a joint: there is no home to repeat and no "homed" flag to set.

## Options
- **Exempt free joints from S4/R2** (not_applicable): lost; an exemption proves nothing, and a regression that starts
  commanding or zeroing a free joint would go unseen.
- **Run a real home on free joints anyway**: lost; contradicts his rule (any home is as good as any other).
- **Accept a verified empty home** (chosen): the gate still measures something that can fail.

## Decision
For a joint its deployment declares free, S4 passes and R2 counts the station READY when five empty-home calls (S4's own
"5 homes") each sent no command, wrote no define (position set / zero) and left the reference exactly unchanged.
`src/robot_skills/tasks/acceptance/empty_home.py` (`empty_home_verdict`, `station_ready`); S4's and R2's `check` and
`target` in `gates.py` name it. A non-empty home plan for a declared-free joint fails. A joint not declared free is
unchanged: it still needs a real home, and an empty-home pass never stands in for one. No threshold changed.

## Consequences
- Must-fails pinned in `tests/test_free_joint_empty_home.py`: injected command, injected define, changed (or unread)
  reference, non-empty plan for a free joint, fewer than five calls (partial / not_run), non-free joint.
- Trees unchanged (gate text is not in the generated XML; the test pins them byte for byte).
- Would re-judge the rack's CAN 12 (`shoulder_free`) and CAN 14 (`wrist_free`) once a driver (driver_moteus
  `rack_acceptance`, which does not answer S4 yet) records the five calls.
- If rejected: `git push origin --delete claude/free-joint-empty-home`.
