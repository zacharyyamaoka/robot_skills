# Commission the CAN 11 pendulum: the bring-up tree

`CommissionPendulum` takes the CAN 11 pendulum from "it answers" to "homed, calibrated and checked", as one behaviour tree a
deployment includes as a subtree. Each step skips itself when its record is fresh, so ticking it again on a ready unit
moves nothing.

```
CheckComms -> CheckConfig -> (IsUnitHomed or HomePendulum) -> CalibratePendulum: (IsUnitCalibrated or IdentifyPendulum -> VerifyPendulum)
```

| step | kind | what it does | moves? |
|---|---|---|---|
| CheckComms | condition | one read: this joint, with a finite position, speed and torque | no |
| CheckConfig | condition | robot_diagnostics' stock agreement check ("mismatches", none allowed): joint names, the reply's joint, the control period, the description's gravity entry | no |
| IsUnitHomed | condition | a fresh HomedRecord for this unit, description and **boot id** (sim2real `unit_record.read_state`) | no |
| HomePendulum | action | `HomePendulumBottom` with no define; the bottom goes into a HomedRecord, zero generation one up | yes, about 80 s |
| IsUnitCalibrated | condition | a fresh CalibrationRecord for this unit and description (and younger than the unit's `max_calibration_age`, if it has one) | no |
| IdentifyPendulum | action | constant-speed sweeps through the bottom at 0.8, 1.0, 1.2 rad/s each way over ±14°, fitted with `sim2real.fit.feedforward` | yes, about 12 s |
| VerifyPendulum | action | holds −10°, +10°, 0° and tracks between them with PD + gravity feed-forward from the new values; writes the CalibrationRecord only if that passes | yes, about 8 s |

Run it from code: `from robot_skills.tasks.commission import commission; commission(unit)` returns
`{"ready", "reason", "actions"}`. `unit` is any door with `hardware`, `read()`, `run(plan)`, `description`, `unit`,
`description_hash`, `calibration_folder`, `boot_id` and `now()` (the module docstring of `tasks/commission.py`).

## What each situation runs

| situation | actions |
|---|---|
| cold start, nothing on record | HomePendulum, IdentifyPendulum, VerifyPendulum |
| warm restart, records fresh | none, zero motion commands |
| board reboot (new boot id) | HomePendulum |
| calibration stale, homing fresh | IdentifyPendulum, VerifyPendulum |
| silent bus | none: CheckComms stops the tree |

## The proof: one command

```bash
env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/sim2real/src:/home/bam/robot_diagnostics/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_commission_trace.py /home/bam/robot_skills/tests/test_commission_import.py /home/bam/robot_skills/tests/test_calibrate_pendulum_twin.py
```

`/home/bam/sim2real/src` must hold `sim2real.unit_record` (sim2real origin/main 130af5b or later). Device-free: the plant is
the CAN 11 rack twin of record, with the encoder zero, gravity load and Coulomb and viscous friction moved to hidden values
outside their tolerances (`examples/commission_pendulum_twin.py`).

| claim | how |
|---|---|
| the action trace per situation is the table above | `tests/test_commission_trace.py`, two lifecycles plus a stale and a silent copy on the twin |
| each skip condition is load-bearing | delete `IsUnitHomed` or `IsUnitCalibrated` from the tree: a warm restart moves |
| calibration recovers hidden values | 6 seeded copies: gravity within 2 %, Coulomb 10 %, viscous 20 %, zero 0.1° (sim2real sysid tolerances) |
| the nominal fails the same check | every copy: all three nominal values outside tolerance |
| the subtree needs no pick stack | `tests/test_commission_import.py`: loads and ticks with the grasp selector and robot_probe uninstalled |

The end gate is commissioning_agent's ruler v2 (PEP 0001): 30 hidden copies, cold / warm restart / board reboot;
its solution `s7-commission-tree` hands its door to `commission`.

## Why it is built this way

- **Records, not flags.** The skip conditions read sim2real PEP 0002's per-unit records, which outlive the process: a warm
  restart reads them and moves nothing; a reboot's new boot id makes only the homed record stale.
- **No define.** The zero lives in the homed record (`joint = board + zero`), so the board's frame never changes.
- **Homing cross-check at 2.0°, not 0.5°.** The releases' swing model drifts as friction drops (measured +0.62°, +0.81°,
  +1.37° on low-friction copies) while the sweep stays exact. The price: a torque-sensing offset is refused only from about
  0.21 N.m (0.3 N.m homes 2.82° off). The fix that keeps both is a friction-aware release model in robot_msgs.
- **Stiff sweeps (1500 N.m/rad, 30 N.m.s/rad).** The link plus rotor is 0.12 kg·m². At 150 / 3 the joint was still ringing
  when a 1.2 rad/s leg ended and read friction 18 % wrong; at 1500 / 30 every leg reads within 1 %.
- **Speeds from 0.8 rad/s.** The drive's friction changes over a Stribeck speed of 0.3 rad/s; with a 0.6 rad/s pass one copy read viscous 14 % high, from 0.8 rad/s 1.3 % low.
- **Verify before writing.** A failed check leaves no fresh calibration behind for the next warm restart to trust.

## Not covered

- The real pendulum: this is the simulation proof that earns arm time.
- Armature, backlash and torque constant are not identified (ruler v2 does not hide them).
- CheckComms is a thin check of its own: robot_diagnostics has no one-reply comms check.
