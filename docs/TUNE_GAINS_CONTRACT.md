# TuneGains: the contract (v1.1, frozen 2026-12-02; §11 amends v1 for real boards; §11 R5-R6 added 2026-12-08)

The PD auto-tune as a behaviour-tree skill you drop onto a robot and run, at the BENCH and at DEPLOYMENT. The ruler is
`tests/acceptance/test_tune_gains_skill.py` (pendulum, must pass) and `tests/acceptance/test_tune_gains_arm.py` (2-DOF arm, reported
separately, may end FAIL honestly). Both are frozen: the builder may not edit them or this file. Change this file only as a barrier.

Zach's ask (2026-12-02, condensed): finish PID as a skill/subtree, verified in sim; deployment data must be able to improve the gains
further; kinematics and inertia are already calibrated, so the tuner may NOT touch the model, only kp and kd (PD, no integrator); it
works with and without the feed-forward running so FF only / FB only / FF+FB can be compared; start from the model's analytic seed, then
tune on trajectories; save the result to memory and update the boards.

## 1. What the skill is (and is not)

- It **wraps** pidtuna (contract v2.4, /home/bam/pidtuna/docs/CONTRACT.md): `analytic.analytic_controller` (seed), `tune` (bench),
  `finetune.fine_tune` + `Proposal.canary` (deployed), `tiers.TierRecord` / `tiers.Ledger` (provenance). It reimplements no tuning maths.
- It **never changes the model**: the targets file (below) is read-only. A re-identification may be reported as drift
  (`model_stale`), never written anywhere: no `tiers.reidentify`, no `Ledger.add(ModelUpdate)`, no edit of the targets file, the robot
  description or the copy's parameters. "Untouched" = the targets file's sha256 and the canonical-JSON sha256 of
  `robot.robot_copy.description` and `.parameters` are equal before and after every run, and the ledger holds zero model updates.
- It **moves the robot only through `robot`** (a robot_bt `SequenceRobot`: `robot.run(plan)`, `robot.joints` = a robot_msgs
  `HardwareInterface`, `robot.devices["joints"]` = the same interface). Every tape the bench plays goes to the backend's `write`; a tune
  done offline on a private twin does not count.
- PD only: `ki` is 0 in everything it writes (a board that integrates gets `ilimit` 0, pidtuna's `board_spelling`).

## 2. Inputs: the targets file (the given, calibrated model)

`save_targets(path, servos)` / `load_targets(path) -> dict[joint, pidtuna.Servo]`, schema `"robot_skills/pid-targets-1"`, one entry per
joint, round-trip equal (`load_targets(p)[j] == servo` field for field, NaN equal to NaN: pidtuna's `PlantModel` defaults two fields to
NaN, and Python 3.13+ dataclass `==` never matches those; amended 2026-12-02 after the builder found it). Per joint it carries everything pidtuna reads from a `Servo`:
`envelope`, `torque_limit_nm`, `command_rate_hz`, `priors` (the calibrated `PlantModel`, incl. `stiffness_nm_rad` at the origin),
`loop` (the stated `analytic.LoopModel`), `feedforward` (the model's `Feedforward`: what the robot runs), `structural_hz`, `axis`.
The as-found gains are always READ FROM THE BOARD, never from the file. `model_digest(path)` = first 16 hex of sha256 of the file's
canonical JSON; it is the `model_version` of every ledger record and the `model_digest` in memory.

## 3. Trees and leaves (robot_skills repo, BT.CPP v4, `python3 -m robot_behaviour_tree list --repo src/robot_skills` lists them)

| Tree (file) | What it does |
|---|---|
| `TuneGains` (`skills/trees/TuneGains.xml`) | input port `stage` = `bench` \| `deployed`; runs the matching subtree |
| `TuneGainsBench` (`skills/trees/`) | IsGainsTuned for this model? board matches memory, else WriteBoardGains(memory) (no motion). Not tuned: TuneOnTrajectories -> BackupBoardGains -> WriteBoardGains(tuned) -> RecordTuning(bench) |
| `TuneGainsDeployed` (`skills/trees/`) | canary pending? JudgeCanary (keep -> RecordTuning(deployed); else restore the backup). Else ProposeFromLogs -> BackupBoardGains -> WriteBoardGains(proposal) |
| `EnsureGainsTuned` (`tasks/trees/`) | bring-up form: `TuneGains` with `stage="bench"` (zero motion when already tuned for this model) |

Leaves (`skills/leaves/*.py`, all must exist with these IDs; ports are blackboard keys of §4):
`IsGainsTuned` (condition: memory `pid_gains` has every joint with `model_digest == model_digest(targets)`), `IsBoardAtGains`
(condition: the board reads back memory's kp/kd, rel 1e-9), `TuneOnTrajectories` (action: per joint, seed =
`analytic_controller(priors, loop, objective)[0]`, then `pidtuna.tune(servo, plant, objective, feedforward=servo.feedforward, seed=seed)`
on a plant that plays tapes through `robot`; with `pid_compare_feedforward` also `tune(..., feedforward=None)` and the FF-only score),
`BackupBoardGains`, `WriteBoardGains` (port `source` = `tuned` \| `memory` \| `proposal`), `RecordTuning` (port `tier`),
`IsCanaryPending`, `ProposeFromLogs`, `JudgeCanary`, `StageIs` (port `stage`).

## 4. Blackboard keys (inputs and the memory the run returns)

Inputs: `stage`; `pid_targets_path` (str); `pid_tuning_ledger` (str, pidtuna `Ledger` JSON-lines, created if missing);
`pid_allow_board_write` (bool, default false; only a NON-simulated backend needs it); `pid_compare_feedforward` (bool, default true);
`pid_objective` (optional dict of `pidtuna.Objective` fields; default `Objective()`); `pid_deployment_logs` (deployed: a path the entry
writes the logs to; format is the builder's).

Memory (JSON, kept in the returned `BTState`; robot_bt `session.save_state` persists it under `~/.local/share/robot_bt/<name>/`):

- `pid_gains[joint]` = `{kp, kd, ki: 0, ilimit, tier: "bench"|"deployed", model_digest, data_source, stamp (ISO-8601 UTC), record}`
  (`record` = the ledger `TierRecord.digest` it was written with). Updated only by RecordTuning.
- `pid_board_backup[joint]` = `{kp, kd}`: the board's gains read back right before the skill's latest board write.
- `pid_tuning_ledger`: the ledger path. Every RecordTuning appends exactly one `TierRecord` (tier, `model_version` = model digest,
  `data_source`, UTC stamp) whose `gains(joint)` equal memory's.
- `pid_canary[joint]` while a deployed proposal is live: `{proposed, deployed, predicted_ratio, logged, stamp}`; absent/empty otherwise.
- `pid_tuning_report` (last run): `{stage, result, tuned: bool, notes, joints: {joint: {as_found, seed, deployed, before, after,
  held_out_tapes, log_dir, comparison, model_stale, drift, proposal, canary}}}` with gains as `{kp, kd}`, scores as `Score.as_dict()`.
  `log_dir` = the FF+FB tune's `TuningLog.save` folder. `comparison` = `{tapes: [names], reference: "as found, no feed-forward",
  ff_only: score | null, fb_only: score, ff_fb: score, fb_only_gains, ff_fb_gains}`, all three on the SAME held-out tapes; `ff_fb_gains`
  are the deployed gains. `proposal` = `{proposed, deployed, predicted_ratio, fidelity, changes}`; `canary` = `{keep, ratio, threshold}`.

## 5. Python entry points (`robot_skills.skills.tune_gains`)

```python
run_tune_gains(robot, *, targets_path, stage, state=None, ledger_path=None, logs=None, objective=None,
               allow_board_write=False, compare_feedforward=True, ff_only=None, joints=None) -> TuneGainsRun  # .state .result .report
save_targets(path, servos); load_targets(path) -> dict[str, Servo]; model_digest(path) -> str
read_board_gains(robot) -> dict[str, Gains]
write_board_gains(robot, gains_by_joint, *, allow_board_write=False) -> dict[str, Gains]   # read back
restore_board_gains(robot, state, *, allow_board_write=False) -> dict[str, Gains]         # writes pid_board_backup back
BoardWriteRefused, FeedforwardOnlyRefused   # RuntimeError subclasses
deployed.propose(servo, deployed_gains, logs, twin, objective, *, feedforward) -> pidtuna.finetune.Proposal
```

- `run_tune_gains` ticks the `TuneGains` tree once to completion (robot_bt `BehaviorTree`) and returns the new state; `ledger_path`
  overrides the state's `pid_tuning_ledger`; `logs` = the deployed stage's `pidtuna.Trace`s.
- `deployed.propose` is looked up on the module at tick time (the ruler monkeypatches it to inject a bad proposal). It calls `fine_tune`
  with `twin = lambda _identified: <a ServoSim of the GIVEN priors on the stated loop>`: the identified model is ignored except as drift.

## 6. Board write, backup, restore

- Gains are settings of the `HardwareInterface`: `"<joint>.kp_nm_rad"` and `"<joint>.kd_nm_s_rad"` (SI at the output). Read through
  `robot.joints.settings()`, written through `robot.joints.configure(**values)` (directly or via an `HwCommandSequence` `Configure` step
  on device `"joints"`), always read back.
- Before every write the current board gains are read back into `pid_board_backup`. `restore_board_gains` puts them back exactly.
- On a backend with `simulated is False` every board write (tuned, memory, proposal, restore) raises `BoardWriteRefused` unless
  `allow_board_write` is true, BEFORE any `configure` or motion. Restore and writes never send a motion command.

## 7. Feed-forward comparison

Bench, per joint: FF+FB = `tune` with the model's feed-forward on (these gains are deployed); FB-only = `tune` with `feedforward=None`;
FF-only = kp = kd = 0 with the feed-forward on, scored only on a simulated backend (on a real one it is null; `ff_only=True` there raises
`FeedforwardOnlyRefused` before anything moves). One common reference: the as-found gains with no feed-forward on the same tapes.

## 8. The sim truth (the 1-DOF CAN 11 pendulum, built in the ruler; robot_skills imports nothing from bam_ws)

| | given model (targets file) | hidden truth |
|---|---|---|
| inertia | 0.140 kg·m² (CAN 11 station of record) | 0.147 (+5 %) |
| viscous / Coulomb | 0.05 N·m·s/rad / 0.80 N·m | 0.06 / 0.96 (x1.2), breakaway 1.20 N·m, Stribeck 0.2 rad/s |
| gravity | 4.24 N·m (CAD) about bottom 0.26 rad | 4.41 N·m (+4 %, the 2026-11-15 measurement read 4.42) |
| loop | 4 kHz board loop, 0.5 ms measurement delay, 200 Hz current loop, 400 Hz velocity filter, 163840 counts/output rev, cap 12.6 N·m | same, plus 0.003 rad/s velocity noise the file does not state |

As-found board gains: 0.5 x the deployment's 800 / 12 (moteus N·m/rev) = kp 63.66 N·m/rad, kd 0.955 N·m·s/rad. Envelope: origin
0.76 rad (bottom + 0.5), travel 0.5 rad, 3 rad/s, 100 Hz commands. The backend reports no ground truth (the skill gets what a real board
gives). The ruler's own pendulum loop matches pidtuna's `ServoSim` (same tape: 0.04 mrad, about one count), so the oracle is pidtuna's.

## 9. Thresholds (every one measured by the ruler on its own held-out tapes, seed 7, via its own referee on the truth)

| Gate | Threshold |
|---|---|
| A1 held-out cost, deployed vs as-found (FF on both) | <= 0.90 x (pidtuna `cost` ratio) |
| A1 regret vs pidtuna `search_ideal` on the truth | <= 0.15 |
| A1 damping on the true model | inside `Objective.damping_band` (0.65-1.00) |
| A1 gain margin on the true loop (= kp at most onset kp / gain margin) | >= 2.0 |
| A1 `tune.rejections` (abort, ringing, saturation, chatter, tracking slack, stop ceiling) | none |
| A1 first candidate in the log | the analytic seed from the given model, rel 1e-6 |
| A1 motion through the robot | >= 3000 commands at the backend |
| A3 second run, same memory, same model | 0 commands, 0 board writes, +0 ledger records |
| A3 board reset, memory valid | 0 commands, board = memory |
| A3 model digest changed | re-tunes (>= 3000 commands), +1 ledger record, memory digest = new |
| A4 board after bench / restore | = memory gains (rel 1e-12) / = backup exactly |
| A5 FF+FB vs FB-only cost (common reference) | FF+FB <= FB-only |
| A6 deployed proposal from logs at kd x0.5 | predicted ratio <= 0.90 (min_improvement 0.10), 0 commands |
| A6 canary (next logs) | live ratio <= 1 - 0.5 (1 - predicted); kept. Injected bad proposal: rolled back to the backup exactly |
| A8 (arm) | A1's gates per joint; regret per pidtuna amendment 2 (<= 0.15 vs search OR vs the closed form's cost) |

Measured with pidtuna itself on the ruler's referee (no skill; scratch prototype, 2026-12-02): bench cost ratio 0.18, regret 0.071,
damping 0.82, gain margin ~10, 18.7 s; deployed predicted 0.65 (twin fidelity 20 %), canary live 0.74 vs threshold 0.82 kept, a bad
proposal 1.84 rolled back. So the bars are reachable by the stock tuner; the skill must not lose that on the way through the robot.

Runtime: the bench tree runs once per module (two tunes, FF on and off); budget the pendulum file at <= 10 min on this box.

## 10. Known, not gated

- `fine_tune`'s trust region does not hold `Objective.damping_band`: in the prototype its kept proposal ran at damping ~0.34 on the
  truth. A pidtuna matter; the ruler gates the canary, not the band, at deployment.
- `fine_tune`'s drift read inertia +36 % from four deployment logs (truth +5 %): `model_stale` may raise on such logs; reported only.
- The tuned gains sat 1.3 % past the linear-range bound on the truth in the prototype (gravity +4 %); not one of A1's gates.
- On an integrating board the deployed stage's twin (pidtuna ServoSim, PD only) cannot reproduce logs made with the integral on, so
  the stage says "stay" there (CAN 11 rehearsal: fidelity 0.21, predicted 1.0). `model_stale` came back True on the CAN 11 twin whose
  given model IS the twin (J -25 %, viscous +37 %, Coulomb -46 %): a re-identification artefact; still reported only.

## 11. Amendment v1.1 (2026-12-02, from the CAN 11 dress rehearsal): real boards

The v1 ruler's pendulum has no integrator, a gentle envelope and no per-command gain scale. The deployment's own twin
(`examples/tune_gains_can11.py`, `docs/tune_gains/can11-rehearsal-2026-12-02.json`) broke the skill on all three. Gated by
`tests/acceptance/test_tune_gains_real_boards.py` (A9-A12, written before the fix, frozen like the rest).

- **R1 aborts (A9).** A tape aborts only by pidtuna ServoSim's own rules: the joint leaves the envelope (ServoSim's travel margin)
  or breaks its overspeed rule. No reference-tracking guard (v1's 0.15 rad guard aborted the fast identification tape on the CAN 11
  envelope: `docs/tune_gains/repro_tracking_abort.py`). After any abort the plant holds where the joint is until it is at rest
  before the next approach. Gate: the bench on the ruler's pendulum with the CAN 11 deployment envelope (origin 0.263 rad, travel
  3.045 rad, 11.92 rad/s) ends SUCCESS, and whatever it writes passes A1's stability gates on the truth (damping band, gain margin).
- **R2 the controller scored is the controller written (A10).** Every tape plays the candidate's whole board state: kp and kd per
  command, and the integral as the candidate states it. A PD candidate (ki 0) plays with the board's integral off (`ilimit` 0 for
  that tape, through `configure`); the as-found reference plays the board as found, integral included. On a real backend whose board
  integrates, that toggle is a board write: refused without `allow_board_write`, before any motion. Gate: on an integrating board,
  the held-out cost of the board AS WRITTEN (read back) is within 5 % of the cost the tune reported for the deployed gains, on the
  same tapes.
- **R3 kept means not written (A11).** When no candidate beats the as-found by `min_improvement`, the bench writes nothing new: every
  board setting (kp, kd, ki, ilimit) reads back as it was found; memory records `kept_as_found: true` with the as-found gains, ki and
  ilimit; the ledger still gains one record. `write_board_gains` writes exactly the gains it is given: ki / ilimit when the gains
  carry them, the integral off only for a PD gain.
- **R4 the command path's gain scale (A12).** A targets entry may carry `command_gain_scale: {kp, kd}` (default 1.0): the factor the
  deployment's command path multiplies the board's stored gains by (the CAN 11 runner sends kp_scale = kd_scale = 2.0). Memory,
  reports and the ledger hold EFFECTIVE gains (what the joint runs); the board stores effective / scale; `IsBoardAtGains` compares
  stored x scale; the backup holds the raw stored values. The tune's own per-command stiffness / damping are effective already.

Clarifications (2026-12-02, from writing A9-A12; the tests already hold these):
- **Integral setting names:** `<joint>.ki_nm_rad_s` and `<joint>.ilimit_nm` (SI, as the CAN 11 twin's board states them).
- **"Kept" (R3)** means the board AS FOUND won the held-out comparison, not pidtuna's own `kept_as_found` flag (pidtuna also sets it
  when its integral-off fallback beat the as-found). If the winner is a PD fallback, that is a write, not a keep.
- **Configures during a keep (A11):** R2 switches the integral off for PD tapes and back for the reference, so configures do happen.
  The gate is: no configure ever changes kp or kd, the integral moves only between its found value and 0, and the board ends with
  every setting exactly as found.
- **Memory's ki / ilimit (§1, §4 vs R3):** memory records the controller the board RUNS: ki 0 / ilimit 0 for a written PD, the
  as-found ki / ilimit for a keep. "ki 0 in everything it writes" (§1) still holds: a keep writes nothing.
- **A10's reference:** the written board is scored against the tune's own reported as-found score (same tapes, same repeats), since on
  a robot the as-found integral carries over between tapes (two plays of one tape differ by up to 24 %; a fresh-integral simulator
  does not). Measured floor of the comparison: 0.7 %; gate 5 %. Not gated: the carried-over integral makes the as-found reference
  ~5-9 % worse than a fresh start, a slight bias toward PD in the keep-or-write decision.

### Amendment R5-R6 (2026-12-08, from J1's park ring; a barrier, landed alone before its fix)

J1 (bam_fb_v2 pan, CAN 11) rang at 114 Hz holding at the park at kp x14 / kd x16.8. On its twin
(`docs/tune_gains/j1_twin.py`) the bench KEPT that board in all four runs: a 127 Hz ring aliased into a 50 Hz log is invisible to the
tune's cost, and a keep was never judged against the stated loop's bounds (`as_found_gates`: reported, not acted on). Zach, 2026-12-08:
"use Tune gains to properly tune the gains ... right now just get a good PD to start". Gated by
`tests/acceptance/test_tune_gains_keep_policy.py` (A17, written before the fix, frozen like the rest). WHY A17, not A13: A13-A16 are
named by an uncommitted v1.2 draft from 2026-12-02 (`tests/acceptance/test_tune_gains_v1_2.py`, §13), which this does not touch.

- **R5 a keep must be safe.** The as-found may be kept (R3) only when it passes the keep gate on the GIVEN model and the STATED loop:
  the gain margin >= `Objective.gain_margin` and pidtuna's `deadband_margin` >= 1 (inf when the loop states no rotor friction or no
  backlash), plus the damping band when the joint's targets entry lists it (below, R6). When it fails any of them, the tune's
  reference is the analytic seed of the given model on the stated loop (it passes every bound by construction) instead of the board as
  found, and the bench WRITES what that tune delivers - the seed itself when nothing beats it - even when its tracking cost is worse than
  the unsafe as-found's. Memory, the report and the ledger record's data source carry `as_found_unsafe: "<the bounds it failed>"`.
  WHY the damping band is not in the default gate: A11's frozen as-found runs at damping 0.16 and its ruler requires a keep; a joint
  opts in.
- **R5 inside the tune:** a candidate whose `deadband_margin` on the stated loop is < 1 is rejected like any other analytic bound
  (pidtuna `analytic.limits` "dead band"), so the cost cannot pick a ringing candidate it cannot see at the command rate.
- **R6 per-joint policy in the targets entry.** An entry may carry `objective` (pidtuna `Objective` fields; they override the run's
  `pid_objective` for that joint), `keep_gate` (a list of "gain margin", "dead band", "damping band"; default the first two) and `why`
  (free text: whose words set them). Part of the file, so part of the model digest.
- **A17 (J1's twin of record, `docs/tune_gains/j1_bench.py`'s robot):** the bench from the stock board ends SUCCESS with a WRITE, not
  a keep; memory says `as_found_unsafe` naming the dead band; the written effective gains pass the dead band and gain margin bounds, sit
  in the joint's damping band, keep the real park error estimate (1.17 N.m / kp) <= 0.30 deg, and ring 0 times on the twin of record
  after 22 deg returns at 10, 15, 20, 25, 30, 35 and 40 deg/s. A0-A12 stay green.

## 12. Open: Zach's call (the default holds until he says otherwise)

PD only (§1) on a board whose deployment runs an integral. Default: the tuner scores PD candidates against the integrating as-found
controller and keeps the as-found unless PD wins by 10 % (R2, R3), so it never writes a worse controller. On CAN 11's twin, PD loses:
written PD x5.15 on the deployment suite, x6.79 on pidtuna's tapes; tuned kp/kd with the integral left on: x1.21 / x0.53. The
alternative is a mode that keeps the board's integral as found and tunes kp/kd around it.
