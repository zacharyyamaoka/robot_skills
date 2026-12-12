# Capability migration plan (2026-11-28)

Brings all 41 capabilities of `reports/skill-migration-inventory-2026-11-28.md` (robot_skills 825ac33) to their target form: 28 pure skills, 4 Conditions, 3 behaviour-tree subtrees, 1 plan transform, 4 non-skills, 1 already done.

Executor: Codex, one subagent per capability. A subagent's brief is **§3 (lane rules) + §4 (shared conventions) + its own capability section in §6**. Nothing else is needed to start.

The mixed-sequence shape follows `reports/mixed-command-sequence-prior-art-2026-11-28.md` (robot_skills a2c9acf): plans are lists of (address, message), and the plan never talks to hardware.

## 1. What was checked while planning

These facts shape the waves. Each was read from the repos on 2026-11-28.

| Fact | Where | Consequence |
|---|---|---|
| Every sim2real `HardwareBackend` drives one joint (`MujocoConfig`, `MjcfConfig`, `KinematicConfig`, `AnalyticalConfig`, `RealConfig`). | `/home/bam/sim2real/src/sim2real/hardware/` at b478f69 | Multi-joint skills cannot be run through `run_sequence(hw, seq)` in sim today. W0.8 adds the backends. |
| The bam_fb_v2 homing recipe is proven in MuJoCo through a private loop (`PilotSim` over `robot_controllers.bench.fivebar.FivebarPlant`), not through a `HardwareInterface`. | bam_ws origin/main `src/deployments/bam_fb_pilot_nov_28_2026/sim.py` | W0.8 lifts `PilotSim` into a `BackendConfig`. |
| That twin has no contacts, no claw (welded), no backlash and no cogging. | same file, module docstring | Claw, fold, belt, backlash and detent tests need other twins or injected truths (§8). |
| `RackTwinBackend.write` and `MjcfBackend.write` ignore `defines`; `RackBoardBackend.write` raises on them. | `sim2real/hardware/mujoco.py`, `real.py:241` | W0.7. |
| robot_msgs has uncommitted work: `control/hardware_interface.py` (+232 lines, the status/diagnostics/settings/configure channels) and untracked `tests/test_hardware_interface_channels.py`. | `git -C /home/bam/robot_msgs status` at 2351efa | W0.0. The `configure` channel is what W0.M's `Configure` message calls. |
| sim2real has uncommitted work: `hardware/commands.py`, `mujoco.py`, `simple.py`, untracked `tests/test_hardware_configure.py`. | `git -C /home/bam/sim2real status` at b478f69 | W0.0. |
| Two `HomingResult` types exist: `robot_skills.homing_result.HomingResult` and `robot_models.homing.types.HomingResult`. | both repos | W0.10 decides (plan default: robot_skills keeps its own and gains `stops: StopMap`). |
| `robot_msgs.shape.plane`, `robot_msgs.manipulation.grasp_pose`, `robot_msgs.sensor.camera_settings`, `robot_msgs.sensor.image` and `robot_msgs.fiducial.*` already exist. | robot_msgs `src/` | Reuse; do not add duplicates in W0.9. |
| 23 inventory donor paths are abbreviated and do not resolve as written. All resolve on origin/main c9014aeb5 (§5). | `git cat-file -e origin/main:<path>` | Briefs below use the resolved paths. |
| Not verified: `sim2real sysid/arm.py`, `pendulum_can11/pipeline.py` and `ur_wrist_test_rig` were not seen in the partial `src/sim2real` listing I read. The `robot_diagnostics` stock paths were not checked. | - | Lanes C1, C6, C10, C11, T2, D2 locate them with `git ls-files | grep` and report the path found. |
| robot_bt exists (1561de7). Its leaves are mocks that call `params["robot"].<verb>()`. | `/home/bam/robot_behaviour_tree/leaves/` | W0.11. |
| Base heads: robot_skills a2c9acf, robot_msgs 2351efa (0.8.0), robot_models 2d65d4a (0.3.0), sim2real b478f69, robot_bt 1561de7, bam_ws origin/main c9014aeb5 (local main f4810e4, behind). | - | The twin interpreter imports bam_rack_twin from the local bam_ws checkout (§8). |

## 2. Waves

| Wave | What | Parallel? | Gate to start |
|---|---|---|---|
| 0 | Barrier contracts: 12 steps (W0.0 to W0.11, plus W0.M) | Serial, one at a time | - |
| 1 | Acceptance tests: one file per capability, committed and hash-pinned | Parallel, one file per lane | The Wave-0 step each test imports from |
| 2 | 29 implementation lanes needing only joint sequences | Parallel | Wave 0 except W0.M; own Wave-1 test pinned |
| 3 | 9 implementation lanes needing W0.M or a Wave-2 skill | Parallel | W0.M merged (or the named Wave-2 lane merged) |
| 4 | 3 robot_bt composition lanes | Parallel | The leaf skills they name are merged |

A wave number is the earliest start. A Wave-3 lane whose only gate is W0.M (C2 first) starts the moment W0.M merges, even while Wave 2 is running.

Dispatch order inside a wave follows the inventory score: H1 and P4 first in Wave 2, C2 first in Wave 3.

### Wave 0 steps

All Wave-0 work goes on a branch named `capability-migration` in each repo. Each step writes its own tests first, in that repo's `tests/`. No lane runs until the steps it depends on are merged.

**W0.0 Clean bases (dispatcher, no code).**
- The owner of the in-flight HardwareInterface-channels work commits the dirty files in robot_msgs and sim2real. The dispatcher does not commit them itself.
- Create `capability-migration` in robot_msgs, robot_models, robot_skills, sim2real, robot_bt.
- Record the five base shas in the plan's ledger.
- Done when `git status --short` shows only `uv.lock` in each repo.

**W0.1 robot_msgs: persistent gains on `JointCommand`.**
- Add `stiffness: float | None` and `damping: float | None` (SI, None = board default) to `JointCommand`; the controller holds them until the joint's next Command.
- Add `helpers.hold/move_to/move_by(..., stiffness=, damping=)`.
- Files: `control/joint_command.py`, `control/joint_command_controller.py`, `control/helpers.py`, `tests/test_joint_command_gains.py`.
- Unblocks T1, H1 (move kp scale), C4.

**W0.2 robot_msgs: recorded values in the result.**
- `Record(joint, tag, channel="position" | "effort" | "velocity")`.
- `Condition.record` accepts a tuple, so several joints finish one stage together.
- `JointCommandResult.records: Mapping[tag, tuple[(stamp, joint, channel, value)]]` exposes every touch and sample.
- Files: `control/primitives.py`, `control/joint_command_controller.py`, `tests/test_records.py`.
- Unblocks P1 (claw stall position and torque), P2, P5, H1 and H4 (group stage), and every `identify`.

**W0.3 robot_msgs: new predicates and the fault policy.**
- `Drift(joint, max, since="step")`: position moved more than `max` from where the step started. Usable as an `until` predicate and inside `FailWhen`.
- `Ringing(joint, amplitude, cycles, window)`.
- `TrackingError(joints, max, dwell)`.
- `Above(joint, channel, limit)` and `Below(...)` for `temperature`, `voltage`, `effort`. Add `ServoState.temperature` if absent.
- `FaultPolicy` on `JointCommandController`: per joint, on abort either `hold` or `brake`; a governed speed cap.
- Files: `control/primitives.py`, `control/joint_command_controller.py`, `control/servo_state.py`, `tests/test_predicates_0_9.py`, `tests/test_fault_policy.py`.
- Unblocks P7, D2, D3, T1, T3, C9, P1, H7.

**W0.4 robot_msgs: excitation and stock controller modes.**
- `JointCommand` modes `effort_ramp` (rate, limit), `excite` (an `Excitation` message: chirp or multisine, amplitude, band, duration), `relay` (levels, hysteresis), `heat` (d-axis current, backend-specific; a backend without it refuses by name).
- Predicate `RelaySwitches(joint, n)`: the relay has switched `n` times. A relay experiment is one bounded step that ends on `RelaySwitches(n)` or a timeout, then hands back to position control.
- Files: `control/joint_command.py`, new `control/excitation.py`, `control/primitives.py`, `control/joint_command_controller.py`, `control/helpers.py`, `tests/test_excitation.py`.
- Unblocks C6, C9, C11, T1.

**W0.5 robot_msgs: skill input records.**
- `robot_msgs.robot.ObservedState(joints: JointState, homed: Mapping[str, bool], source: str)` and `ObservedState.from_servo_state(state, table)`.
- `robot_msgs.robot.RobotCopy(description, config, parameters)`: a frozen, data-only record.
- `robot_msgs.vision.Sighting(items, base_frame, stamp, refusals)`.
- Files: new `robot/observed_state.py`, `robot/robot_copy.py`, `vision/sighting.py`, the two `__init__.py`, `tests/test_skill_inputs.py`.
- Unblocks P4, H3, H4, T5, P1, P3, P10.
- After W0.5, bump robot_msgs to 0.9.0 in one commit.

**W0.7 sim2real: define-zero on real and sim.**
- `RealConfig(allow_define=False)`: when True, a define goes to the board's exact-output-position call behind the existing bus lock and admission; default stays refused.
- `RackTwinBackend` and `MjcfBackend` honour a define as a frame shift of what they report.
- Tests use a fake board only; nothing opens a device.
- Files: `hardware/real.py`, `hardware/mujoco.py`, `tests/test_define_backends.py`.
- Unblocks H1, H3, H4, P5 on real. The first real define run is Robot Activity's.

**W0.8 sim2real: multi-joint twin backends with hidden truths.**
- `FivebarTwinConfig(world)`: `PilotSim` lifted from the pilot deployment's `sim.py` (hidden encoder offset per joint, stop and brake wire modes, defines honoured).
- `Ur5eTwinConfig(world)`: over `robot_controllers.bench.ur5e.Ur5ePlant`.
- `FullArmContactTwinConfig(world)`: over `sim2real.sim.homing.fullarm_plant.FullArmHomingPlant` (stops, fold contact, belt). It accepts an external push on a limp joint, for H7.
- `ClawTwinConfig(world)`: a 1-DOF MJCF with two hidden stops, a hidden pad offset and an optional item of hidden width.
- Files: new `hardware/fivebar_twin.py`, `hardware/ur5e_twin.py`, `hardware/fullarm_twin.py`, `hardware/claw_twin.py`, `hardware/__init__.py`, `tests/test_twin_backends.py`.
- Records which interpreter can import all four (§4).

**W0.9 robot_models: result types.**
- New package `robot_models/results/`, one frozen `Msg` per file:

  `GraspResult`, `ReleaseResult`, `HoverResult`, `ReadyResult`, `ClawCalibration`, `PayloadMass`, `TurnResolution`, `SignVerdict`, `KinematicCalibration`, `CameraPose`, `AsBuilt`, `MassParameters`, `DetentMap`, `ServoModel`, `BeltPlane` (wraps `robot_msgs.shape.Plane`), `ThermalModel`, `LatencyModel`, `Breakaway`, `JointLimitsReport`, `Gains`, `TrackingReport`, `StopRate`, `SleepResult`.

- Each carries `ok: bool`, `detail: str`, `evidence: Mapping`, plus its typed fields.
- Reuse `StopMap`, `BacklashModel`, `JointZero` from `robot_models.homing.types`.
- Files: `src/robot_models/results/*.py`, `tests/test_results.py`. Bump to 0.4.0.

**W0.10 robot_skills: scaffolding.**
- `recover.py`: `Recover(Skill)` with `__call__(rd, config, parameters, start: JointState) -> JointCommandSequence`.
- `skill.py`: `for_robot` imports every `robot_skills.*` module before scanning, so no lane edits `__init__.py`.
- `home.py`: `homing_result` also reads `result.hardstops` into `HomingResult.stops: StopMap`.
- Empty subpackages `conditions/`, `transforms/`, `inputs/`.
- `tests/twins.py`: `open_twin(name, world)` returns a `HardwareInterface` on a W0.8 backend, `open_devices(names, world)` returns the address-to-interface mapping an `HwCommandSequence` runs on, and `copy_for(name)` returns the description priors and `RobotConfig` a skill is handed.
- `tests/purity.py`: the AST ruler from `test_home_pendulum.py`, callable per module.
- Files: the above, plus `homing_result.py` and `tests/test_scaffolding.py`.

**W0.11 robot_bt: the skill leaf.**
- `skill_leaf(skill, identify, writes=[...])`: a leaf that calls the pure skill, hands the plan to `robot.run(plan)`, calls the pure identify and writes the result to the blackboard. With no robot it is a mock, as today.
- `robot.run(plan)` on the driver: a `JointCommandSequence` goes to `run_sequence`, an `HwCommandSequence` to `run_hw_sequence`.
- Files: new `src/robot_bt/skill_leaf.py`, `src/robot_bt/robot.py`, `tests/test_skill_leaf.py`.

**W0.M robot_msgs and sim2real: the mixed-command sequence (locked shape).**

The types:
- `HwCommandSequence(devices: Mapping[address, kind], steps: tuple[HwStep, ...], name)`. Devices are declared on the sequence.
- `HwStep(address: str, message)`.
- `message` is a closed union, checked in `__post_init__` like `PRIMITIVES`:
  - a `JointCommandSequence` (the joint lane, unchanged; still played by `JointCommandController`);
  - `Capture(tag)`;
  - `GripperCommand(width, max_effort)`;
  - `Configure(key, value)` (calls the device's `configure` channel).
- No free-form string op. Adding a member is a contract change.

Semantics:
- Steps run in order and block: a step starts when the previous one is done. A joint-lane step is done when its sequence ends.
- Capture-after-settle needs no new mechanism: `HwStep("arm", <move_to(pose_k) ending on Settled>)` then `HwStep("cam", Capture(f"pose_{k}"))`.
- Deferred, and absent from this step: concurrency (an explicit group/join on disjoint devices, added when the first skill needs it) and on-the-fly capture (a `Capture` hook on a `Condition`). No lane may assume either.

The runner and the output:
- `run_hw_sequence(devices: Mapping[address, HardwareInterface], plan) -> Recording`. `run_sequence(hw, JointCommandSequence)` is unchanged.
- `Recording.captures[tag]` holds one record per `Capture`: the frame, the joint state at capture, the timestamp and the settle residual.
- `Recording.runs` holds each joint-lane step's `SequenceRun`, in order; `Recording.status` and `reason` say how it ended.
- `identify(rd, recording)` stays pure.

The static check (validation layer a):
- `summarize(plan)` and `check(plan, description) -> list[(reason, why)]`: every address resolves to a declared device of the right kind; joint limits hold; every `Capture` tag is unique; every `Capture` directly follows a joint-lane step whose last Condition is a settle.

The camera twin (validation layer b):
- sim2real `CameraTwinConfig(world)`: a simulated camera that images the markers from the arm twin's true pose through a hidden camera pose, with pixel noise. Plan default: it returns projected marker corners as `FiducialDetection`s in the frame slot, not a rendered image (§8).

Files: new `robot_msgs/control/hw_sequence.py`, `robot_msgs/control/recording.py`, `robot_msgs/sensor/capture.py`, `control/run.py`, `control/__init__.py`, `tests/test_hw_sequence.py`, `tests/test_hw_sequence_check.py`; new `sim2real/hardware/camera_twin.py`, `tests/test_camera_twin.py`.

W0.M is the last Wave-0 step. Nothing in Wave 2 imports it, so Wave 2 may start before it merges.

### Wave 1: acceptance tests

- One test-author subagent per capability writes exactly one file, the acceptance test named in §6.
- It follows `tests/test_home_pendulum.py`: module docstring with the run command and what is held; pure tests first; twin tests under a skip marker; a hidden truth the skill never sees; at least one mutation that makes the gate go red.
- A capture lane's test has three layers: (a) `check(plan, description)` returns no problems, and a plan with a capture not preceded by a settle is refused; (b) the identical plan runs on the twin devices; (c) `identify(recording)` recovers the hidden truth.
- The dispatcher commits each file by pathspec and records its sha256 in `docs/plans/acceptance-hashes.txt`.
- The test must fail (import error or assertion) before the implementation exists. The dispatcher confirms that.
- An implementer never edits its test. If the test is wrong, the implementer reports FAIL with the reason, and a test author fixes it in a new pinned commit.

## 3. Lane rules (part of every brief)

1. **Device-free.** Export `BAM_LANE_NO_DEVICES=1`. Never open a serial port, CAN adapter or camera. Never import a real backend's opener. Never start, stop or reconfigure a live service.
2. **Real hardware is not yours.** Real runs belong to Robot Activity. Your evidence is sim and unit tests.
3. **Own worktree.** Work in `/home/bam/worktrees/capmig/<ID>/<repo>` on branch `lane/<ID>`, created from the committed `capability-migration` head the dispatcher names. Never work in the shared checkout.
4. **Write set.** Edit only the files your brief lists. If you need another file, stop and report it.
5. **Commit by pathspec.** `git commit -- <your files>`. Never `git add -A`, never `git commit -a`.
6. **The acceptance test is read-only.** Do not edit, skip, xfail or weaken it. Do not edit `tests/twins.py` or `tests/purity.py`.
7. **FAIL is a valid result.** If the test cannot pass, report FAIL with the numbers and the cause. Do not bend the skill to the test or the test to the skill.
8. **Purity.** A skill module imports no `HardwareInterface`, no backend, and nothing from robot_msgs at module level (lazy imports inside the call, as in `home_pendulum.py`). The same inputs give a byte-identical plan.
9. **No reactive logic in a skill.** Reaction goes in Conditions; choosing between plans goes in robot_bt; missing expressivity is a request for a robot_msgs command type, reported, never worked around.
10. **Donor code is read, not imported.** Port the pure part. Do not import bam_ws packages from a skill module.
11. **No contract edits.** Lanes never edit robot_msgs, `robot_models/results/`, or sim2real `hardware/`. A needed change is reported as a contract request.
12. **Return the done evidence** your brief lists, and nothing that claims more than it measured.

## 4. Shared conventions

- **House style:** read `src/robot_skills/home.py`, `home_pendulum.py`, `calibration.py` and their tests (commits 73173ac, ecfbaad) before writing.
- **Skill shape:** a function `x_sequence(rd, config, ...)` with a paired `identify_x(rd, runs_or_recording, ...) -> Result`, or a frozen dataclass under an abstract type (`Home`, `Recover`) with `fits` and `configure`.
- **Plan type:** a `JointCommandSequence` when only joints move; an `HwCommandSequence` when the plan also captures, configures or commands a non-joint gripper.
- **Running** is `run_sequence(hw, seq)` or `run_hw_sequence(devices, plan)`, called by the test, never by the skill.
- **Multi-trial searches** (a gain climb, iterative feedback tuning, "come back for what is missing") are an outer loop of pure plans in robot_bt: skill, identify, new parameters, skill.
- **Result types** come from `robot_models.results` (W0.9).
- **Test command** (W0.8 confirms the interpreter; if it differs, `tests/twins.py` names the right one):

  ```
  env -u VIRTUAL_ENV MUJOCO_GL=egl BAM_LANE_NO_DEVICES=1 \
    PYTHONPATH=<wt>/robot_skills/src:<wt-or-base>/robot_msgs/src:<base>/robot_models/src:<base>/sim2real/src \
    /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_<name>.py
  ```

- **Donor read:** `git -C /home/bam/bam_ws show origin/main:<path>`. Local main is behind.
- **Done evidence, every lane:** branch and head sha; `git diff --stat <base>..HEAD`; the acceptance test's sha256; the full pytest output including the printed error against the hidden truth; PASS or FAIL; contract requests; anything not verified.

## 5. Donor path key

All on bam_ws origin/main c9014aeb5 unless a repo is named. Per-file shas are the inventory's.

- `RT` = `src/dev/bam_rack_twin/bam_rack_twin`; `HW` = `RT/hardware`
- `FB` = `src/dev/bam_fivebar/bam_fivebar`
- `FBR` = `src/dev/bam_fivebar_recovery/bam_fivebar_recovery`
- `PID` = `src/core/mdp/setup/bam_pid_tunning/src/bam_pid_tunning`
- `HOM` = `src/core/mdp/setup/bam_homing/src/bam_homing`
- `CAL` = `src/core/mdp/setup/bam_calibration/src/bam_calibration`
- `PLACE` = `src/dev/bam_rack_twin/scripts/place_at`
- `CAD` = `src/dev/bam_cad_descriptions/bam_cad_descriptions`
- `PILOT` = `src/deployments/bam_fb_pilot_nov_28_2026`
- `BUNDLES` = `src/dev/bam_robot_activity/bundles`

Not in git: `~/.local/share/bam_rig_plans/pick_fast`, `hand_eye_refresh`, `claw_soak`, `j2_detent`, `a2b_ladder`. A lane that needs one reads it in place, quotes what it used in its report, and does not copy the folder.

## 6. Capability briefs

Write-set paths are relative to the lane's worktree of the named repo. "W0.x" names the Wave-0 dependency.

### Wave 2 (29 lanes)

#### H1 Hard-stop homing
- **Form:** skill, `Home` implementation. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/home_hardstops.py`.
- **Test (read-only):** `tests/test_home_hardstops.py`.
- **Signature:** `HomeHardstops(Home): __call__(rd, config, params) -> JointCommandSequence`; `homing_result(run.result) -> HomingResult(stops: StopMap)` (from `home.py`).
- **Donor:** `CAD/homing/bam_fb_v2.py` @cf16aa87d (pure recipe); `PILOT/sim.py`, `PILOT/tests/test_home.py`; `HOM/hardstop_seek.py` @e13bf5443; `robot_msgs.control.helpers.find_hardstop`, `find_both_hardstops`.
- **Depends:** W0.1, W0.2, W0.7, W0.8, W0.10.
- **Acceptance:** `fivebar` twin, worlds `sleep` and `stretched`, hidden encoder offset per joint. Every define within 0.1 deg of the true stop; arm ends held at READY. Mutation: a define 1 deg off fails the frame gate. Pure: `fits` is true for bam_fb_v2 and the UR wrist rig, false for the pendulum and UR5e.
- **Generality:** BAM FB, UR wrist rig, claw, rack stops. UR5e: not applicable (no stops). Pendulum: not applicable (H2).
- **Extra evidence:** per-joint frame error in deg for both worlds.

#### P4 Return to READY
- **Form:** skill, `Recover` implementation. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/return_to_ready.py`.
- **Test:** `tests/test_return_to_ready.py`.
- **Signature:** `ReturnToReady(Recover): __call__(rd, config, params, start: JointState) -> JointCommandSequence`; `at_ready(rd, run) -> ReadyResult`.
- **Donor:** `HW/fullarm_return_home.py` @f171e7716; `HW/stop_clearance.py` @fe1ce91c6; `HW/repick.py` (`claw_to_ready`).
- **Depends:** W0.5, W0.8, W0.9, W0.10.
- **Acceptance:** `fivebar` twin from 10 seeded starts the skill is told only through `start`. Ends within the READY tolerance on truth; no joint's stop clearance ever decreases below its start value (the ratchet). Mutation: a `start` that lies by 20 deg must end `at_ready.ok == False`. Byte-identical per input.
- **Generality:** UR5e (description-driven planner; the ratchet needs a clearance model per cell), BAM FB. Pendulum: trivial one-joint case, include it.
- **Extra evidence:** minimum clearance per start.

#### H3 Five-bar fold escape
- **Form:** skill, `Recover` implementation. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/fold_escape.py`.
- **Test:** `tests/test_fold_escape.py`.
- **Signature:** `FoldEscape(Recover): __call__(rd, config, params, start) -> JointCommandSequence`.
- **Donor:** `FBR/home.py` @3af3a60d3, `FBR/commands.py` @73686d467; `HW/fivebar_home.py` @39d07d49e.
- **Depends:** W0.5, W0.8 (`fullarm_contact`), W0.10.
- **Acceptance:** `fullarm_contact` twin started in the F08 fold. Ends at home on truth with the loop on the correct branch. `fits` false for UR5e and pendulum. Mutation: skipping the limp settle leaves the crank folded and the gate red.
- **Generality:** five-bar only.

#### H4 Blind recovery
- **Form:** skill, `Recover` implementation. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/recover_blind.py`.
- **Test:** `tests/test_recover_blind.py`.
- **Signature:** `RecoverBlind(Recover): __call__(rd, config, params, start=None) -> JointCommandSequence`.
- **Donor:** `FBR/routine.py` @5e372ed45, `FBR/steps.py` @7160ca197 (`to_robot_msgs()`).
- **Depends:** W0.2, W0.7, W0.8, W0.10.
- **Acceptance:** `fullarm_contact` twin, a seeded grid of unknown starts with hidden offsets. J2 and C1 defines within 0.1 deg of truth; ends at home. `c1_contact_rad` is a parameter; the test sets the twin's hidden value and hands the skill the nominal.
- **Generality:** five-bar only.
- **Extra evidence:** state plainly that `c1_contact_rad` is unmeasured on the real arm.

#### H7 Manual stall zero
- **Form:** identify-first skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/manual_zero.py`.
- **Test:** `tests/test_manual_zero.py`.
- **Signature:** `manual_zero_sequence(rd, config) -> JointCommandSequence`; `identify_zero(rd, run) -> JointZero`.
- **Donor:** `HW/manual_stall_zero.py` @a3a12ac7d (`solve()` is the pure part).
- **Depends:** W0.2, W0.3 (`Drift` as an `until` predicate), W0.8 (`fullarm_contact` with an external push).
- **How the person is waited for:** joint lane only. Each joint goes limp; the step waits until it has travelled (`Drift`) and then settled, under a long timeout; the plateau is recorded. The instruction to the person is the step's `label`. There is no operator-wait message.
- **Acceptance:** `fullarm_contact` twin; the test plays the person by pushing the limp joints onto their stops. Zero within 0.2 deg of the hidden stop plateau. No push before the timeout aborts by name.
- **Generality:** UR5e (if it has stops), BAM FB.

#### C5 Cogging / J2 detent fit
- **Form:** identify-first skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/detents.py`.
- **Test:** `tests/test_detents.py`.
- **Signature:** `detent_sweep_sequence(rd, config, joint) -> JointCommandSequence`; `identify_detents(rd, runs) -> DetentMap`.
- **Donor:** `PID/cog_phase.py` @077e0d5a9; `HW/j2_detent_ff.py` @25c628d16.
- **Depends:** W0.2, W0.9.
- **Acceptance:** pendulum twin with a hidden 50-per-rev detent torque injected by a backend wrapper (like `TorqueOffset` in the pendulum test). Phase within 5 percent of a period; amplitude within 10 percent. Mutation: a one-direction sweep misses by more.
- **Generality:** any cogging motor: pendulum, BAM FB J2, UR5e.

#### T2 Tracking check
- **Form:** skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/tracking_check.py`.
- **Test:** `tests/test_tracking_check.py`.
- **Signature:** `tracking_check_sequence(rd, config) -> JointCommandSequence`; `identify_tracking(rd, runs) -> TrackingReport`.
- **Donor:** `BUNDLES/first_powered`, `BUNDLES/workspace_sweep_*`, `BUNDLES/a2b_speed_ladder` @7fccc81c9; `HW/wrist_ab.py`; `/home/bam/robot_diagnostics` (441cbb0) stock tracking module (locate it).
- **Depends:** W0.8, W0.9.
- **Acceptance:** `fivebar` and `ur5e` twins. The reported RMS error matches the truth-computed RMS within 5 percent. Mutation: a twin with halved kp must fail the report's gate.
- **Generality:** UR5e, BAM FB, pendulum.

#### C7 Backlash identification
- **Form:** skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/backlash.py`.
- **Test:** `tests/test_backlash.py`.
- **Signature:** `backlash_sequence(rd, config, joint) -> JointCommandSequence`; `identify_backlash(rd, runs) -> BacklashModel`.
- **Donor:** `src/dev/bam_fb_test_rig/bam_fb_test_rig/backlash.py` @071a8dbcb; `RT/backlash.py`; `/home/bam/backlash_identification_agent` @32e541e.
- **Depends:** W0.2.
- **Acceptance:** rack twin with a hidden gap (the twin's `gap_joint`). Dead band within 10 percent of the hidden gap. Mutation: a single-direction sweep reads zero gap.
- **Generality:** UR5e, BAM FB, pendulum.

#### C10 Command / bus delay
- **Form:** identify-first skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/delay_probe.py`.
- **Test:** `tests/test_delay_probe.py`.
- **Signature:** `delay_probe_sequence(rd, config) -> JointCommandSequence`; `identify_delay(rd, runs) -> LatencyModel`.
- **Donor:** `/home/bam/robot_controllers` @f32ab2b `calibration.py`; sim2real `command_delay_scan` (locate it).
- **Depends:** W0.9.
- **Acceptance:** rack twin with a hidden `command_delay_s`. Recovered within one host period. Mutation: a second hidden delay gives a different answer by the same margin.
- **Generality:** UR5e, BAM FB, pendulum.

#### T4 Claw soak
- **Form:** skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/claw_cycle.py`.
- **Test:** `tests/test_claw_cycle.py`.
- **Signature:** `claw_cycle_sequence(rd, config, n) -> JointCommandSequence`; `identify_bus_stops(rd, run) -> StopRate`.
- **Donor:** `HW/claw_soak.py` @f4a26ba56.
- **Depends:** W0.8 (`claw`), W0.9.
- **Acceptance:** `claw` twin, n = 20. Sequence has exactly n open/close pairs. A backend wrapper that drops k hidden exchanges makes `StopRate` report k.
- **Generality:** any gripper driven as a joint. A UR5e Robotiq needs `GripperCommand` (W0.M); out of scope here.

#### P6 Self-weigh
- **Form:** identify-first skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/self_weigh.py`.
- **Test:** `tests/test_self_weigh.py`.
- **Signature:** `weigh_sequence(rd, config) -> JointCommandSequence`; `identify_payload(rd, run_empty, run_held) -> PayloadMass`.
- **Donor:** `HW/self_weigh.py` @89c47112a.
- **Depends:** W0.8, W0.9.
- **Acceptance:** `ur5e` twin (its model takes `payload_kg`) with a hidden payload. Mass within 10 percent. Mutation: using two legs instead of four leaves friction in and misses.
- **Generality:** UR5e, BAM FB.

#### P8 Fast legs retime
- **Form:** plan transform. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/transforms/retime.py`.
- **Test:** `tests/test_retime.py`.
- **Signature:** `retime(rd, sequence, limits) -> JointCommandSequence`.
- **Donor:** `HW/pick_fast_legs.py` @787018e4d.
- **Depends:** W0.10.
- **Acceptance:** pure. Output visits the same waypoints, never exceeds any limit in `limits`, is shorter than the input on a free leg, and leaves guarded steps (any step with a contact Condition) byte-identical. Then one `fivebar` run shows the end pose is unchanged on truth.
- **Generality:** UR5e, BAM FB, pendulum.

#### C4 Gravity / mass identification
- **Form:** skill, plus one BT outer loop. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/mass_id.py`; robot_bt `subtrees/IdentifyMasses.xml`, `leaves/identify_masses.py`.
- **Test:** robot_skills `tests/test_mass_id.py`; robot_bt `tests/test_identify_masses_tree.py`.
- **Signature:** `mass_id_sequence(rd, config, poses) -> JointCommandSequence`; `identify_masses(rd, runs) -> MassParameters` (with `missing: tuple[str, ...]` for the next round).
- **Donor:** `FB/massid.py` @44ccb82b2, `FB/identify.py`; `src/dev/bam_ur_wrist/bam_ur_wrist/identify.py` @b354833dc; `PID/j1_moment.py`; sim2real `calibration/feedforward.py`.
- **Depends:** W0.1, W0.8, W0.9, W0.11.
- **Acceptance:** `fivebar` twin with hidden link-mass factors (`FivebarTruth`). Gravity torque predicted at 10 held-out poses within 5 percent. Mutation: holds without dither leave Coulomb friction in and fail. The tree test shows a second round is requested when `missing` is non-empty.
- **Generality:** UR5e, BAM FB, pendulum.

#### C6 Servo dynamics and friction ID
- **Form:** skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/servo_id.py`. Do not edit `calibration.py`.
- **Test:** `tests/test_servo_id.py`.
- **Signature:** `servo_id_sequences(rd, config, joint, experiments) -> tuple[JointCommandSequence, ...]`; `identify_servo(rd, runs) -> ServoModel`.
- **Donor:** `HW/experiments.py` @f7f76d0fa; `RT/identify.py` @425561768; sim2real pendulum pipeline (locate it); `/home/bam/robot_trajectories` `kinds/friction_id.py`.
- **Depends:** W0.4, W0.9.
- **Acceptance:** rack twin of record with hidden armature, damping, friction and gravity. Each within 5 percent. Mutation: the heavier world fails the ruler (as in `test_calibrate.py`).
- **Generality:** one joint at a time on UR5e, BAM FB, pendulum.

#### C8 Belt plane probe
- **Form:** skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/belt_plane.py`.
- **Test:** `tests/test_belt_plane.py`.
- **Signature:** `belt_plane_sequence(rd, config, grid) -> JointCommandSequence`; `identify_belt_plane(rd, runs) -> BeltPlane`.
- **Donor:** sim2real `models/conveyor_belt.py` (plane probe); robot_trajectories touch-down generator (locate it).
- **Depends:** W0.2, W0.8 (`fullarm_contact` with belt), W0.9.
- **Acceptance:** hidden plane (height and two tilts). Height within 0.5 mm, tilt within 0.1 deg. Each descent stops on a contact Condition. Mutation: a 3-point grid on a line cannot fit and is refused by name.
- **Generality:** UR5e, BAM FB.
- **Note:** IK is called inside the skill at plan time; name the IK source you used.

#### C9 Thermal ID and burst budget
- **Form:** skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/thermal.py`.
- **Test:** `tests/test_thermal.py`.
- **Signature:** `thermal_sequence(rd, config, joint) -> JointCommandSequence`; `identify_thermal(rd, runs) -> ThermalModel`.
- **Donor:** `HW/thermal.py` @bff6c090c; `/home/bam/robot_thermal` @928622d `fit.py`, `burst.py`.
- **Depends:** W0.3 (`Above(temperature)`), W0.4 (`heat`), W0.9.
- **Acceptance:** a kinematic backend wrapped with a hidden two-node thermal model that answers the `heat` mode. Thermal resistance and time constant within 10 percent. The sequence carries a temperature `FailWhen`; a hot hidden world aborts by name.
- **Generality:** needs a heat mode per backend; moteus only today.
- **Extra evidence:** the twin is synthetic; say so.

#### C11 Breakaway torque
- **Form:** skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/breakaway.py`.
- **Test:** `tests/test_breakaway.py`.
- **Signature:** `breakaway_sequence(rd, config, joint) -> JointCommandSequence`; `identify_breakaway(rd, runs) -> Breakaway`.
- **Donor:** sim2real UR-wrist rig routine (locate it); robot_trajectories `kinds/breakaway_torque_ramp.py`.
- **Depends:** W0.4 (`effort_ramp`), W0.9.
- **Acceptance:** rack twin with hidden `frictionloss_nm`. Both directions within 10 percent. Mutation: one direction only cannot separate a gravity offset and fails.
- **Generality:** UR5e, BAM FB, pendulum.

#### C12 Physical joint-limit probe
- **Form:** skill, plus one BT outer loop. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/limit_probe.py`; robot_bt `subtrees/ProbeJointLimits.xml`, `leaves/probe_joint_limits.py`.
- **Test:** robot_skills `tests/test_limit_probe.py`; robot_bt `tests/test_probe_joint_limits_tree.py`.
- **Signature:** `limit_probe_sequence(rd, config, joint, rung) -> JointCommandSequence`; `identify_limits(rd, runs) -> JointLimitsReport`.
- **Donor:** `/home/bam/joint_limit_agent` @04ed45c.
- **Depends:** W0.3, W0.9, W0.11.
- **Acceptance:** pendulum twin with hidden velocity and torque limits. Relative error under 0.10 (the donor's target; it reached 0.131, so FAIL is plausible). The tree stops escalating at the first rung that trips.
- **Generality:** UR5e, BAM FB, pendulum.

#### T1 PID auto-tune / gain ladder
- **Form:** skill, plus one BT outer loop. **Effort:** L.
- **Create:** robot_skills `src/robot_skills/gain_ladder.py`; robot_bt `subtrees/TuneGains.xml`, `leaves/tune_gains.py`.
- **Test:** robot_skills `tests/test_gain_ladder.py`; robot_bt `tests/test_tune_gains_tree.py`.
- **Signature:** `relay_sequence(rd, config, joint, switches) -> JointCommandSequence`; `gain_ladder_sequences(rd, config, joint, rungs) -> tuple[JointCommandSequence, ...]`; `identify_gains(rd, runs) -> Gains`.
- **Donor:** `PID/tune.py` @ba4043974; `HW/gain_ladder.py` @a3a12ac7d, `HW/j1_gains.py`; `/home/bam/pidtuna` @00e8c8c.
- **Depends:** W0.1, W0.3 (`Ringing`), W0.4 (`relay`, `RelaySwitches`), W0.9, W0.11.
- **How feedback is packaged:** the relay is a controller mode inside one bounded experiment (position control, then relay until `RelaySwitches(n)` or a timeout, then position control again), followed by a pure fit. The climb across rungs, and any iterative feedback tuning, is the outer loop in `TuneGains.xml`.
- **Acceptance:** rack twin of record. The relay sequence has exactly one relay step and ends on `RelaySwitches`. `identify_gains` on the relay run recovers ultimate gain and period within 10 percent of the twin's computed values. Each ladder rung carries a `Ringing` FailWhen. The tree climbs, stops at the first ringing rung and writes the last good gains. Held-out step response overshoot under the gate. Mutation: with the `Ringing` guard removed, the ladder passes a rung that rings on truth.
- **Generality:** UR5e, BAM FB, pendulum, one joint at a time.

#### P1 Grasp and lift
- **Form:** skill. **Effort:** L.
- **Create:** robot_skills `src/robot_skills/grasp.py`.
- **Test:** `tests/test_grasp.py`.
- **Signature:** `grasp_sequence(rd, config, sighting, item, *, parameters=None) -> JointCommandSequence`; `identify_grasp(rd, run) -> GraspResult(held, gap_mm, slip)`.
- **Donor:** `HW/first_grasp.py` @1bf53fffa (`first_grasp_moves()` is the pure part; do not port the runner).
- **Depends:** W0.2, W0.3 (`Drift`), W0.5 (`Sighting`), W0.8 (`claw`, `fivebar`), W0.9.
- **Acceptance:** two parts, because no single twin has arm, claw and item. On `fivebar`: the arm legs reach the hover and descent poses on truth. On `claw` with a hidden item width: `held` true and `gap_mm` within 0.5 mm; on the empty world: `held` false. Mutation: an item that slips after close (wrapper) gives `slip` true. No retry logic in the module (AST: no loops over runs).
- **Generality:** BAM FB now. UR5e with a Robotiq needs an `HwCommandSequence` with `GripperCommand` (W0.M); report it as a follow-up, do not build it.
- **Note:** claw and arm moves are sequential. Opening the claw while the arm moves needs the deferred group/join; do not emulate it.

#### P2 Place / release
- **Form:** skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/place.py`.
- **Test:** `tests/test_place.py`.
- **Signature:** `place_sequence(rd, config, grasp, spot) -> JointCommandSequence`; `identify_release(rd, run) -> ReleaseResult(claw_empty)`; `choose_spot(rd, config, grasp, spots) -> spot` (pure chooser).
- **Donor:** `HW/first_grasp.py` (`plan_place`); `PLACE/place_target.py` @78987b12d; `PLACE/place_gate.py` @5f6b356fc.
- **Depends:** W0.2, W0.8, W0.9.
- **Acceptance:** `claw` twin: after open with the item gone, `claw_empty` true; with a hidden stuck item, false. `fivebar`: the place pose is reached on truth and lies inside the proven J1 band. Fall-through to the next spot is absent from the module.
- **Generality:** UR5e, BAM FB.

#### P7 Lift slip / carry drop watch
- **Form:** Condition. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/conditions/slip.py`.
- **Test:** `tests/test_slip_condition.py`.
- **Signature:** `slip_watch(rd, config, joint="claw", parameters=None) -> FailWhen` wrapping `Drift(joint, max)`.
- **Donor:** `HW/first_grasp.py` (`SlipWatch`); `HW/carry_watch.py` @8120cc57d.
- **Depends:** W0.3.
- **Acceptance:** `claw` twin holding an item. A hidden slip of 2x the threshold aborts the sequence naming the slip within 3 ticks; a slip of 0.5x does not. Zero false aborts over 10 clean lifts.
- **Generality:** UR5e, BAM FB.

#### D1 Contact / collision detection
- **Form:** Condition. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/conditions/collision.py`.
- **Test:** `tests/test_collision_condition.py`.
- **Signature:** `collision_guard(rd, config, joints, parameters=None) -> tuple[FailWhen, ...]` built on `InCollision`; `detector_settings(rd, config) -> Mapping` (the per-robot thresholds a controller's `detector=` is built from).
- **Donor:** `/home/bam/collision_detection_agent` @d258f67; `HW/first_grasp.py` (`ContactWatch`).
- **Depends:** W0.8.
- **Acceptance:** `ur5e` twin with a hidden obstacle contact injected at a hidden time. Detection latency at or under 40 ms; zero false alarms on 10 free moves.
- **Generality:** UR5e, BAM FB.
- **Note:** the stateful detector class is not written here. Report where it should live (plan default: robot_controllers); that is a contract request.

#### D2 JTC fault detection
- **Form:** Condition. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/conditions/tracking_fault.py`.
- **Test:** `tests/test_tracking_fault_condition.py`.
- **Signature:** `tracking_fault(rd, config, joints, parameters=None) -> FailWhen` wrapping `TrackingError`.
- **Donor:** `/home/bam/jtc_diagnostics_agent` @2547a78; robot_diagnostics stock JTC module (locate it).
- **Depends:** W0.3, W0.8.
- **Acceptance:** `ur5e` twin following a tape; a hidden torque loss at a hidden time. Aborts within 40 ms naming the joint; zero false alarms on 10 clean follows.
- **Generality:** UR5e, BAM FB, pendulum.

#### D3 ArmSafety abort classes
- **Form:** Condition and controller policy. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/conditions/arm_safety.py`.
- **Test:** `tests/test_arm_safety_policy.py`.
- **Signature:** `fault_policy(rd, config, parameters=None) -> FaultPolicy`; `admission_guards(rd, config) -> tuple[FailWhen, ...]`.
- **Donor:** `HOM/arm_safety.py` @01a2d07de and its tests under `src/core/mdp/setup/bam_homing/tests/test_arm_safety_*.py`.
- **Depends:** W0.3 (`FaultPolicy`), W0.8.
- **Acceptance:** `fivebar` twin. On an injected abort, gravity-loaded joints (J1, J2, C1) are held and never braked or limp; the truth shows they move less than 1 deg in the next second. Mutation: a brake-everything policy lets J2 fall and fails.
- **Generality:** UR5e, BAM FB.

#### H2 Pendulum bottom home (done)
- **Form:** skill, already pure. **Effort:** S (verify only).
- **Create:** nothing.
- **Test:** existing `tests/test_home_pendulum.py`, unchanged.
- **Signature:** `HomePendulumBottom(Home) -> JointCommandSequence` (73173ac).
- **Depends:** W0.7 and W0.10 merged (to confirm nothing regressed).
- **Acceptance:** the existing suite passes on the `capability-migration` head, including 0.1 deg against the hidden bottom.
- **Generality:** any gravity-hung joint.
- **Extra evidence:** the printed errors; a one-line note that the real CAN 11 run is not done and is Robot Activity's.

#### H8 Frame check / frame carry / zero writer
- **Form:** non-skill (homed-state bookkeeping). **Effort:** S.
- **Create:** robot_models `src/robot_models/homing/frames.py`.
- **Test:** robot_models `tests/test_homing_frames.py`.
- **Signature:** `frame_check(config, last_verified) -> FrameVerdict`; `carry_frame(config, rest: JointState) -> RobotConfig`; `shift_zero(config, joint, delta) -> RobotConfig`. All pure; none returns a sequence.
- **Donor:** `HW/framecheck.py` @57d6ee853, `HW/frame_carry.py`, `HW/zero_writer.py` @3c9b1f98f.
- **Depends:** W0.5.
- **Acceptance:** pure. A board that re-latched by one rotor turn (36 deg) is refused by name; a carried frame round-trips; nothing writes a file or imports a backend (AST).
- **Generality:** UR5e, BAM FB, pendulum.

#### P10 Belt look / sighting
- **Form:** non-skill (a skill input). **Effort:** S.
- **Create:** robot_skills `src/robot_skills/inputs/sighting.py`.
- **Test:** `tests/test_sighting_input.py`.
- **Signature:** `sighting_from_look(look: Mapping) -> Sighting`.
- **Donor:** `HW/belt_look.py` @0c82dc0e7; `RT/belt_perception.py` @9eb2e9fee (output format only; no perception code is ported).
- **Depends:** W0.5.
- **Acceptance:** pure. A recorded look fixture converts to a `Sighting` with centres in the base frame and named refusals preserved; a look with no items gives an empty, valid `Sighting`. The module emits no sequence and imports no camera.
- **Generality:** any cell with an overhead camera.

#### O2 Grasp pose synthesis
- **Form:** non-skill (a skill input). **Effort:** S.
- **Create:** robot_skills `src/robot_skills/inputs/grasp_pose.py`.
- **Test:** `tests/test_grasp_pose_input.py`.
- **Signature:** `grasp_pose_input(candidate: Mapping) -> robot_msgs.manipulation.GraspPose`.
- **Donor:** `/home/bam/grasp_agent` @1acd39c; `src/dev/bam_grasp_worlds` @4d9620485.
- **Depends:** none beyond W0.10.
- **Acceptance:** pure. A grasp_agent output fixture converts to a valid `GraspPose`; an out-of-reach candidate is passed through unchanged (reach is the skill's check, not the adapter's).
- **Generality:** UR5e, BAM FB.

### Wave 3 (9 lanes)

The first seven return an `HwCommandSequence` and take a `Recording` in `identify`. Their tests have the three layers of §2 (static check, twin run, hidden truth). Every capture follows a move that ends on `Settled`.

#### C2 Hand-eye / overhead camera pose
- **Form:** skill, plus one BT outer loop. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/hand_eye.py`; robot_bt `subtrees/RefreshHandEye.xml`, `leaves/refresh_hand_eye.py`.
- **Test:** robot_skills `tests/test_hand_eye.py`; robot_bt `tests/test_refresh_hand_eye_tree.py`.
- **Signature:** `hand_eye_sequence(rd, config, camera) -> HwCommandSequence`; `identify_hand_eye(rd, recording) -> CameraPose`.
- **Plan shape:** for each of about 12 stops, `HwStep("arm", move_to(pose_k) ending on Settled)` then `HwStep(camera, Capture(f"pose_{k}"))`.
- **Donor:** `RT/hand_eye_overhead.py` @dc349298c; `HW/fullarm_stops.py` @265d451ce; `~/.local/share/bam_rig_plans/hand_eye_refresh` (not in git).
- **Depends:** W0.M, W0.8, W0.9, W0.11.
- **Acceptance:** (a) `check` passes; a mutant plan with a capture after an unsettled move is refused. (b) Runs on `fivebar` plus `camera` twin; the recording has one record per tag with frame, joint state, timestamp and settle residual. (c) Held-out reprojection gives position within 1 mm and rotation within 0.2 deg of the hidden camera pose. The tree promotes a pose only when the held-out score passes, and refuses a pose older than 24 h.
- **Generality:** UR5e, BAM FB.

#### C1 Kinematic calibration
- **Form:** skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/kinematic_calibration.py`.
- **Test:** `tests/test_kinematic_calibration.py`.
- **Signature:** `kinematic_calibration_sequence(rd, config, routine) -> JointCommandSequence | HwCommandSequence` (the camera-tag routine returns the latter); `identify_kinematics(rd, recording_or_runs) -> KinematicCalibration`.
- **Donor:** `CAL/procedure.py` @1b7ddd300, `CAL/patent.py`, `CAL/ur_patent_fit.py`, `CAL/ur_dh.py`; `/home/bam/kinematic_calibration_agent` @5916065; robot_trajectories `kinds/kinematic_calibration_pose_set.py`.
- **Depends:** W0.M (camera-tag routine only), W0.8, W0.9.
- **Acceptance:** `ur5e` twin with hidden link-frame errors. Tool position error at held-out poses falls from the hidden level (about 2.8 mm) to under 0.4 mm. The encoder-only routines run on `JointCommandSequence` alone. Mutation: a pose set confined to one plane is refused as unobservable.
- **Generality:** UR5e and BAM FB (the UR-to-BAM point); sim-proven only.
- **Extra evidence:** which routines were run; the closed-chain two-robot form is out of scope, say so.

#### C3 ArUco as-built check
- **Form:** skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/aruco_check.py`.
- **Test:** `tests/test_aruco_check.py`.
- **Signature:** `aruco_check_sequence(rd, config, camera) -> HwCommandSequence`; `identify_as_built(rd, recording) -> AsBuilt`.
- **Donor:** `HW/aruco_capture.py` @a3a12ac7d, `HW/claw_poses.py`; `RT/fivebar_asbuilt.py` @2634078e8, `RT/calib.py` @f45533b35; sim2real `fit/aruco.py`; `/home/bam/aruco_bundle_adjustment_agent` @15778db (dirty; read committed files only).
- **Depends:** W0.M, W0.8, W0.9.
- **Acceptance:** `ur5e` plus `camera` twin with hidden sticker poses and joint offsets. Sticker positions within 0.5 mm; joint offsets within 0.05 deg.
- **Generality:** UR5e, BAM FB.

#### P3 Hover probe and gates
- **Form:** skill, with a plan transform for the J2 aim. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/hover.py`.
- **Test:** `tests/test_hover.py`.
- **Signature:** `hover_sequence(rd, config, sighting, camera) -> HwCommandSequence`; `identify_hover(rd, recording) -> HoverResult(gates)`; `aim_j2_detent(rd, plan, detents: DetentMap) -> plan`.
- **Donor:** `HW/repick.py`, `HW/first_grasp.py` (`hover_gates`, `find_hover`) @1bf53fffa; `HW/hover_j2_aim.py` @9472ffca3.
- **Depends:** W0.M (SEEN gate), W0.5, W0.8, W0.9.
- **Acceptance:** `fivebar` plus `camera` twin. LATERAL and VERTICAL gates agree with truth within 0.5 mm; SEEN is false when the item is hidden from the camera twin. `aim_j2_detent` changes only J2 targets inside joint-lane steps and is the identity for an empty `DetentMap`.
- **Generality:** gates on UR5e and BAM FB; the aim is BAM J2 only.

#### H5 Power-up turn resolution
- **Form:** identify-first skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/turn_resolution.py`.
- **Test:** `tests/test_turn_resolution.py`.
- **Signature:** `crank_probe_sequence(rd, config, camera) -> HwCommandSequence`; `identify_turns(rd, recording) -> TurnResolution`.
- **Donor:** `FB/homing.py` @770cd6e0e; `FB/crank_probe.py` @cdd25eaee.
- **Depends:** W0.M, W0.8, W0.9.
- **Acceptance:** `fivebar` twin with hidden whole-turn offsets (multiples of 36 deg, both signs). Every joint's turn recovered across 10 seeds. Mutation: without the camera agreement, two candidate turns tie and the result says ambiguous instead of guessing.
- **Generality:** BAM FB; any geared joint with a multi-turn ambiguous encoder.

#### H6 J1 sign check
- **Form:** identify-first skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/sign_check.py`.
- **Test:** `tests/test_sign_check.py`.
- **Signature:** `sign_check_sequence(rd, config, joint, camera) -> HwCommandSequence`; `identify_sign(rd, recording) -> SignVerdict`.
- **Plan shape:** settle, capture `before`; nudge, settle, capture `after`. Two settled captures, no capture during motion.
- **Donor:** `HW/j1_sign_check.py` @063b2b810, `HW/j1_nudge.py` @ec82801ea.
- **Depends:** W0.M, W0.8, W0.9.
- **Acceptance:** twin with the joint's sign hidden as +1 or -1. Verdict correct for both; torque and camera evidence must agree, and a sabotaged camera makes the verdict "disagree", not a guess.
- **Generality:** UR5e, BAM FB, pendulum.

#### O1 Camera exposure / intrinsics wizards
- **Form:** non-skill (camera device's settings through `Configure`). **Effort:** S.
- **Create:** sim2real `src/sim2real/hardware/camera_settings.py`.
- **Test:** sim2real `tests/test_camera_settings_o1.py`.
- **Signature:** `camera_settings(camera_rd) -> Mapping[str, Value]`; `exposure_probe_sequence(camera, exposures) -> HwCommandSequence` (`Configure` then `Capture` per exposure, camera device only); `locked_settings(recording) -> CameraSettings` (pure fit of exposure, gain, white balance).
- **Donor:** `src/core/mdp/setup/bam_camera_calibration` @ea6ea7faa; `/home/bam/aruco_camera_calibration_agent` @5031a63 (dirty; committed files only); sim2real `fit/camera_rgb.py`.
- **Depends:** W0.M (`Configure`, `Capture`, `camera` twin).
- **Acceptance:** `camera` twin with a hidden exposure response. The probe plan sets, reads back and captures at each exposure; the fit picks the hidden best exposure; an out-of-range value is refused. No joint-lane step is produced. The static check's "capture follows a settle" rule must not apply to a plan with no arm device; if `check` refuses it, report a contract request.
- **Generality:** any camera device.
- **Note:** this lane is the one exception to rule 11's ban on `sim2real/hardware/`: it creates this one new file and edits no existing one.

#### P5 Claw prepare / claw stop find
- **Form:** skill, a `HomeHardstops` implementation. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/home_claw.py`.
- **Test:** `tests/test_home_claw.py`.
- **Signature:** `HomeClawStops(HomeHardstops): __call__(rd, config, params) -> JointCommandSequence`; `identify_claw(rd, run) -> ClawCalibration(pad_mm, range)`.
- **Donor:** `HW/claw_jog.py` @a3a12ac7d; `HW/first_grasp.py` (`claw_seek_check`, `claw_pad_mm_from_seek`).
- **Depends:** H1 merged; W0.2, W0.8 (`claw`), W0.9.
- **Acceptance:** `claw` twin with hidden stops and pad offset. Closed stop within 5 mrad; range within 0.5 deg of the hidden 87.6 deg class value; `pad_mm` within 0.2 mm. A false stop (hidden obstruction) is refused by the span check.
- **Generality:** any gripper driven as a joint.

#### T5 Sleep limp / wake
- **Form:** skill. **Effort:** S.
- **Create:** robot_skills `src/robot_skills/sleep.py`.
- **Test:** `tests/test_sleep.py`.
- **Signature:** `Sleep(Recover): __call__(rd, config, params, start) -> JointCommandSequence`; `Wake(Recover)` likewise; `asleep(rd, run) -> SleepResult`.
- **Donor:** `HW/sleep_limp.py` @43790ab26.
- **Depends:** P4 merged (reuse its planner by import); W0.5, W0.8.
- **Acceptance:** `fivebar` twin. Sleep ends at the `sleep_limp` pose then braked; after release the truth moves less than 2 deg (it is the gravity bowl). Wake returns to READY. Mutation: braking away from the bowl lets the arm fall more than 2 deg and fails.
- **Generality:** UR5e, BAM FB.

### Wave 4 (3 lanes)

#### R1 Recover to READY (state-chosen)
- **Form:** robot_bt subtree. **Effort:** M.
- **Create:** robot_bt `subtrees/RecoverToReady.xml`, `leaves/recover_to_ready.py` (replace the mock), `leaves/fold_escape.py`, `leaves/recover_blind.py`, `leaves/return_to_ready.py`, `scenarios/recover_*.json`.
- **Test:** robot_bt `tests/test_recover_to_ready_tree.py`.
- **Signature:** `Fallback(ReturnToReady, FoldEscape, RecoverBlind, HomeHardstops)`, each a `skill_leaf`.
- **Donor:** `/home/bam/robot_recovery_skill_agent` @4cb3e3b; robot_skills `recovery.py` (the wrapper being replaced).
- **Depends:** P4, H3, H4, H1 merged; W0.11.
- **Acceptance:** mock scenarios show the fall-through order and that a success stops the chain. With a robot on the `fullarm_contact` twin: 5 of 5 cold starts end at READY on truth (the donor reached 2 of 5; FAIL is plausible and must be reported with per-start detail).
- **Generality:** the leaf set is per robot; UR5e gets `ReturnToReady` only.

#### T3 Speed ladder / warm-up
- **Form:** robot_bt subtree over a pure skill. **Effort:** M.
- **Create:** robot_skills `src/robot_skills/speed_ladder.py`; robot_bt `subtrees/SpeedLadder.xml`, `leaves/speed_ladder_rung.py`.
- **Test:** robot_skills `tests/test_speed_ladder.py`; robot_bt `tests/test_speed_ladder_tree.py`.
- **Signature:** `speed_ladder_sequences(rd, config, tape, speeds) -> tuple[JointCommandSequence, ...]`; `identify_rung(rd, run) -> TrackingReport`.
- **Donor:** `FB/speed_ladder.py` @44ccb82b2; `/home/bam/warm_up_agent` @4915c8a; robot_skills `trajectory_staging.py` (the imperative version being replaced; do not edit it).
- **Depends:** T2 and D2 merged; W0.3, W0.11.
- **Acceptance:** `ur5e` twin with a hidden speed above which tracking error trips. Every rung carries a `TrackingError` FailWhen; the tree stops at the first tripped rung and reports the last good speed, equal to the highest rung under the hidden limit.
- **Generality:** UR5e, BAM FB, pendulum.

#### P9 Multi-pick session
- **Form:** robot_bt subtree. **Effort:** L.
- **Create:** robot_bt `subtrees/PickCycle.xml`, `subtrees/GraspWithRetry.xml`, `subtrees/PlaceWithFallthrough.xml`, `leaves/look.py`, `leaves/hover.py`, `leaves/grasp.py`, `leaves/place.py`, `leaves/score_pick.py`, `scenarios/pick_cycle_*.json`.
- **Test:** robot_bt `tests/test_pick_cycle_tree.py`.
- **Signature:** `Sequence(Look, Hover?, Grasp, Place, Score)` with a `RecoverToReady` fallback; N cycles.
- **Donor:** `HW/pick_session.py` @605457d61; `~/.local/share/bam_rig_plans/pick_fast` (not in git).
- **Depends:** P1, P2, P3, P10, R1 merged; W0.11.
- **Acceptance:** mock scenarios: a clean cycle; a grasp that fails once then succeeds (one retry, then on); a place whose first spot is refused (falls through to the next); a trip mid-cycle (recovers, then continues); a stale camera pose (refuses to pick). No leaf contains motion logic (each is one `skill_leaf` line).
- **Generality:** UR5e and BAM FB once their leaves are skills.
- **Extra evidence:** this lane has no physics proof; say so.

## 7. Merge and verification

### What the dispatcher checks for every lane

1. `git diff --stat <base>..lane/<ID>` lists exactly the files in the brief's Create line. Any other file: reject.
2. The acceptance test's sha256 equals the pinned value in `docs/plans/acceptance-hashes.txt`.
3. The dispatcher reruns the acceptance test itself, in a fresh worktree of the lane head, with the §4 command. The lane's pasted output is not accepted as proof.
4. The dispatcher reruns the purity ruler over all of `src/robot_skills` and the full existing suite (`test_home_pendulum.py`, `test_calibrate.py`, the scaffolding tests).
5. Determinism: the skill is called twice in separate processes and the plan bytes compared.
6. For a plan that is an `HwCommandSequence`: `check(plan, description)` returns no problems when the dispatcher calls it.
7. `grep` of the diff for `/dev/`, `moteus`, `Fdcanusb`, `RealConfig`, `open_pilot` returns nothing.
8. A FAIL report is recorded as FAIL, with its numbers, and the lane is not merged. It is not retried with a looser test.

### Merge order

1. Wave 0 steps, in the order W0.0, W0.1, W0.2, W0.3, W0.4, W0.5 (then the robot_msgs 0.9.0 bump), W0.7, W0.8, W0.9, W0.10, W0.11, W0.M.
2. After each Wave-0 step: that repo's full suite, then the robot_skills suite against it.
3. Wave 1 tests, all at once (each is one new file).
4. Wave 2 lanes one at a time, fast-forward or rebase only, in score order: H1, P4, then H3, H4, D1, then the rest. After every fifth merge, rerun the whole robot_skills suite.
5. Wave 3 lanes as their gates clear, C2 first.
6. Wave 4: R1, then T3, then P9.
7. Final integration commit by the dispatcher, not a lane: `robot_skills/__init__.py` exports, README index, retire `recovery.py`, `homing.py`, `trajectory_staging.py` and their tests once R1 and T3 have replaced them.

### End state

- 41 rows in a ledger: id, form, lane head sha, PASS or FAIL, the measured error against the hidden truth, what is not verified.
- A list for Robot Activity of the real runs now unblocked, in inventory order: H1 define on the real arm, P4, C2, H2 on CAN 11.

## 8. Risks

### Contract churn
- **Six Wave-0 steps edit `joint_command_controller.py` or the runner** (W0.1 to W0.4 the controller, W0.M `run.py`). They are serial for that reason. A lane that finds a missing predicate or message reports a contract request; it does not patch robot_msgs.
- **The message union is closed.** There is no operator-wait member, so H7 is built in the joint lane. If a later skill truly needs a person's acknowledgement, that is a new union member and a contract change.
- **Deferred features.** Concurrency (group/join) and on-the-fly capture are not in W0.M. P1 keeps claw and arm moves sequential, which is slower than the real pick; scan-while-moving captures are not expressible. The first lane that needs either stops and reports it.
- **The static check's settle rule** assumes an arm device. O1's camera-only plan may trip it; that lane reports it instead of working around it.
- **In-flight HardwareInterface-channels work is uncommitted** in robot_msgs and sim2real. Starting Wave 0 before it lands means a rebase across the same files, and `Configure` depends on it.
- **Two `HomingResult` types.** W0.10 picks one; if robot_models' is chosen instead of the plan default, H1, H4 and P5 tests change.
- **Contract freeze:** after Wave 1 pins the tests, robot_msgs changes need a new pinned test for each lane they touch.

### Sim/real gaps
- **Multi-joint backends do not exist yet** (W0.8). If lifting `PilotSim` or `FullArmHomingPlant` behind a `HardwareBackend` is harder than expected, most of Wave 2 waits.
- **The five-bar twin has no contacts, claw, backlash or cogging.** P1 is proven in two halves; C5 and C9 use injected truths; these prove the identify math, not the physics.
- **The camera twin returns projected marker corners, not a rendered image** (plan default). It proves the plan, the recording and the fit; it does not prove detection, exposure or blur. A rendered-image twin is a follow-up.
- **`MujocoConfig` reaches bam_rack_twin through the local bam_ws checkout**, which is behind origin/main. A twin test may run against older twin code than the donor it was ported from. W0.8 records the checkout sha in the test output.
- **Which interpreter imports all four twins is not established.** W0.8 must settle it before Wave 1 writes run commands.
- **Real define is code only here.** `RealConfig(allow_define=True)` is tested against a fake board. The first real define is a Robot Activity run.
- **`c1_contact_rad` is unmeasured** on the real arm (H4), and the detector class for D1 has no home yet.
- **Sim-only donors:** C1 (kinematic calibration), C8, C10, C11, C12, D1, D2 have never run on hardware. A sim PASS here does not change that.
- **Gates taken from donors that missed them:** C12 (0.131 against 0.10) and R1 (2 of 5 cold starts). Expect honest FAILs.

### Donors not in git, or unstable
- `~/.local/share/bam_rig_plans/pick_fast` (P9) and `hand_eye_refresh` (C2): not in git. The lane quotes what it used. Ask the owner to commit them.
- `aruco_bundle_adjustment_agent` and `aruco_camera_calibration_agent` have uncommitted changes: lanes read committed files only.
- 23 inventory paths were abbreviated; §5 gives the resolved ones. Paths marked "locate it" were not verified and may not exist under that name.
- Inventory shas are per-file last-touch shas. Lanes read `origin/main` c9014aeb5 and report if a file's content differs from what the inventory describes.

### Process
- **Wave 2 is 29 parallel lanes.** If the dispatcher cannot verify that many, batch by score in groups of about 8.
- **Four lanes write in two repos** (C4, C12, T1, C2: robot_skills plus robot_bt). Their write sets are still disjoint from every other lane, but each needs two worktrees and two diffs checked.
- **O1 writes one new file under `sim2real/hardware/`.** It is the only lane allowed there.

### Critical Files for Implementation
- /home/bam/robot_msgs/src/robot_msgs/control/joint_command_controller.py
- /home/bam/robot_msgs/src/robot_msgs/control/primitives.py
- /home/bam/robot_msgs/src/robot_msgs/control/run.py
- /home/bam/sim2real/src/sim2real/hardware/mujoco.py
- /home/bam/robot_skills/src/robot_skills/skill.py
