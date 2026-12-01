# Robot Skills

Reusable robot operations that a script, operator interface, or behavior tree can call. The deployment supplies the robot-specific executor. A behavior tree can invoke one skill through an action leaf or compose several as a subtree.

[Capability migration evidence](reports/capability-migration.html) · [Verification ledger](docs/plans/capability-migration-ledger.md)

## Capability index

The integration branch exposes the entries below. Planners return typed plans for
`robot_msgs.control.run_sequence` or `run_hw_sequence`. Identifiers consume the
resulting recordings. The ledger records the tested twin, the measured error and the
deployment prerequisites for each capability.

| Folder | Operation | Entry points |
| --- | --- | --- |
| [`home/`](src/robot_skills/skills/home) | Home joints and establish encoder references | `Home`, `homing_result`, `HomingResult`, `home_joints`, `HomePendulumBottom`, `crank_probe_sequence`, `identify_turns`, `sign_check_sequence`, `identify_sign`; stop-seeking homes in [`home/hardstops/`](src/robot_skills/skills/home/hardstops): `HomeHardstops`, `HomeClawStops`, `identify_claw`. Frame carry and zero bookkeeping are in `robot_models.homing.frames`. |
| [`recover/`](src/robot_skills/skills/recover) | Recover to READY | `Recover`, `RecoveryResult`, `recover_to_ready`, `ReturnToReady`, `at_ready`; five-bar only in [`recover/five_bar/`](src/robot_skills/skills/recover/five_bar): `FoldEscape` |
| [`calibrate/`](src/robot_skills/skills/calibrate) | Calibrate camera and geometry | `calibration_sequence`, `identify`, `CalibrationResult`, `hand_eye_sequence`, `identify_hand_eye`, `kinematic_calibration_sequence`, `identify_kinematics`, `aruco_check_sequence`, `identify_as_built`, `belt_plane_sequence`, `identify_belt_plane`. Camera exposure is in `sim2real.hardware.camera_settings`. |
| [`system_id/`](src/robot_skills/skills/system_id) | Identify joint and payload behavior | `mass_id_sequence`, `identify_masses`, `servo_id_sequences`, `identify_servo`, `backlash_sequence`, `identify_backlash`, `detent_sweep_sequence`, `identify_detents`, `delay_probe_sequence`, `identify_delay`, `limit_probe_sequence`, `identify_limits`, `thermal_sequence`, `identify_thermal`, `weigh_sequence`, `identify_payload` |
| [`pick_place/`](src/robot_skills/skills/pick_place) | Prepare and execute pick and place | `hover_sequence`, `identify_hover`, `aim_j2_detent`; inputs: `sighting_from_look`, `grasp_pose_input`; claw in [`pick_place/claw/`](src/robot_skills/skills/pick_place/claw): `grasp_sequence`, `identify_grasp`, `place_sequence`, `identify_release`, `choose_spot`, `claw_cycle_sequence`, `identify_bus_stops` |
| [`verify/`](src/robot_skills/skills/verify) | Assess tracking and repeatability | `tracking_check_sequence`, `identify_tracking`, `speed_ladder_sequences`, `identify_rung`, `run_staged_trajectory` |
| [`conditions/`](src/robot_skills/skills/conditions) | Guard motion (shared by every type) | `collision_guard`, `tracking_fault`, `slip_watch`, `fault_policy`, `admission_guards` |
| [`transforms/`](src/robot_skills/skills/transforms) | Retime a trajectory (generic) | `retime` |
| [`tasks/acceptance/`](src/robot_skills/tasks/acceptance) | Deployment Acceptance Tests: is this deployment ready? | `run_acceptance_test`, `run_ladder`, `Gate`, `MODELS` (servo · pendulum · arm · station · cell · line · facility, typed cells/lines), `generate`; CLI `python -m robot_skills.tasks.acceptance run <id> --rung pendulum [--inject P4] [--with-children]`, `gates --rung arm`, `tree --rung arm --out f.xml`. Writes `~/.local/share/robot_acceptance/<id>/latest.json` (`robot_acceptance/1`). A mock run proves the tree, not the robot. [Report](reports/acceptance-tests-2026-11-30.html) |
| `robot_bt` | Use a behavior tree | The `robot_bt` integration branch includes `RefreshHandEye`, `IdentifyMasses`, `ProbeJointLimits`, and `SpeedLadder`. |

Every entry point is also importable from the package root (`from robot_skills import HomeHardstops`).

For claw calibration, choose `HomeClawStops` explicitly or through
`HomeHardstops.for_robot`. Its result reports the padded contact and retains the
bare aperture reference in evidence for grasp and place geometry.

## Layout

Skills are grouped by what they do (their type). Inside a type folder, the type's abstract base and result sit at the root,
generic implementations beside them, and a robot-morphology subfolder holds what only one kind of robot needs.

```
src/robot_skills/
  __init__.py  __main__.py  skill.py      package re-exports, `python -m robot_skills`, the Skill base
  home/        base.py (Home, homing_result)  result.py  homing.py  pendulum.py  turn_resolution.py  sign_check.py
    hardstops/ joints.py (HomeHardstops)  claw.py (HomeClawStops)
  recover/     base.py (Recover)  result.py  recovery.py  return_to_ready.py
    five_bar/  fold_escape.py
  calibrate/   base.py (calibration_sequence, identify)  result.py  hand_eye.py  kinematic.py  aruco_check.py  belt_plane.py
  system_id/   mass_id.py  servo_id.py  backlash.py  detents.py  delay_probe.py  limit_probe.py  thermal.py  self_weigh.py
  pick_place/  hover.py
    claw/      grasp.py  place.py  cycle.py
    inputs/    grasp_pose.py  sighting.py
  verify/      tracking_check.py  speed_ladder.py  trajectory_staging.py
  conditions/  arm_safety.py  collision.py  slip.py  tracking_fault.py
  transforms/  retime.py
```

The flat module paths from before 2026-11-29 (`robot_skills.home_pendulum`, `robot_skills.inputs.sighting`,
`robot_skills.trajectory_staging`, ...) still import, as the same module objects; the table is `_OLD_PATHS` in
`src/robot_skills/__init__.py`, pinned by `tests/test_layout_compat.py`. New code imports the categorized path.

## Recover to Ready

`recover_to_ready(execute)` calls one configured recovery executor and returns a `RecoveryResult` with `ready`, the original result text, and the executor's evidence. The first executor is BAM FB's existing full-arm `recover_to_ready`, bound with the twin, joint reference map, bench, gravity compensation, and cell.

The first integration uses the stock simulated plant and its existing Ready criterion. The near-fold refusal remains a failed recovery. The [Robot Recovery track](https://robot-recovery-skill-agent.zacharyyamaoka.com/) develops and scores expanded recovery coverage. BAM FB's real cold recovery remains an operation owned by Robot Activity under its supported recovery procedure. The full-arm twin button has no real executor.

## Skill types: Home

A skill type is an abstract base with frozen dataclass implementations. The fields
hold the settings, and `for_robot` picks and configures an implementation for the
description, `RobotConfig`, and parameter overlay in a `robot_msgs.robot.RobotCopy`.
The planner takes those values and returns a `JointCommandSequence`.
`robot_msgs.control.run_sequence` plays the plan through the deployment's interface.

```python
from robot_msgs.control import run_sequence
from robot_skills import Home, homing_result
home = Home.for_robot(rd, config, parameters)     # HomePendulumBottom for one joint hanging under gravity
sequence = home(rd, config, parameters)           # data; ends with a ZeroCrossing that measures, cross-checks and defines the zero
result = homing_result(run_sequence(hw, sequence).result)   # HomingResult(homed, detail, evidence, zero)
```

`examples/home_pendulum_twin.py` spells the same run out as the read, tick, write loop (no `run_sequence`), on CAN 11's twin
with a hidden bottom; it exits 0 only when the found zero is within 0.1 deg of it.

`HomePendulumBottom` homes a joint with no hard stops at its gravity bottom: hang limp, a slow position-hold sweep up through the
bottom and back down (the mean of the two torque curves crosses zero at the bottom, so friction cancels), then two-sided limp
releases at two lifts as the cross-check (read through a swing model; plain averaging is off by up to 0.7 deg). A disagreement over
`agree_deg` aborts the sequence, named. Proof against a hidden bottom on CAN 11's twin of record, with its mutations:

```bash
env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_msgs/src:/home/bam/sim2real/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_home_pendulum.py
```

## Home Joints

`home_joints(execute)` calls a configured executor and returns a `HomingResult` with `homed`, `detail`, and `evidence`. The executor supplies an explicit boolean `homed` backed by joint-reference verification and a nonempty `result` message. A queued or completed motion receipt by itself gives no verification of the joint references.

The BAM FB deployment can bind its existing queue-backed homing method. It requires both a successful operator receipt and the stock `homed_verdict` for the current power epoch. A script or tree can continue only when `HomingResult.homed` is true. Homing approval and the physical motion procedure belong to the deployed operator.

## Calibrate

Calibration is two pure functions and no robot verb. `calibration_sequence(rd)` returns the excitation runs as robot_msgs `JointCommandSequence`s, one per run, in run-name order. Each run starts from its own pose under its own board gains, and the fit splits runs by name, so one sequence cannot hold the whole schedule. The same description gives byte-identical sequences. `identify(rd, runs, fit=..., score=...)` fits recorded `ServoState` runs, with ground truth when a simulator recorded them, and returns `CalibrationResult(parameters, score, evidence, ok)`. Both the fit and the score are sim2real's, passed in. `ok` is true only when a score passed.

Running is not a skill. robot_msgs' `run_sequence(hw, sequence)` ticks a `JointCommandController` on any `HardwareInterface`. Nothing in this package imports a HardwareInterface, and `tests/test_calibrate.py` checks that with an AST scan.

```python
from robot_msgs.control import run_sequence
from robot_skills import calibration_sequence, identify
sequences = calibration_sequence(twin.description)
runs = {s.name: run_sequence(hw_for(s), s).states for s in sequences}
result = identify(twin.description, runs, fit=fit, score=score)
```

`sim2real.RobotTwin.calibrate(on="sim")` does exactly this on the hidden-truth world. Its golden numbers are unchanged (`sim2real/tests/test_hardware_interface_golden.py`). Zach (Daily Note 2026-11-28): "So the calibration skill should... output a joint command sequence, which we pass the joint command controller... This is a classic tiered architecture."

## Run a skill manually

Call the installed `robot-skills` command or `python -m robot_skills` with the skill and its deployment executor. Each command calls only its named skill once. Supply a trusted Python module already configured for the target robot and runtime. The executor takes no arguments and returns JSON-compatible evidence for the command line.

```bash
robot-skills recover-to-ready my_deployment:recover
robot-skills home-joints my_deployment:home
```

Both commands print a JSON receipt. Exit `0` means the executor verified the skill's endpoint. Exit `1` covers unsuccessful attempts. The two operations are also available through `from robot_skills import home_joints, recover_to_ready`.

[Manual skill acceptance evidence](reports/manual-bringup-2026-11-27.html) · [BAM FB bring-up, waypoint export and live status](reports/bringup-2026-11-27.html)

For BAM FB after a power loss, bind **Home Joints** to the arm operator’s full-arm cold procedure. The
[`robot_bt` bring-up API](/home/bam/robot_bt/src/robot_bt/bringup.py) selects Home directly on a power-cycle
flag or `cold_start=True`. The motion operator verifies supported entry and the first sweep through STOP.

To test the stock seven-axis cold procedure device-free after gravity settling and an encoder re-latch,
run the [power-cut example](examples/power_cut_home_bam_fb.py) with the sim2real environment.

```bash
/home/bam/sim2real/.venv/bin/python /home/bam/robot_skills/examples/power_cut_home_bam_fb.py --cell 0 --cell 22 --kick=-0.2 --kick=0.2 --out /tmp/bam-fb-power-cut-home.json
```

The command returns nonzero when any case fails. The report keeps the stock zero verdict alongside contact and
guard evidence. [Cold Home Joints evidence](reports/cold-home-bam-fb-2026-11-27.html)


## Stage a test trajectory

`robot_skills.skills.verify.trajectory_staging.run_staged_trajectory` uses the deployment's executor to trace an unverified path once at 0.1× before requesting the target speed. It compares the live session and collision-scene revision throughout the run and advances only after the executor confirms completion, native joint feedback, and return to the trajectory start. The caller binds the same path for every pass. Execution, clearance, and speed admission are owned by the deployment.

## Verify against the BAM FB twin

Run with the existing BAM rack twin environment. The example checks a tray start that lifts and reaches Ready and a near-fold start that refuses.

```bash
PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_models/src:/home/bam/robot_msgs/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python /home/bam/robot_skills/examples/verify_bam_fb.py
```

See the [simulation review](reports/recover-to-ready.html) for the two outcomes and package boundaries.

### Replay the measured cold start

This replay takes the recorded optical shoulder angles and the archived homing check as separate inputs. The optical pose is timestamped November 25 and the reference check November 27. The twin's valid truth map isolates the software pose refusal. The later homing record independently shows that the real arm's references were stale.

```bash
PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_models/src:/home/bam/robot_msgs/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python /home/bam/robot_skills/examples/replay_bam_fb_cold.py /archive/datasets/bam_rig/full_arm/return_home/cold_recovery_20261126T0536Z/optical_sag.json /archive/datasets/bam_rig/full_arm/return_home/arm-priority-recheck-20261127T1124Z.S5gnQF/current-homing.json
```

The stock assembly's start is past straight with J3 at +3.10° and a closure fold margin of 0.01962. The stock Ready target is on the working configuration. Warm recovery requires a margin of 0.030. The stock sample check requires 0.050 and J3 at or below −3°. The replay checks the stock button's refusal before any five-bar command or simulation time step. The wrist, claw and support geometry are outside the scope of this shoulder admission replay.

A separate geometry screen used the archived measured-pose CAD scene and the three nearest stock-admitted endpoints from the cold-run path search. Each straight actuator-space path was sampled at 41 points with J1, wrist and claw fixed. All three paths deepened support penetration in each modeled scene, by 4.78–5.00 mm on the belt and 0.24–0.36 mm in the marker-under-jaw stress model. Two belt paths ended with positive clearance despite penetrating the belt along the way. A safe full-arm egress needs trajectory and contact evidence beyond these endpoint checks.
