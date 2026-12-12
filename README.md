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
| [`calibrate/`](src/robot_skills/skills/calibrate) | Calibrate camera and geometry | `calibration_sequence`, `identify`, `CalibrationResult`, `hand_eye_sequence`, `identify_hand_eye`, `kinematic_calibration_sequence`, `identify_kinematics`, `aruco_check_sequence`, `identify_as_built`, `belt_plane_sequence`, `identify_belt_plane`; hand-eye from face-on stops (the HandEyeCalibration subtree, [below](#hand-eye-calibration-the-subtree)) in [`calibrate/hand_eye_stops.py`](src/robot_skills/skills/calibrate/hand_eye_stops.py): `plan_hand_eye_stops`, `hand_eye_stop_sequence`; [`hand_eye_fit.py`](src/robot_skills/skills/calibrate/hand_eye_fit.py): `fit_hand_eye`; [`hand_eye_report.py`](src/robot_skills/skills/calibrate/hand_eye_report.py): `check_hand_eye`, `hand_eye_is_fresh`, `belt_felt_is_fresh`; guarded touch-off in [`calibrate/touch_off.py`](src/robot_skills/skills/calibrate/touch_off.py): `TouchOffSpec` (a pure description of the touches) run by `TouchOffController` (one `step` per bus exchange, an always-armed crash `SafetyTrip` plus a homing-style measurement trip, press-ramp intercept, Klipper-style repeats; its calls feed bam-touch-record/1; `Touch.via_xyz_m` routes a leg around an obstacle), `run_touch_off`; touch the collision scene in [`calibrate/touch_scene.py`](src/robot_skills/skills/calibrate/touch_scene.py): `plan_touch_scene` (a CollisionScene's object faces -> perpendicular touches with routed legs, skipped faces and the pose DOF left unobserved), `touch_scene_result` (calls -> touched points + free-space segments, fitted by `sim2real.fit.scene_objects`), `scene_verifier` (the refit scene as the verified revision) ([report](reports/touch-scene-calibration-2026-12-01.html)); stateful: `CaptureBackground` (`skills.calibrate.belt_background`, start / tick / halt over the world-model background builder; base `skills.stateful.StatefulSkill`, BT.CPP StatefulActionNode semantics). Camera exposure is in `sim2real.hardware.camera_settings`. |
| [`calibrate/probe_surfaces/`](src/robot_skills/skills/calibrate/probe_surfaces) | Probe any surface of the collision scene: plan the touches, record the contacts | `plan_probe_surfaces` (`Surface(element, face, Taps(n))` or `Follow(lines)` selections on a CollisionScene -> a `ProbeSurfacesPlan`: perpendicular taps laid out by `tap_layout` (3 is a triangle, 9 a 3 x 3 grid, any n), slides, each face walked serpentine, the moves between probes routed straight, up and over, or around, what is skipped and why, the pose DOF left unobserved, joints per tap when a robot copy is given); `plan.poses()` (every pose it goes to), `plan.tap_spec(**guard)` (a `TouchOffSpec` for `run_touch_off`), `plan.swipe_specs()` (one `FollowSurfaceSpec` per slide); `probe_contacts` (the runner's calls -> `ProbeContacts`: the probe centre and the joint angles at every contact, misses, failures, free space), `rederive_contacts` (the same touches through another kinematic model, no new touch). Running is the caller's; the fit is `sim2real.fit.probed_surfaces` (planes, the whole model, single parts) and `sim2real.probe.probe_surfaces` is the three stages as one call. Grown from `touch_scene.py`, which is unchanged. |
| [`contact/`](src/robot_skills/skills/contact) | Follow a surface at a set force | [`contact/follow_surface.py`](src/robot_skills/skills/contact/follow_surface.py): `FollowSurfaceSpec` (start, end, the plane's normal or `normal_source="force"`, set force, speeds; `recheck` off by default) run by `FollowSurface` on robot_controllers' `force_admittance_controller` (one `tick` per bus exchange): approach, slide at the set force, a running surface line, a named `surface_step` with its edge, a bounded drop, an optional slower re-check; `SurfaceStepDetector` alone for a recorded trace. Needs the `contact` extra. Any plane orientation the arm reaches ([report](../robot_controllers/reports/media/force-surface-following-2026-12-01.html)). |
| [`system_id/`](src/robot_skills/skills/system_id) | Identify joint and payload behavior | `mass_id_sequence`, `identify_masses`, `servo_id_sequences`, `identify_servo`, `backlash_sequence`, `identify_backlash`, `detent_sweep_sequence`, `identify_detents`, `delay_probe_sequence`, `identify_delay`, `limit_probe_sequence`, `identify_limits`, `thermal_sequence`, `identify_thermal`, `weigh_sequence`, `identify_payload`; actuator calibration (2026-12-02): `kt_scale` (`kt_plan`, `kt_sequence`, `identify_kt`, `check_kt`: torque-constant scale from a weighed mass in the claw) and `friction_id` (`friction_plan`, `friction_sequences`, `identify_friction`, `check_friction`: Fc0 + Kl·\|τ\|, static, viscous); fits are sim2real's (`fit.known_mass`, `fit.load_friction`, `fit.breakaway`), imported when called |
| [`pick_place/`](src/robot_skills/skills/pick_place) | Prepare and execute pick and place | `hover_sequence`, `identify_hover`, `aim_j2_detent`; inputs: `sighting_from_look`, `grasp_pose_input`; claw in [`pick_place/claw/`](src/robot_skills/skills/pick_place/claw): `grasp_sequence`, `identify_grasp`, `place_sequence`, `identify_release`, `choose_spot`, `claw_cycle_sequence`, `identify_bus_stops` |
| [`verify/`](src/robot_skills/skills/verify) | Assess tracking and repeatability | `tracking_check_sequence`, `identify_tracking`, `speed_ladder_sequences`, `identify_rung`, `run_staged_trajectory` |
| [`conditions/`](src/robot_skills/skills/conditions) | Guard motion (shared by every type) | `collision_guard`, `tracking_fault`, `slip_watch`, `fault_policy`, `admission_guards` |
| [`transforms/`](src/robot_skills/skills/transforms) | Retime a trajectory (generic) | `retime` |
| [`tune_gains/`](src/robot_skills/skills/tune_gains) | Tune kp and kd (PD only) at the bench and at deployment, as a behaviour tree you drop onto a robot | `run_tune_gains`, `save_targets` / `load_targets` / `model_digest` (the calibrated model, read-only), `read_board_gains` / `write_board_gains` / `restore_board_gains`, `deployed.propose`; trees `TuneGains` (`stage` bench \| deployed), `TuneGainsBench`, `TuneGainsDeployed`, bring-up `EnsureGainsTuned`. Wraps pidtuna (analytic seed, `tune`, `fine_tune` + canary, tier ledger); every tape plays through `robot.run(plan)`; needs the `pid` extra. Spec: [docs/TUNE_GAINS_CONTRACT.md](docs/TUNE_GAINS_CONTRACT.md) |
| [`tasks/acceptance/`](src/robot_skills/tasks/acceptance) | Deployment Acceptance Tests: is this deployment ready? | `run_acceptance_test`, `run_ladder`, `Gate`, `MODELS` (servo · pendulum · arm · station · cell · line · facility, typed cells/lines), `generate`; CLI `python -m robot_skills.tasks.acceptance run <id> --rung pendulum [--inject P4] [--with-children]`, `gates --rung arm`, `tree --rung arm --out f.xml`. Writes `~/.local/share/robot_acceptance/<id>/latest.json` (`robot_acceptance/1`). A mock run proves the tree, not the robot. [Report](reports/acceptance-tests-2026-11-30.html) |
| [`tasks/`](src/robot_skills/tasks) | Pre-flight check before every script; bring-up | `preflight` (`with preflight(ARM, name, uses=..., scene_id=...)`), `flag_reassembled`, `flag_camera_moved`, `run_bringup`, `collision_scene_is_verified`; trees in `tasks/trees/` |
| [`skills/trees/`](src/robot_skills/skills/trees) | Skills that are trees | `SpeedLadder`, `IdentifyMasses`, `ProbeJointLimits`, `RefreshHandEye`, `HandEyeCalibration`, `WarmUpSpeedRamp`, `CalibrateKt`, `CalibrateFriction` (robot_bt ticks them) |
| [`tasks/trees/PowerOn.xml`](src/robot_skills/tasks/trees/PowerOn.xml) | Plug the robot in and it does what is needed (2026-12-03): HandlePowerCycle, EnsureHomed, HandEyeCalibration, CalibrateConveyor, each kept while still valid | The tree holds only the order; which routine runs is [`tasks/power_on.py`](src/robot_skills/tasks/power_on.py)'s `power_on_plan(records, homing_generation, calibration_generation, now_s)` over the deployment folder's records, and the leaves call the same rules ([`skills/calibrate/validity.py`](src/robot_skills/skills/calibrate/validity.py)). The arm's **zero generation**: a re-homing on the same zero keeps the hand-eye and the belt; a homing whose zero moved (repeatability fail) redoes them. Tests `tests/test_power_on_plan.py` (four snapshots through the callable, then through the XML). Sim: [`examples/power_on_sim.sh`](examples/power_on_sim.sh) ([report](reports/power-on-sim-2026-12-03.html)). Not run on hardware. |
| [`tasks/trees/CalibrateAll.xml`](src/robot_skills/tasks/trees/CalibrateAll.xml) | The calibration wizard (2026-12-02): CalibrateKt, CalibrateFriction, IdentifyMasses, each step recorded passed / skipped: why / failed: why and the next one run (Prusa-style) | Every routine is Fresh? → Plan → Execute → Fit → Check → Promote (a PROPOSED result in its run folder, only on a pass). A person in the loop is the cell's `operator` part ([`skills/operator.py`](src/robot_skills/skills/operator.py): `ScriptedOperator`, `FileOperator`, `ConsoleOperator`), asked by `AskOperator` (RUNNING until answered, FAILURE "no answer in 5 min" at `timeout_s`). A tree is handed a `CalibrationRig(robot_copy, run, operator)` ([`skills/calibrate/rig.py`](src/robot_skills/skills/calibrate/rig.py)). On the bam_fb_v2 twin: [`examples/calibrate_all.py`](examples/calibrate_all.py), tests `tests/test_calibrate_actuators_twin.py`, `tests/test_ask_operator.py`, `tests/test_calibration_trees_two_engines.py` ([report](reports/calibrate-kt-friction-2026-12-02.html)). Not run on hardware. |
| [`tasks/trees/PickLoop*.xml`](src/robot_skills/tasks/trees) | Pick loop as behaviour trees over a plain joint trajectory controller (2026-12-02; the hand-rolled `PickLoop` stays runnable beside it) | Three loops over one leaf set: `PickLoopSequential`, `PickLoopContingent`, `PickLoopConcurrent`. Their subtrees in [`skills/trees/`](src/robot_skills/skills/trees): `GetGrasp`, `PlanGraspMotion`, `ExecuteGraspMotion` (the reaction table, `_profile="reactive"`), `GoToReady`, `WindDown`, and the camera cell's proposal source `RefreshProposals` / `PrepareProposals`. 36 leaves in [`skills/leaves/`](src/robot_skills/skills/leaves), each one rule of `pick_loop/bt_functions.py` plus its ports; a leaf names the parts of the cell's wiring table it uses (`USES = ("jtc",)`, `pick_loop/bt_parts.py`). Every tree is ticked on a scripted cell (`tests/test_bt_subtree_scenarios.py`, scenarios in [`tasks/scenarios/pick_trees/`](src/robot_skills/tasks/scenarios/pick_trees)) and replayed through robot_bt's engine and stock BehaviorTree.CPP (`tests/test_bt_trees_two_engines.py`). |

Every entry point is also importable from the package root (`from robot_skills import HomeHardstops`).

For claw calibration, choose `HomeClawStops` explicitly or through
`HomeHardstops.for_robot`. Its result reports the padded contact and retains the
bare aperture reference in evidence for grasp and place geometry.

## Layout: skills, tasks, missions

Everything the robot can do, in three layers (Zach, 2026-12-01: "I put them all in robot skills /missions /tasks
/skills"; [the proposal](reports/skills-tasks-missions-layout-2026-11-30.html), Proposal A):

- **skills/** — one capability each, a pure plan in and a result out. Imports only vocabulary (robot_msgs,
  robot_models). A skill's face in a behaviour tree is a leaf in `skills/leaves/`; a skill that is itself a tree is in
  `skills/trees/`.
- **tasks/** — a job with a done-condition, composed of skills: the pre-flight check, bring-up, acceptance tests. May
  import skills and robot_bt. The state checks and flags a task asks (`IsHomed`, `ClearHomed`, `Uses`, ...) are in
  `tasks/leaves/`, its trees in `tasks/trees/`.
- **missions/** — a cell goal and when to stop, composed of tasks. Empty so far; [what belongs there](src/robot_skills/missions/README.md).

Imports only point downward (missions → tasks → skills → vocabulary), enforced by `tests/test_layers.py` (AST,
lazy imports included). robot_bt — the tool that loads, ticks, simulates, views and draws the trees — is the `bt`
extra (`pip install robot-skills[bt]`); a skill-only user never installs it, and robot_bt never imports robot_skills.

```
src/robot_skills/
  __init__.py  __main__.py          package re-exports (every skill), `python -m robot_skills`
  skills/
    skill.py     the Skill base
    home/        base.py (Home, homing_result)  result.py  homing.py  pendulum.py  turn_resolution.py  sign_check.py
      hardstops/ joints.py (HomeHardstops)  claw.py (HomeClawStops)
    recover/     base.py (Recover)  result.py  recovery.py  return_to_ready.py
      five_bar/  fold_escape.py
    contact/     follow_surface.py (FollowSurfaceSpec, FollowSurface, SurfaceStepDetector)
    operator.py  the person at the cell (ScriptedOperator, FileOperator, ConsoleOperator), asked by AskOperator
    calibrate/   base.py (calibration_sequence, identify)  result.py  hand_eye.py  kinematic.py  aruco_check.py  belt_plane.py
                 hand_eye_stops.py  hand_eye_fit.py  hand_eye_report.py  felt_vs_seen.py
                 rig.py (CalibrationRig)  run_folder.py (run folders, report.json, PROPOSED results, step outcomes)
    system_id/   mass_id.py  servo_id.py  backlash.py  detents.py  delay_probe.py  limit_probe.py  thermal.py  self_weigh.py
                 kt_scale.py  friction_id.py
    pick_place/  hover.py
      claw/      grasp.py  place.py  cycle.py
      inputs/    grasp_pose.py  sighting.py
    verify/      tracking_check.py  speed_ladder.py  trajectory_staging.py
    conditions/  arm_safety.py  collision.py  slip.py  tracking_fault.py   (FailWhen guards, not BT leaves)
    transforms/  retime.py
    leaves/      calibrate home recover_to_ready execute_joint_trajectory check_bus_health check_tracking_error
                 identify_masses probe_joint_limits refresh_hand_eye speed_ladder_rung scan_scene
                 verify_collision_scene calibrate_camera
                 HandEyeCalibration's: is_hand_eye_fresh is_belt_felt_fresh touch_belt plan_hand_eye_stops
                 collect_hand_eye fit_hand_eye check_hand_eye promote_hand_eye
                 the pick trees' leaves (each says USES = (...)): conditions jtc_is is_fresh decided decision_due ...,
                 same-tick rules start_from_rest reaction_for score_attempt tally make_bundle ..., commands
                 submit_trajectory cancel_pending trigger_camera await_photo record_decision record_loop, forward
                 passes behind a call detect_grasps choose_grasp build_waypoints generate_joint_trajectory
                 view_clear_time plan_contingencies plan_ready (_forward_pass.py: what they share), still_moving
    trees/       SpeedLadder IdentifyMasses ProbeJointLimits RefreshHandEye HandEyeCalibration WarmUpSpeedRamp CalibrateKt CalibrateFriction
                 GetGrasp PlanGraspMotion ExecuteGraspMotion GoToReady WindDown RefreshProposals PrepareProposals
  tasks/
    preflight.py `with preflight(ARM, name, uses=..., scene_id=...)`  (+ CLI: show / reassembled / camera-moved)
    bringup.py   run_bringup, collision_scene_is_verified
    leaves/      is_* clear_* set_* has_* can_scan_scene uses boards_kept_power_since_homing is_idle_longer_than
    trees/       PreflightCheck Bringup BringupForTesting BringupAndVerifyScene WarmUp WarmUpCoverage CalibrateAll
                 HandlePowerCycle EnsureCalibrated EnsureHomed EnsureWarmedUp
                 PickLoopSequential PickLoopContingent PickLoopConcurrent
    scenarios/   Bringup's simulated scenarios (robot_bt `simulate` / `serve`)
      pick_trees/  the pick trees' scenarios on a scripted cell (what the cell does, what happens when, what must come out)
    acceptance/  gates, models, the generated trees (trees/) and their leaves (leaves/: RunGate, IsStageGreen)
  missions/      README.md (empty so far)
  pick_loop/     PickLoop v1 (not yet sorted into a layer)
```

Old paths still import, as the same module objects: the flat paths from before 2026-11-29 (`robot_skills.home_pendulum`,
`robot_skills.inputs.sighting`, ...) and the category paths from before 2026-12-01 (`robot_skills.home.pendulum` is
`robot_skills.skills.home.pendulum`). The table is `_OLD_PATHS` plus `SKILL_PACKAGES` in `src/robot_skills/__init__.py`,
pinned by `tests/test_layout_compat.py`. New code imports the `skills.` path.

## Behaviour trees: the pre-flight check before every script

Copy [`examples/template.py`](examples/template.py) and put your code under the `with`:

```python
from robot_skills.tasks.preflight import preflight

with preflight(ARM, "bam_fb", uses=("camera",), scene_id="bam_fb_cell@r12") as run:   # ARM=None: dry run
    ARM.execute_joint_trajectory("warmup_pick_place", run.speed)
```

Before your block, [`PreflightCheck`](src/robot_skills/tasks/trees/PreflightCheck.xml) gets the robot ready from
whatever state it was left in: power cycled → re-home (unless the boards prove they kept power) and re-check
electrical; faulted → the driver's `recover_to_ready()`; not calibrated → calibrate; not homed → home; `uses=("camera",)`
→ calibrate the camera once (a robot without one stops with `NotReady`); collision scene not verified for this revision
→ scan (camera scripts) and verify; electrical not checked → the speed ramp. On a ready robot it runs nothing. After your
block the state is saved stamped in `~/.local/share/robot_bt/<name>/` (`ROBOT_BT_STATE`); a block that raises is saved
`faulted`. `python3 -m robot_skills.tasks.preflight reassembled|camera-moved|show <name>`.
[The report](reports/preflight-2026-11-30.html) (`python3 docs/build_preflight_report.py` rebuilds it) draws the tree.

Draw, list, view any tree with robot_bt, pointed at this package:

```bash
PYTHONPATH=/home/bam/robot_behaviour_tree/src:/home/bam/robot_msgs/src python3 -m robot_behaviour_tree svg --repo /home/bam/robot_skills/src/robot_skills --tree PreflightCheck --out /tmp/PreflightCheck.svg
```

Bring-up for hardware testing: `run_bringup(None, state, robot=arm, scene_id=...)` (`robot_skills.tasks.bringup`)
runs BringupForTesting (Recover to Ready, then Home; after a power cycle, Home directly), and with `scene_id`
BringupAndVerifyScene, which calls `arm.verify_collision_scene(scene_id)` after homing. The verifier must check the
live scene that ID names; include the reference or session epoch in it, and call
`collision_scene_is_verified(state, scene_id)` before a trajectory's speed stages. Save the returned state on failure too.

Add a leaf: one `.py` per leaf (docstring, `ID`, `KIND`, `PORTS`, `MOCK_DURATION_S`, `tick(blackboard, params)`,
imports only inside `tick`) in the layer's `leaves/`; a tree: one `<root BTCPP_format="4">` XML named after its ID in
the layer's `trees/`. Then `python3 -m robot_behaviour_tree models --repo src/robot_skills --write`; `tests/test_bt_trees.py` checks
the shape, that every tree builds, the models and the function-leaf twins (`examples/function_leaves.py`).

## Hand-eye calibration: the subtree

[`HandEyeCalibration`](src/robot_skills/skills/trees/HandEyeCalibration.xml) finds where the overhead camera is from
marker #20 on the hand, held face-on to the camera, and checks it against the belt the arm feels. Zach, 2026-12-02: "I
want a skill Hand Eye Calibration. I want to just run it and it should do all of this."

```
Fallback
  IsHandEyeFresh         camera_pose younger than 24 h and its own last check passed -> skip all
  Sequence
    Fallback             EnsureBeltFelt
      IsBeltFeltFresh    >= 3 touches, not in a line, < 24 h old, since the current homing
      TouchBelt          four guarded touch-offs at the workspace box's corners
    PlanHandEyeStops     face-on stops: a grid over the box at each height + N random; unreachable points listed
    CollectHandEye       move, settle, capture per stop; park; one look at the empty belt
    FitHandEye           camera (+ #20's mount) fitted on ALL stops; each stop left out once, as its grade; then
                         refit once without the few stops (at most a quarter) the grade flags, > 3x the median
    CheckHandEye         per stop: error at the marker (px, mm across the line of sight); belt: felt minus seen; gates
    PromoteHandEye       install camera_pose only if every gate passed; the report and run.rrd are saved either way
```

**In:** the description (`hand_eye_arm()`: FK of the marker's link, the claw's floor points, joint limits, seeds;
`fiducials`; `intrinsics`; `camera_prior`; `hand_eye_workspace`: a `HandEyeWorkspace` box; `hand_eye_park`;
`tool_pose(joint_state)`; `joint_limits()`) and the driver (`run(HwCommandSequence)`, `touch_off(TouchOffSpec)`,
`save_hand_eye(report)`, `clock_s()`); blackboard `{camera_pose}`, `{camera_pose_check}`, `{belt_touches}`,
`{homed_at_s}`; thresholds as ports (`max_age_s`, the gates). **Out:** `{camera_pose}` (PoseStamped) and its
`{camera_pose_check}`, written only on a pass; `{hand_eye_report}` (`HandEyeReport`: per stop where, facing angle, fit
and left-out residual in px and mm; per touch felt minus seen; the belt deviation map; the verdict and each gate's
reason); the driver writes the report and run.rrd.

Fit on all stops, grade each left out: the installed pose uses every stop (Zach: "I prefer to overfit to reality and just
make sure we have examples that cover the distribution"); a refit per stop costs compute, not arm time. Then one more
refit without the few stops whose left-out error is over 3x the median, listed in the report as dropped: in the box's
sim proof (8 hidden truths) that took the worst belt pick place from 0.64 to 0.47 mm (median; better on 5, the same on
the 3 where nothing was flagged), because a stop where the arm
itself is off drags the camera. Over a quarter flagged means the model is wrong, so nothing is dropped. The residual is
blind along the camera's line of sight (height), so the belt touches, which never enter the fit, are the independent
check. Pure functions (`plan_hand_eye_stops`, `fit_hand_eye`, `check_hand_eye`) take the arm as injected functions;
`tests/test_hand_eye_calibration.py` ticks the subtree on a toy arm. The sim proof on bam_fb_v2 is the hand-eye box's
`tools/hand_eye_subtree_run.py --backend sim`.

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

### Probe surfaces

Probing is three stages that never mix (Zach, 2026-12-02: "1. Plan — what are all the poses you are gonna go to. 2. Execute — actually doing it. 3. Fitting — once you had the data what are you going to do now"). This package holds the plan and the contact record. `plan_probe_surfaces` is pure: a robot_msgs `CollisionScene` and the surfaces to probe in, a `ProbeSurfacesPlan` out. Executing is the caller's, on the twin or the rig, and `probe_contacts` turns what the runner recorded into `ProbeContacts`. The fit reads `contacts.for_fit()` and never imports this package.

```python
from robot_skills import Surface, Taps, plan_probe_surfaces, probe_contacts
from robot_skills.skills.calibrate.touch_off import run_touch_off
surfaces = (Surface("belt", "+z", Taps(9)), Surface("rail_far", "-x", Taps(6)), Surface("post_a", "*", Taps(4)))
plan = plan_probe_surfaces(scene, surfaces, probe_radius_m=0.010, robot=copy, start_xyz_m=copy.tool_position(q_now))
plan.poses(), plan.skipped, plan.unobserved, plan.ok        # every pose it goes to; what it cannot probe and why
controller = run_touch_off(hw, copy, plan.tap_spec(**guard))   # the guarded press of touch_off.py, the arm's own guard values
contacts = probe_contacts(plan, controller.calls, events=controller.events, kinematics="ur5e-nominal", executor="real:ur5e")
contacts.for_fit()                                           # plain records: sim2real.fit.probed_surfaces.fit_probed_surfaces(scene, ...)
```

`Taps(n)` touches a face n times, laid out by `tap_layout`; `Follow(lines=2)` slides along it at a set force (`plan.swipe_specs()` gives one `FollowSurfaceSpec` per slide). `robot` is the caller's copy of the arm: `inverse_kinematics(xyz, seed=None)`, and `probe_joints(xyz, approach, seed=None)` when it can hold the probe along the approach and keep its own links off the scene. A point that cannot be probed is in `plan.skipped` with its reason (unreachable, occluded, in_collision) and how many points it cost. A move nothing clears makes `plan.ok` false and names what is in the way. Every contact carries the joint angles it was read at, so `rederive_contacts(contacts, better_copy.tool_position, kinematics=...)` refits every surface through a better arm model with no new touch.

## Run a skill manually

Call the installed `robot-skills` command or `python -m robot_skills` with the skill and its deployment executor. Each command calls only its named skill once. Supply a trusted Python module already configured for the target robot and runtime. The executor takes no arguments and returns JSON-compatible evidence for the command line.

```bash
robot-skills recover-to-ready my_deployment:recover
robot-skills home-joints my_deployment:home
```

Both commands print a JSON receipt. Exit `0` means the executor verified the skill's endpoint. Exit `1` covers unsuccessful attempts. The two operations are also available through `from robot_skills import home_joints, recover_to_ready`.

[Manual skill acceptance evidence](reports/manual-bringup-2026-11-27.html) · [BAM FB bring-up, waypoint export and live status](reports/bringup-2026-11-27.html)

For BAM FB after a power loss, bind **Home Joints** to the arm operator’s full-arm cold procedure. The
[`robot_bt` bring-up API](/home/bam/robot_behaviour_tree/src/robot_behaviour_tree/bringup.py) selects Home directly on a power-cycle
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
