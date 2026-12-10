# Setup routines on the bam_fb_v2 sim twin: NOT ALL PASS

Seeds 7, 11, 23, 31, 37; PowerOn's cold plug-in per seed (examples/power_on_sim.py --only cold); notes {"homing_start": "drawn"}.

## Verdicts

| seed | routine | verdict | why |
|---|---|---|---|
| 7 | homing | pass |  |
| 7 | conveyor_probing | pass |  |
| 7 | hand_eye | pass |  |
| 7 | background | pass |  |
| 11 | homing | pass |  |
| 11 | conveyor_probing | pass |  |
| 11 | hand_eye | pass |  |
| 11 | background | pass |  |
| 23 | homing | pass |  |
| 23 | conveyor_probing | pass |  |
| 23 | hand_eye | pass |  |
| 23 | background | pass |  |
| 31 | homing | FAIL | PowerOn tick FAILURE, agrees with power_on_plan: False |
| 31 | conveyor_probing | FAIL | did not run (conveyor_touch, conveyor_fit); PowerOn tick FAILURE, agrees with power_on_plan: False |
| 31 | hand_eye | FAIL | PowerOn tick FAILURE, agrees with power_on_plan: False; the subtree's own gates refused: ['belt: felt minus seen belt3 +1.0 mm (limit 1 mm)'] |
| 31 | background | FAIL | did not run (background); PowerOn tick FAILURE, agrees with power_on_plan: False |
| 37 | homing | pass |  |
| 37 | conveyor_probing | pass |  |
| 37 | hand_eye | pass |  |
| 37 | background | pass |  |

## Hidden truth vs recovered

| seed | routine | quantity | unit | hidden | recovered | error | gate | pass |
|---|---|---|---|---|---|---|---|---|
| 7 | homing | worst |zero error| | deg | - | - | 0.0275 | 0.100 | yes |
| 7 | homing | J1 zero | deg | 162.353 | 162.350 | -0.0026 | 0.100 | yes |
| 7 | homing | J2 zero | deg | 140.583 | 140.581 | -0.0022 | 0.100 | yes |
| 7 | homing | C1 zero | deg | 153.224 | 153.252 | 0.0275 | 0.100 | yes |
| 7 | homing | W1 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 7 | homing | W2 zero | deg | - | - | 0.0010 | 0.100 | yes |
| 7 | homing | W3 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 7 | homing | CLAW zero | deg | - | - | -0.0023 | 0.100 | yes |
| 7 | conveyor_probing | belt height at the reference | mm | 3.484 | 3.417 | -0.0669 | 0.300 | yes |
| 7 | conveyor_probing | belt tilt across (left up) | deg | 0.492 | 0.494 | 0.0014 | 0.050 | yes |
| 7 | conveyor_probing | belt tilt along | deg | 0.061 | 0.046 | -0.0151 | 0.050 | yes |
| 7 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-218.5, 34.1, -66.5) | 0.9008 | 5.000 | yes |
| 7 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.8, 2.2, -0.1) | 0.1112 | - | (reported) |
| 7 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.6157 | - | (reported) |
| 7 | background | p95 |depth - true depth| | mm | - | - | 3.3778 | 6.000 | yes |
| 7 | background | coverage shortfall | fraction | 1.000 | 0.991 | 0.0091 | 0.050 | yes |
| 7 | background | median depth - true depth | mm | - | - | 1.0926 | - | (reported) |
| 11 | homing | worst |zero error| | deg | - | - | 0.0275 | 0.100 | yes |
| 11 | homing | J1 zero | deg | 148.507 | 148.504 | -0.0026 | 0.100 | yes |
| 11 | homing | J2 zero | deg | 147.294 | 147.292 | -0.0022 | 0.100 | yes |
| 11 | homing | C1 zero | deg | 127.330 | 127.357 | 0.0275 | 0.100 | yes |
| 11 | homing | W1 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 11 | homing | W2 zero | deg | - | - | 0.0010 | 0.100 | yes |
| 11 | homing | W3 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 11 | homing | CLAW zero | deg | - | - | -0.0023 | 0.100 | yes |
| 11 | conveyor_probing | belt height at the reference | mm | 0.657 | 0.589 | -0.0679 | 0.300 | yes |
| 11 | conveyor_probing | belt tilt across (left up) | deg | 0.459 | 0.469 | 0.0098 | 0.050 | yes |
| 11 | conveyor_probing | belt tilt along | deg | -0.192 | -0.213 | -0.0210 | 0.050 | yes |
| 11 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-217.7, 33.7, -66.9) | 0.9708 | 5.000 | yes |
| 11 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.8, 2.3, -0.1) | 0.0936 | - | (reported) |
| 11 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.7131 | - | (reported) |
| 11 | background | p95 |depth - true depth| | mm | - | - | 3.3911 | 6.000 | yes |
| 11 | background | coverage shortfall | fraction | 1.000 | 0.990 | 0.0100 | 0.050 | yes |
| 11 | background | median depth - true depth | mm | - | - | 1.1024 | - | (reported) |
| 23 | homing | worst |zero error| | deg | - | - | 0.0275 | 0.100 | yes |
| 23 | homing | J1 zero | deg | -100.411 | -100.414 | -0.0026 | 0.100 | yes |
| 23 | homing | J2 zero | deg | 100.282 | 100.280 | -0.0022 | 0.100 | yes |
| 23 | homing | C1 zero | deg | -15.237 | -15.209 | 0.0275 | 0.100 | yes |
| 23 | homing | W1 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 23 | homing | W2 zero | deg | - | - | 0.0010 | 0.100 | yes |
| 23 | homing | W3 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 23 | homing | CLAW zero | deg | - | - | -0.0023 | 0.100 | yes |
| 23 | conveyor_probing | belt height at the reference | mm | 0.630 | 0.582 | -0.0482 | 0.300 | yes |
| 23 | conveyor_probing | belt tilt across (left up) | deg | 0.482 | 0.489 | 0.0074 | 0.050 | yes |
| 23 | conveyor_probing | belt tilt along | deg | -0.087 | -0.109 | -0.0220 | 0.050 | yes |
| 23 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-218.6, 33.6, -66.6) | 1.2371 | 5.000 | yes |
| 23 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.9, 2.2, -0.1) | 0.1402 | - | (reported) |
| 23 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.7036 | - | (reported) |
| 23 | background | p95 |depth - true depth| | mm | - | - | 3.3780 | 6.000 | yes |
| 23 | background | coverage shortfall | fraction | 1.000 | 0.990 | 0.0097 | 0.050 | yes |
| 23 | background | median depth - true depth | mm | - | - | 1.0911 | - | (reported) |
| 31 | homing | worst |zero error| | deg | - | - | 0.0275 | 0.100 | yes |
| 31 | homing | J1 zero | deg | -164.241 | -164.244 | -0.0026 | 0.100 | yes |
| 31 | homing | J2 zero | deg | -19.138 | -19.140 | -0.0022 | 0.100 | yes |
| 31 | homing | C1 zero | deg | 68.779 | 68.806 | 0.0275 | 0.100 | yes |
| 31 | homing | W1 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 31 | homing | W2 zero | deg | - | - | 0.0010 | 0.100 | yes |
| 31 | homing | W3 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 31 | homing | CLAW zero | deg | - | - | -0.0023 | 0.100 | yes |
| 31 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-218.3, 34.3, -66.8) | 0.6620 | 5.000 | yes |
| 31 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.8, 2.2, -0.1) | 0.0563 | - | (reported) |
| 31 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.6188 | - | (reported) |
| 37 | homing | worst |zero error| | deg | - | - | 0.0275 | 0.100 | yes |
| 37 | homing | J1 zero | deg | -117.366 | -117.369 | -0.0026 | 0.100 | yes |
| 37 | homing | J2 zero | deg | -157.457 | -157.459 | -0.0022 | 0.100 | yes |
| 37 | homing | C1 zero | deg | -74.093 | -74.066 | 0.0275 | 0.100 | yes |
| 37 | homing | W1 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 37 | homing | W2 zero | deg | - | - | 0.0010 | 0.100 | yes |
| 37 | homing | W3 zero | deg | - | - | -0.0008 | 0.100 | yes |
| 37 | homing | CLAW zero | deg | - | - | -0.0023 | 0.100 | yes |
| 37 | conveyor_probing | belt height at the reference | mm | 1.016 | 0.960 | -0.0560 | 0.300 | yes |
| 37 | conveyor_probing | belt tilt across (left up) | deg | 0.211 | 0.221 | 0.0102 | 0.050 | yes |
| 37 | conveyor_probing | belt tilt along | deg | -0.116 | -0.133 | -0.0163 | 0.050 | yes |
| 37 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-218.0, 34.1, -67.1) | 0.8323 | 5.000 | yes |
| 37 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.8, 2.3, -0.1) | 0.0258 | - | (reported) |
| 37 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.6723 | - | (reported) |
| 37 | background | p95 |depth - true depth| | mm | - | - | 3.4015 | 6.000 | yes |
| 37 | background | coverage shortfall | fraction | 1.000 | 0.989 | 0.0106 | 0.050 | yes |
| 37 | background | median depth - true depth | mm | - | - | 1.1161 | - | (reported) |

## Gates and where each lives

- homing / worst |zero error|: 0.1 deg - sim2real sim/homing/routine_ruler.py GATE_DEG (the MuJoCo rung's 0.1 deg)
- conveyor_probing / belt height at the reference: 0.3 mm - robot_skills tests/test_calibrate_conveyor_sim.py LIMITS
- conveyor_probing / belt tilt across (left up): 0.05 deg - robot_skills tests/test_calibrate_conveyor_sim.py LIMITS
- conveyor_probing / belt tilt along: 0.05 deg - robot_skills tests/test_calibrate_conveyor_sim.py LIMITS
- hand_eye / camera position: 5.0 mm - Zach 2026-12-04, bam_ws memory feedback-hand-eye-5mm-ok ("even within like 5 mm is ok for now")
- background / p95 |depth - true depth|: 6.0 mm - bam_belt_background BuilderConfig.belt_tol_m (6 mm belt cluster)
- background / coverage shortfall: 0.05 fraction - bam_belt_background BuilderConfig.min_coverage (0.95)

## Not runnable in sim as asked

- **one twin for all four routines**: the routines run on three separate sims with their own hidden truths and base frames: homing on sim2real's FullArmHomingPlant (MuJoCo), the hand-eye on the hand-eye box's belt_hover_sim world (the real rig's frame, belt at x -0.49..-0.19 m), background + conveyor on conveyor_cell_sim's contact twin (belt at x +0.35 m); the zeros the homing recovers are not the zeros the hand-eye or conveyor sims run on. Smallest fix: have PowerOnSimCell hand the homing's error (recovered minus hidden offset, per joint) to the hand-eye World(zeros=...) and the conveyor twin's FivebarNominal, so a homing error shows up downstream; one shared sim2real RobotTwin under all three is the full fix.
- **opening the pick loop's twin from the output**: pick_loop_agent rig.open_rig('twin_items') reads the rig's own record formats at /archive paths (rig_fixture.RECORDS: full_arm/homed/latest.json + its fivebar homed map, a READY record, belt_touch_plane.json, the D435 hand-eye latest.json + joint_offsets.json, power_on_*.json); the PowerOn sim writes bam-homing/1, bam-camera-pose/1, BackgroundStore maps and bam-conveyor-calibration/1 instead. Smallest fix: an exporter that writes the sim run's records as a PICK_LOOP_RIG_FIXTURE folder (path-mirrored, the rig's schemas), which open_rig already accepts as `PICK_LOOP_RIG_FIXTURE=<folder>`; needs the conveyor twin's frame to be the rig's first (row above).
- **a different hidden camera pose per seed**: the hand-eye world's TRUE camera (belt_hover_sim truth T_cam) and its true belt (the 12-01 look_1201 plane) are the same on every seed; per seed only the prior the calibration starts from (the ruler's 1 deg / 10 mm cam_seed_err), the arm's hidden zeros and the noise are drawn. The hidden conveyor that probing recovers is conveyor_cell_sim's, drawn per seed. Smallest fix: in the hand-eye box's hand_eye_subtree_sim.World, draw a small per-seed transform onto tr['T_cam'] (and TRUE_BELT) in __post_init__; every render already reads world.true_camera.
- **PowerOn on origin/main**: the PowerOn tree, power_on.py and these sims (robot_skills ef2ee09) live on branch power-on-sim, never merged; the main checkout carries them as untracked copies. Smallest fix: merge origin/power-on-sim (merges clean onto origin/main f72faab; this lane carries it).
## homing-fixes round 2 (2026-12-10): ALL PASS within the restored ceilings, by re-planning the touches

Code: robot_skills 26f2acd (touch_off: lead <= max_force_n / k always, <= breakaway_force_n / k before breakaway; FeelConveyor
retries + early-read screen; Home / ClearCameraCalibration fail closed without a clock) on sim2real e675ec0. No force bound was
raised (max_force_n 6 N, push 4 N, breakaway 6 N, leg 6 N).

How each round fared on seed 23 (the conveyor routine; seeds 7 and 11 passed every round):

| run | touch_off | FeelConveyor | seed 23 conveyor | what failed |
|---|---|---|---|---|
| lane head | af0a604, lead <= (leg + max) / k | one flight | pass | (1 press timeout, rs1) |
| round 1 | ce4e1ef, lead <= max / k | one flight | FAIL | 7 press timeouts (b11 b12 b14 b15 rt1 rs0 rs1); belt tilt along 0.316 deg (0.05); lt2 read 5.9 mm into 20 mm (free air) |
| round 2 | a909b83, + breakaway / k before breakaway | 5112bf3: one retry 30 mm nearer the reference | FAIL | retries read b11 b12 b14 b15 rt1; left rail top 1.43 mm, inner face 0.31 mm - from lt2's free-air read |
| round 2 | a909b83 | fbee884: + 3 retry rounds | FAIL | same (rs0 / rs1 never read; lt2 still taken) |
| round 2 | a909b83 | 26f2acd: + an early read is screened and retried | **pass** | - |

Per seed, final touch set: 7 - belt 16, left top 3, left side 3, right top 2 (screened b15, b12r1); 11 - belt 15, 3, 3, 2 (b12 and
its 3 retries never read); 23 - belt 16, 3, 3, 2 (screened lt2, b12r0, b12r1).

Not recovered on any seed: the right rail's inner face. rs0 / rs1 hold 5.2-6.7 N of friction at every start tried (the 6 N
breakaway cap never moves them) and rs2 is out of the arm's reach, so the fit leaves `right_face_v_m` at the drawing and does not
judge it (seed 23 under the lane head had 1 right side contact). Raising breakaway_force_n / max_force_n for side touches would
bring it back - Zach's call; a different approach to that face (e.g. from above the rail, or a via) is the next re-plan to try.

## homing-fixes round 3 (2026-12-10): seeds 7 11 23 31 37 - 4 of 5 seeds pass every routine; seed 31 refuses in the hand-eye

robot_skills 7547ce4 (+ origin/main 7bf6f44) on sim2real 58a2a7a. No force bound raised.

- Seed 31 (unseen): the cold PowerOn's hand-eye stop run used to abort at step 69 (FiducialDetection.corners must be finite). With
  the power-on sim's capture guard the run completes: one stop (r09) came back with every marker's corners non-finite (ids 20, 34-58),
  read as 'marker not seen' and recorded in summary.json bad_captures. The camera fit is 0.66 mm off (gate 5 mm), but the hand-eye
  subtree's own felt-vs-seen belt gate refuses by name: "belt: felt minus seen belt3 +1.0 mm (limit 1 mm)", so PowerOn fails and
  the background and conveyor routines never run. Homing recovered every zero (worst 0.0275 deg) and is marked FAIL only because
  the PowerOn tick failed. Not attributed yet: whether belt3's 1.0 mm comes from the restored touch ceiling or from the lost stop.
- Same abort on origin/main: CollectHandEye is byte-identical there, the hand-eye box's own origin/main (44b6b70) builds
  FiducialDetection from the same unchecked pixels, and robot_msgs run_hw_sequence returns an aborted Recording on any step error.
- Seed 37 (unseen): every routine passes; no bad captures.
- Right rail inner face (round 3 item 4), seed 23 twin, 3 seeds each at the 6 N caps: claw at 0 deg - holds 3.6-6.8 N at every
  point tried (y -0.15 / -0.08 / 0, z 90 / 96 / 106 mm, approach tilted +-27 deg in the plane), the claw never meets the face, one
  false free-air read; claw -90 deg holds 5.8-7.7 N; 180 deg out of reach. Claw +90 deg: holds 3.8-4.5 N and the claw does meet
  the face (2 of 3 read at a 6 mm pull-back), but in the full seed-23 run the face it fits is 5.0 mm off (limit 0.3 mm) - the
  record's side-contact model assumes the 0 deg claw. Not kept: the fit would need the claw turn in its contact geometry.
