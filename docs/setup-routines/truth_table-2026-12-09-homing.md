# Setup routines on the bam_fb_v2 sim twin: ALL PASS

Seeds 7, 11, 23; PowerOn's cold plug-in per seed (examples/power_on_sim.py --only cold); notes {"homing_start": "drawn"}.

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

## Hidden truth vs recovered

| seed | routine | quantity | unit | hidden | recovered | error | gate | pass |
|---|---|---|---|---|---|---|---|---|
| 7 | homing | worst |zero error| | deg | - | - | 0.0103 | 0.100 | yes |
| 7 | homing | J1 zero | deg | 162.353 | 162.353 | -0.0000 | 0.100 | yes |
| 7 | homing | J2 zero | deg | 140.583 | 140.578 | -0.0047 | 0.100 | yes |
| 7 | homing | C1 zero | deg | 153.224 | 153.214 | -0.0103 | 0.100 | yes |
| 7 | homing | W1 zero | deg | - | - | -0.0023 | 0.100 | yes |
| 7 | homing | W2 zero | deg | - | - | 0.0024 | 0.100 | yes |
| 7 | homing | W3 zero | deg | - | - | -0.0022 | 0.100 | yes |
| 7 | homing | CLAW zero | deg | - | - | 0.0000 | 0.100 | yes |
| 7 | conveyor_probing | belt height at the reference | mm | 3.484 | 3.420 | -0.0641 | 0.300 | yes |
| 7 | conveyor_probing | belt tilt across (left up) | deg | 0.492 | 0.495 | 0.0032 | 0.050 | yes |
| 7 | conveyor_probing | belt tilt along | deg | 0.061 | 0.045 | -0.0164 | 0.050 | yes |
| 7 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-218.5, 34.1, -66.5) | 0.9008 | 5.000 | yes |
| 7 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.8, 2.2, -0.1) | 0.1112 | - | (reported) |
| 7 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.6157 | - | (reported) |
| 7 | background | p95 |depth - true depth| | mm | - | - | 3.3778 | 6.000 | yes |
| 7 | background | coverage shortfall | fraction | 1.000 | 0.991 | 0.0091 | 0.050 | yes |
| 7 | background | median depth - true depth | mm | - | - | 1.0926 | - | (reported) |
| 11 | homing | worst |zero error| | deg | - | - | 0.0085 | 0.100 | yes |
| 11 | homing | J1 zero | deg | 148.507 | 148.507 | -0.0000 | 0.100 | yes |
| 11 | homing | J2 zero | deg | 147.294 | 147.290 | -0.0044 | 0.100 | yes |
| 11 | homing | C1 zero | deg | 127.330 | 127.322 | -0.0085 | 0.100 | yes |
| 11 | homing | W1 zero | deg | - | - | -0.0023 | 0.100 | yes |
| 11 | homing | W2 zero | deg | - | - | 0.0024 | 0.100 | yes |
| 11 | homing | W3 zero | deg | - | - | -0.0022 | 0.100 | yes |
| 11 | homing | CLAW zero | deg | - | - | 0.0000 | 0.100 | yes |
| 11 | conveyor_probing | belt height at the reference | mm | 0.657 | 0.588 | -0.0689 | 0.300 | yes |
| 11 | conveyor_probing | belt tilt across (left up) | deg | 0.459 | 0.468 | 0.0088 | 0.050 | yes |
| 11 | conveyor_probing | belt tilt along | deg | -0.192 | -0.213 | -0.0205 | 0.050 | yes |
| 11 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-217.7, 33.7, -66.9) | 0.9708 | 5.000 | yes |
| 11 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.8, 2.3, -0.1) | 0.0936 | - | (reported) |
| 11 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.7131 | - | (reported) |
| 11 | background | p95 |depth - true depth| | mm | - | - | 3.3911 | 6.000 | yes |
| 11 | background | coverage shortfall | fraction | 1.000 | 0.990 | 0.0100 | 0.050 | yes |
| 11 | background | median depth - true depth | mm | - | - | 1.1024 | - | (reported) |
| 23 | homing | worst |zero error| | deg | - | - | 0.0103 | 0.100 | yes |
| 23 | homing | J1 zero | deg | -100.411 | -100.411 | -0.0000 | 0.100 | yes |
| 23 | homing | J2 zero | deg | 100.282 | 100.277 | -0.0052 | 0.100 | yes |
| 23 | homing | C1 zero | deg | -15.237 | -15.247 | -0.0103 | 0.100 | yes |
| 23 | homing | W1 zero | deg | - | - | -0.0023 | 0.100 | yes |
| 23 | homing | W2 zero | deg | - | - | 0.0025 | 0.100 | yes |
| 23 | homing | W3 zero | deg | - | - | -0.0022 | 0.100 | yes |
| 23 | homing | CLAW zero | deg | - | - | 0.0000 | 0.100 | yes |
| 23 | conveyor_probing | belt height at the reference | mm | 0.630 | 0.588 | -0.0423 | 0.300 | yes |
| 23 | conveyor_probing | belt tilt across (left up) | deg | 0.482 | 0.489 | 0.0069 | 0.050 | yes |
| 23 | conveyor_probing | belt tilt along | deg | -0.087 | -0.111 | -0.0238 | 0.050 | yes |
| 23 | hand_eye | camera position | mm | (-217.8, 34.6, -66.4) | (-218.6, 33.6, -66.6) | 1.2371 | 5.000 | yes |
| 23 | hand_eye | camera rotation | deg | (177.7, 2.3, -0.1) | (177.9, 2.2, -0.1) | 0.1402 | - | (reported) |
| 23 | hand_eye | worst pick error at the belt (48 places) | mm | - | - | 0.7036 | - | (reported) |
| 23 | background | p95 |depth - true depth| | mm | - | - | 3.3780 | 6.000 | yes |
| 23 | background | coverage shortfall | fraction | 1.000 | 0.990 | 0.0097 | 0.050 | yes |
| 23 | background | median depth - true depth | mm | - | - | 1.0911 | - | (reported) |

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
