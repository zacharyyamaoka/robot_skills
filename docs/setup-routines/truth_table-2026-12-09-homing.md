# Setup routines on the bam_fb_v2 sim twin: NOT ALL PASS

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
| 23 | conveyor_probing | FAIL | belt tilt along: |0.3161655592869793| over 0.05 deg; over the conveyor test's limits: {'belt tilt along': 0.3161655592869793, 'crown': 0.48324080625599786, 'left rail inner face (across, at the reference)': 0.42256349560270223, 'left rail top (z, at the reference)': 1.513477654470421, 'right rail top (z, at the reference)': 0.6247244117533626} |
| 23 | hand_eye | pass |  |
| 23 | background | pass |  |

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
| 7 | conveyor_probing | belt height at the reference | mm | 3.484 | 3.406 | -0.0788 | 0.300 | yes |
| 7 | conveyor_probing | belt tilt across (left up) | deg | 0.492 | 0.498 | 0.0064 | 0.050 | yes |
| 7 | conveyor_probing | belt tilt along | deg | 0.061 | 0.050 | -0.0115 | 0.050 | yes |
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
| 11 | conveyor_probing | belt height at the reference | mm | 0.657 | 0.589 | -0.0680 | 0.300 | yes |
| 11 | conveyor_probing | belt tilt across (left up) | deg | 0.459 | 0.469 | 0.0099 | 0.050 | yes |
| 11 | conveyor_probing | belt tilt along | deg | -0.192 | -0.213 | -0.0209 | 0.050 | yes |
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
| 23 | conveyor_probing | belt height at the reference | mm | 0.630 | 0.335 | -0.2949 | 0.300 | yes |
| 23 | conveyor_probing | belt tilt across (left up) | deg | 0.482 | 0.532 | 0.0496 | 0.050 | yes |
| 23 | conveyor_probing | belt tilt along | deg | -0.087 | 0.229 | 0.3162 | 0.050 | NO |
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

## homing-fixes (2026-12-10): seed 23's conveyor probing fails under the restored touch_off ceiling - Zach's call

robot_skills ce4e1ef (touch_off: `lead <= max_force_n / k` absolute again) + sim2real d333d11 (stop-box skew in build_rig). Seeds 7
and 11 pass 8 of 8; seed 23 passes homing, hand-eye and background and FAILS conveyor probing: belt tilt along 0.316 deg (gate 0.05),
7 of 26 conveyor touches stop on press_timeout (b11 b12 b14 b15 rt1 rs0 rs1).

Attribution (seed 23 alone, same sim2real d333d11): touch_off af0a604 (the (leg + max) / k ceiling) - conveyor passes, 1 press
timeout (rs1); touch_off ce4e1ef - 7 press timeouts, reproduced twice with the same 7. The ceiling, not the skew move, is the cause.
Nothing was loosened (max_force_n 6 N, push 4 N, breakaway 6 N, leg 6 N; trip 0.35 N.m on revolute_6 / 7).

What each failing touch lacked (k = the touch's servo stiffness conveyor_cell_sim sets; the first tare's free-air lead; the trip
line's residual when the press timeout stopped it):

| touch | k (N/m) | start hold lead mm (N) | first tared free-air lead mm (N) | room left under 6 N (N) | residual at stop (N.m) | short of the 0.35 trip (N.m) | under af0a604 |
|---|---|---|---|---|---|---|---|
| b11 | 1280 | 0.09 (0.1) | 0.47 (0.6) | 5.4 | 0.226 | 0.124 | force |
| b12 | 1013 | 3.87 (3.9) | never broke away | 2.1 | 0.000 | 0.350 | force |
| b14 | 857 | 1.56 (1.3) | 2.35 (2.0) | 4.0 | 0.183 | 0.167 | force |
| b15 | 995 | 0.66 (0.7) | 1.71 (1.7) | 4.3 | 0.138 | 0.212 | force |
| rt1 | 1292 | 1.90 (2.4) | 2.23 (2.9) | 3.1 | 0.261 | 0.089 | force |
| rs0 | 1685 | 3.75 (6.3) | never broke away | -0.3 | 0.000 | 0.350 | force |
| rs1 | 3451 | 1.14 (3.9) | 1.47 (5.1) | 0.9 | 0.330 | 0.020 | press_timeout |

Reading: b12 and rs0 never break away - friction holds 3.9 N / 6.3 N at the start, so 6 N leaves 2.1 N / none to move the tool;
af0a604 granted up to that hold again on top (up to 6 + 3.9 / 6 + 6 N). The others tare, but the running tare's free-air lead grows
during the descent and the press is left 0.02-0.21 N.m short of the trip (~0.15-1.6 N at the tool at the module's ~0.13 N.m per N).
Under af0a604 the same touches could lead by up to free-air lead (<= 6 N) + 4 N tared / + 6 N untared, i.e. at most 12 N.

Decision for Zach: raise max_force_n (a spec value: on the real arm it is the force a blocked or pressing tool can see) somewhere between
6 N and the 12 N af0a604 allowed - rs0's 6.3 N hold plus the 4 N push points at ~10 N - for these far conveyor touches, or keep 6 N and accept/re-plan seed 23's far touches. Not changed here.

Rerun: `/usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- nice -n 19 systemd-run --user --scope -q -p MemoryMax=5G -- env SIM2REAL_SRC=/home/bam/sim2real-worktrees/homing/src /usr/bin/python3 /home/bam/robot_skills-worktrees/homing/examples/setup_routines_sim.py --seeds 7 11 23 --out <folder>`
