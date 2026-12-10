# The pendulum homing proof: one command

One command proves that the homing skill for the CAN 11 pendulum (`HomePendulumBottom`, picked by `Home.for_robot`)
finds a zero it was never told, on simulated copies of the pendulum (twins). No hardware is opened.

```bash
env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_home_pendulum.py /home/bam/robot_skills/tests/test_import_light.py
```

Expected last line: `41 passed`, nothing skipped, nothing failed. Measured 2026-12-10 on the workstation while it
was heavily loaded (load average about 165 on 24 threads): 2 min 16 s and 3 min 5 s. The budget is 5 minutes.

To run it on another checkout (a worktree), replace the three `/home/bam/robot_skills` paths with that checkout's path.
An agent runs it behind the device-free wrapper: put
`/usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- ` in front.

## What it proves

| Claim | How it is checked | Measured |
|---|---|---|
| The skill recovers a hidden zero | 8 seeded twin copies, each with its own hidden bottom (-22.2 to +19.9 degrees) and its own start inside the friction band (either side). The skill gets the description priors and the robot config only. Gate: found bottom within 0.1 degree of the hidden one, on every copy. | worst copy 0.0114 degree |
| The define really moves the twin's frame (homing_agent idea I-008) | At the define the reading jumps by exactly the found zero while the true angle does not; the hidden bottom then reads 0 within 0.1 degree; after a move to +10 degrees sent in the homed frame, the reading is still the true angle from the hidden bottom within 0.1 degree. | worst copy 0.0114 degree |
| The frame check can fail | Mutant: a backend that drops defines. The sequence still reports "homed", and the frame check goes red. | reads 3.70 degrees wrong |
| A limp drop alone is not homing | Lift 30 degrees, let go, call the rest position the bottom. | 5.93 degrees off |
| The down sweep is needed | Mutant on every copy: the up curve alone. | 3.7 to 4.8 degrees off |
| The cross-check is needed | A 0.3 N.m torque-sensing offset: with the release cross-check the skill refuses, named; without it (mutant) it homes 2.82 degrees wrong. | refused / 2.82 degrees |
| Works without friction | The frictionless twin (every loss off). | 0.0000 degree |
| Works on real-looking reads | The twin read like the real board (velocity noise 0.33 degree/s, encoder counts), at 1x and 2x noise. Mutant: judging "settled" by per-tick velocity times out, as the first real run did. | 0.0093 degree |
| Homing needs no pick stack | `tests/test_import_light.py`: importing `robot_skills`, its home and calibrate skills, `Home.for_robot`, and the bring-up tasks and trees never asks for `robot_grasp_selector` or the pick loop. | 5 passed |

## Why it is built this way

- **It never skips.** The twin tests used to skip when the twin package was missing, so the same proof read
  "8 skipped" in one environment, failed in another and ran past 5 minutes in a third. With a package missing, every
  twin test now fails and prints the command above (the tests that need no twin still run).
- **The environment is declared and light.** `tests/homing_proof_requirements.txt` lists four things: pytest, sim2real
  with MuJoCo, the rack twin (CAN 11's twin of record) and robot_bt. `robot_skills` itself comes from `PYTHONPATH`, so
  the grasp selector and robot_probe are not installed at all. The proof passing there is the import split, for real.
- **Why a requirements file, not a pyproject extra.** This repo's path sources are relative to its home in
  `bam_ws/src/core`, so a `uv run --extra ...` cannot resolve from a worktree. The requirements file uses absolute
  paths and works from any checkout.
- **Why `bam_traj_gen/src` is on `PYTHONPATH`.** The rack twin imports it, and it locates its local Ruckig Pro
  checkout by walking up from its own file. Installed into uv's cache it cannot find it; imported from the workspace it can.
- **Every twin run is played once, side by side.** The 16 runs are independent, so each gets its own process. One
  after another they took 5 min 46 s.

## Not covered here

- The real pendulum. This is the simulation proof that earns arm time; the hardware run is a separate step.
- How far a position hold sags (1.26 degrees at +10 degrees on the twin). That is tracking, not homing.
- `examples/home_pendulum_twin.py` and its own documented command are unchanged.
