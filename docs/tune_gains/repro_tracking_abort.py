#!/usr/bin/env python3
"""Minimal repro: TuneGains' bench dies on a joint whose identification tape outruns its torque (found by the CAN 11 dress rehearsal).

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/repro_tracking_abort.py

The frozen ruler's own robot (tests/acceptance/test_tune_gains_skill.py: make_rig, its PendulumBoardBackend and hidden truth, its
given servo), with ONE change: the envelope is the CAN 11 deployment's (origin 0.263 rad, travel 3.045 rad, 683 deg/s = 11.92 rad/s,
src/deployments/pendulum_can11/config/hardware.py on bam_ws origin/main), the envelope the deployed stage needs to replay the
deployment's own logs (pidtuna ServoSim refuses a logged tape beyond travel or speed).

What it shows, in three steps:
1. pidtuna's own sim (ServoSim on the ruler's truth, the as-found gains) plays every identification tape to the end: "ident-fast"
   saturates at the cap and lags, but ServoSim aborts only when the joint leaves the ENVELOPE (|q - origin| > travel + 0.15 rad).
2. The skill's RobotPlant aborts "ident-fast" after ~0.1 s: its plan's guard is FailWhen(TrackingError(max=0.15 rad)) - the joint
   leaving its REFERENCE by 0.15 rad, a stricter rule than ServoSim's (plant.py's docstring says "the same two aborts a simulated tune
   applies"). The joint is left moving fast, and the next tape's approach starts from it at zero commanded velocity, trips the same
   guard on its first rows, and RobotPlant.run raises "never started".
3. The whole bench tree (run_tune_gains, stage "bench") therefore ends FAILURE at TuneOnTrajectories: the tune never gets past
   identification. On the CAN 11 twin of record the same happens (examples/tune_gains_can11.py bench: 2273 commands, 23 s).

Nothing here edits the skill or the ruler; it imports the ruler read-only.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PIDTUNA_WORKERS", "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "acceptance"))

import numpy as np  # noqa: E402
import test_tune_gains_skill as ruler  # noqa: E402  the frozen ruler, read-only
from pidtuna import Envelope, Gains  # noqa: E402
from pidtuna import tapes as tape_math  # noqa: E402
from pidtuna.plants.servo_sim import ServoSim  # noqa: E402
from pidtuna.types import Controller  # noqa: E402

from robot_skills.skills import tune_gains  # noqa: E402
from robot_skills.skills.tune_gains.plant import RobotPlant  # noqa: E402

CAN11_DEPLOYMENT_ENVELOPE = Envelope(travel_rad=3.0452, max_speed_rad_s=683.0 * np.pi / 180.0, origin_rad=0.263)


def main() -> int:
    servo = dataclasses.replace(ruler.given_servo(), envelope=CAN11_DEPLOYMENT_ENVELOPE)
    found = ruler.as_found_gains()
    controller = Controller(Gains(kp=found.kp, kd=found.kd), servo.feedforward, label="as found")
    tapes = tape_math.identification(servo)

    print("1. pidtuna ServoSim (the ruler's truth), identification at the as-found gains:")
    sim = ServoSim(servo, ruler.pidtuna_truth(ruler.TRUTH))
    for tape in tapes:
        trace = sim.run(tape, controller)
        error = np.abs(trace.q - trace.q_target)
        print(f"   {tape.name:<13} {trace.reason:<10} rows {len(trace.t):5d}  max |q - q_target| {error.max():.3f} rad")

    print("2. the skill's RobotPlant on the ruler's robot (make_rig), the same tapes and gains:")
    rig = ruler.make_rig(found.kp, found.kd)
    plant = RobotPlant(rig.robot, servo.with_gains(found))
    for tape in tapes:
        try:
            trace = plant.run(tape, controller)
            state = rig.interface.read()
            print(f"   {tape.name:<13} {trace.reason[:60]:<60} rows {len(trace.t):5d}; joint left at qd {float(state.velocity[0]):+.2f} rad/s")
        except RuntimeError as error:
            print(f"   {tape.name:<13} RAISED: {error}")

    print("3. the bench tree (run_tune_gains, stage bench) on a fresh ruler robot:")
    with tempfile.TemporaryDirectory() as folder:
        targets = tune_gains.save_targets(Path(folder) / "pid_targets.json", [servo])
        rig = ruler.make_rig(found.kp, found.kd)
        run = tune_gains.run_tune_gains(rig.robot, targets_path=targets, stage="bench", ledger_path=Path(folder) / "ledger.jsonl")
        print(f"   {run.result}: {run.report.get('result')} ({rig.backend.writes} commands)")
    return 0 if run.result != "SUCCESS" else 1


if __name__ == "__main__":
    sys.exit(main())
