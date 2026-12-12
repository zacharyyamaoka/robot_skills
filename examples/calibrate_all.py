"""Run the calibration wizard (CalibrateAll: CalibrateKt, CalibrateFriction, IdentifyMasses) on the bam_fb_v2 twin with a sealed actuator
truth, and print each step's outcome, the recovered values against that truth, and where the run folders are.

    /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_skills/tests:/home/bam/robot_msgs/src:/home/bam/robot_behaviour_tree/src:/home/bam/robot_models/src:/home/bam/sim2real/src:/home/bam/robot_controllers/src:/home/bam/bam_ws/src/dev/bam_cad_descriptions:/home/bam/bam_ws/src/core/bam_robot_descriptions/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python /home/bam/robot_skills/examples/calibrate_all.py --scenario answered

`--scenario`: answered (the person clamps 500 g after 40 s and removes it after 25 s), never_answered (nobody comes: CalibrateKt is
skipped after 5 simulated minutes, the rest runs), remove_unanswered (the weight stays in: payload_unknown, IdentifyMasses skipped).
The person is a ScriptedOperator and the cell's clock is simulated, so the 5 minutes pass in no wall time. The twin and its truth are
tests/calibration_twin.py (the acceptance tests' harness).

Hardware: NOT RUN. `--rig module:function` runs the same tree on any cell: the function returns (a CalibrationRig whose `run` plays a
JointCommandSequence through that cell's HardwareInterface, robot_msgs.control.run_sequence, and whose operator is a FileOperator or a
ConsoleOperator; the blackboard: calibration_dir, kt_poses, kt_check_poses, friction_poses, friction_drives, friction_prior, poses,
payload_unknown False, kt_result "", friction_result "", why ""). No cell has that function yet: reports/calibrate-kt-friction-2026-12-02.html
says what the rack pendulum and the arm still need.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", default="answered", choices=("answered", "never_answered", "remove_unanswered"))
    parser.add_argument("--out", default=None, help="the calibration folder (default: a fresh temporary one)")
    parser.add_argument("--rig", default=None, help="module:function returning (CalibrationRig, blackboard) for a real cell")
    args = parser.parse_args(argv)
    if args.rig:
        return run_on_rig(args.rig)

    from calibration_twin import JOINTS, SEALED, TODAY, run_wizard

    out = Path(args.out or tempfile.mkdtemp(prefix="calibrate-all-"))
    run = run_wizard(args.scenario, out)
    board = run.blackboard
    print(f"CalibrateAll ({args.scenario}): {run.statuses[-1]} in {len(run.statuses)} ticks, {run.cell.clock_s():.0f} s simulated, "
          f"{run.wall_s:.0f} s wall")
    for step in board["calibration_summary"]["steps"]:
        print(f"  {step['step']:<18} {step['outcome']}")
    for when, key, prompt in run.operator.asked:
        answered = [a for a in run.operator.answered if a[1] == key]
        withdrawn = [w for w in run.operator.withdrawn if w[1] == key]
        print(f"  asked at {when:7.1f} s: {prompt!r}; " + (f"answered {answered[0][2]!r} at {answered[0][0]:.1f} s" if answered else
                                                          f"no answer, withdrawn at {withdrawn[0][0]:.1f} s" if withdrawn else "open"))
    for joint, drive in board.get("kt_fit", {}).get("drives", {}).items():
        if drive["kt_scale"] is not None:
            truth = SEALED.board(joint)["kt_scale"]
            print(f"  Kt {joint}: {drive['kt_scale']:.4f} (truth {truth:.4f}, {100 * (drive['kt_scale'] / truth - 1):+.2f} %)")
    for joint, drive in board.get("friction_fit", {}).get("drives", {}).items():
        truth = SEALED.board(joint)
        print(f"  friction {joint}: Fc0 {drive['coulomb_nm']:.3f} (truth {truth['coulomb_nm']:.3f}, today {TODAY[joint]['coulomb_nm']:.3f}), "
              f"Kl {drive['load_coeff']:.3f} ({truth['load_coeff']:.3f}), static {drive['static_nm']:.3f} ({truth['static_nm']:.3f}), "
              f"viscous {drive['viscous_nm_s_rad']:.3f} ({truth['viscous_nm_s_rad']:.3f})")
    if "friction_check" in board:
        share = board["friction_check"]["feedback_share"]
        print(f"  feedback share on held-out sweeps: fitted {share['fitted']:.3f}, today's constants {share['today']:.3f}")
    print(f"  summary: {board['calibration_summary']['path']}")
    print(json.dumps({"joints": JOINTS, "calibration_dir": str(out)}))
    return 0 if run.statuses[-1] == "SUCCESS" else 1


def run_on_rig(spec: str) -> int:
    """CalibrateAll on a cell a deployment binds: ticked on the cell's own clock, every 10 ms while a leaf waits (a person, a run)."""
    import importlib

    from robot_behaviour_tree.cpp_controller import tree_controller

    module, _, name = spec.partition(":")
    rig, blackboard = getattr(importlib.import_module(module), name)()
    controller = tree_controller(ROOT / "src" / "robot_skills", "CalibrateAll", engine="python", robot=rig, blackboard=dict(blackboard))
    status = "RUNNING"
    while status == "RUNNING":
        status = controller.tick_once()
        if status == "RUNNING":
            rig.wait_s(0.01)
    summary = controller.blackboard.get("calibration_summary") or {}
    for step in summary.get("steps", ()):
        print(f"  {step['step']:<18} {step['outcome']}")
    print(f"  summary: {summary.get('path')}")
    return 0 if status == "SUCCESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
