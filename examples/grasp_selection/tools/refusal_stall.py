"""The UR5e's select_grasps stall, offline, from a recorded pick20 run: the same world, looked at again and again, with and without the
trajectory step's refusals fed back (GraspScene.refused).

The coordinator's bug (2026-12-05, pick_loop_agent bd55452 ``--select-grasps --oracle-look``, seed 5: 2.8 attempts/min, 4,448 identical
"claw under scene top [transit]" refusals): select_grasps keeps nothing, so the grasp whose path the trajectory step refused came back
first on every look. This rebuilds the cell from the run's seed, puts every item and the arm where the recording has them at ``--t``,
and runs the run's own pieces (read-only imports): the oracle look (pick20.oracle.from_pick20), pick20.select_rank's UrKinematics and
ur_params, then Pick20Parts' whole-pick plan (_precheck: build_waypoints + generate_trajectory) on each chosen grasp - ``--looks`` times.

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/pick_loop_agent/src:<bam_ws-armhold>/src/dev/bam_pick_worlds:\
<bam_ws-armhold>/src/core/mdp/env/sim/bam_arm:<robot_skills>/src:<bam_ws>/src/core/robot_msgs/src:... \
        /home/bam/bam_ws/src/dev/bam_pick_worlds/.venv/bin/python -P refusal_stall.py RUN --t 60 --looks 8
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--t", type=float, default=60.0, help="the recorded time whose world is looked at (s)")
    parser.add_argument("--looks", type=int, default=8)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    from robot_msgs.sensor import JointState
    from robot_skills.pick_loop.bt_types import StartState
    from robot_skills.pick_loop.grasp_select import GraspScene, RefusedPlan, RobotState, grasp_yaw, select_grasps

    from pick_loop_agent.pick20.cell import Pick20Cell
    from pick_loop_agent.pick20.oracle import from_pick20
    from pick_loop_agent.pick20.parts import Pick20Config, Pick20Parts
    from pick_loop_agent.pick20.select_rank import UrKinematics, ur_params

    summary = json.loads((args.run / "summary.json").read_text())
    seed = int(summary["config"]["seed"])
    cell = Pick20Cell(seed=seed, n_items=30, tray_half_xy=(0.25, 0.25))
    parts = Pick20Parts(cell, Pick20Config(**{k: v for k, v in summary["config"].items() if k in ("min_gap_m", "seed", "quality")}))
    parts.oracle = lambda: from_pick20(cell)
    rec = pickle.loads((args.run / "dashboard.pkl").read_bytes())
    i = int(np.clip(np.searchsorted(rec.t, args.t), 0, len(rec.t) - 1))
    pc = cell.pc
    for name, adr in pc.item_qpos.items():  # every item where the recording has it (MuJoCo free joint: xyz, quat wxyz)
        x, y, z, w = rec.body_quaternions[name][i]
        pc.data.qpos[adr:adr + 7] = (*rec.body_positions[name][i], w, x, y, z)
    q = np.radians(rec.joints_deg[i])
    pc.data.qpos[pc.arm_qpos] = q
    mujoco.mj_forward(pc.model, pc.data)
    position = np.r_[q, cell.gripper.gap_m()]
    t0 = float(rec.t[i])

    def start_at(now: float) -> StartState:
        state = JointState(name=tuple(cell.joint_names), position=position, velocity=np.zeros(7))
        return StartState(state=state, accel=np.zeros(7), owner="hold", at_s=None, start_s=now, bottleneck="arm", stamp_s=now)

    kinematics, params = UrKinematics(parts), ur_params()
    out = {"run": str(args.run), "t_s": t0, "arm_deg": [round(float(v), 1) for v in rec.joints_deg[i]]}
    for feed_back in (False, True):
        refused, rows = [], []
        for k in range(args.looks):
            now = t0 + 0.2 * k
            frame = cell.render_depth(now)
            proposals = parts.detect(type("Photo", (), {"frame": frame, "frame_stamp_s": now, "tag": ""})())
            state = RobotState(now_s=now, tcp_xyz=tuple(float(v) for v in parts.tcp_xyz(position)), joints=tuple(map(float, position)))
            verdicts = select_grasps(list(proposals.candidates), state, kinematics, GraspScene(refused=tuple(refused) if feed_back else ()),
                                     params)
            best = next((v for v in verdicts if v.chosen), None)
            if best is None:
                rows.append({"look": k, "chosen": None})
                continue
            why = parts._precheck(best.candidate, start_at(now))
            rows.append({"look": k, "chosen": best.candidate.object_id, "xyz_mm": [round(1e3 * v) for v in best.candidate.xyz],
                         "plan": "OK" if why is None else why, "rejected_as_refused": sum(v.reject_kind == "refused" for v in verdicts)})
            if why is not None:
                refused.append(RefusedPlan(xyz=best.candidate.xyz, t_s=now, reason=why, yaw_rad=grasp_yaw(best.candidate.grasp.pose)))
            if why is None and feed_back:
                break
        out["with_refusals" if feed_back else "without"] = rows
        print(("WITH refusals fed back" if feed_back else "WITHOUT (select_grasps as bound in bd55452)") + ":")
        for row in rows:
            print("  ", json.dumps(row))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
