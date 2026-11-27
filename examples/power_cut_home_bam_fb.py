"""Exercise the stock seven-axis BAM FB cold home after an unpowered MuJoCo drop.

Run with the sim2real Python environment. This entry point has no hardware backend.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from sim2real.sim.homing import routine_check, routine_ruler
from sim2real.sim.homing.fullarm_check import run_episode
from sim2real.sim.homing.fullarm_plant import (
    ArmStart, FIVEBAR, JOINTS, ROLE, TURN_RAD, FullArmHomingPlant, StartRefused, wrap_turn,
)

ROW = "park_first+witness+J1 @ READY"
STILL_RAD_S = 0.01
SETTLE_LIMIT_S = 20
SAMPLE_S = 0.05
FIVE_BAR_OUTPUT_TURN_RAD = math.radians(36)  # 10:1 transmission, as in the stock rack witness.


def trial(cell_index, kick):
    cell = routine_ruler.grid_cells()[cell_index]
    start = ArmStart(**{key: value for key, value in cell.items() if key != "cell"})
    options = routine_check.plant_kwargs("nominal")
    plant = FullArmHomingPlant(**(options | routine_check.j1_plant([ROW]) | {"settle_s": 0.0}))
    result = {"cell": cell_index, "start": start.name, "kick_rad_s": kick, "accepted": False}
    try:
        plant.reset(start)
    except StartRefused as error:
        return result | {"outcome": f"initial placement refused: {error}"}

    sim = plant.sim
    # WHY keep J1 and W1 kicks outside the closed five-bar loop: this supplies
    # nonzero initial motion without injecting a linkage-closure violation.
    for name in ("J1", "W1"):
        sim.data.qvel[plant.rig.dof_adr(name)] = kick
    for axis in sim.states:
        sim.stop(axis)
    still = 0
    for sample in range(round(SETTLE_LIMIT_S / SAMPLE_S)):
        sim.step(SAMPLE_S)
        speed = float(np.max(np.abs(sim.data.qvel)))
        still = still + 1 if speed < STILL_RAD_S else 0
        if (sample + 1) * SAMPLE_S >= 5.0 and still >= round(0.5 / SAMPLE_S):
            break
    else:
        return result | {"outcome": "unpowered start did not settle", "last_max_rad_s": speed}

    result["drop_s"] = (sample + 1) * SAMPLE_S
    result["contacts_before_home"] = plant.contacts()
    plant.start_belt = plant.belt_contacts()
    plant.start_settled_deg = {ROLE[joint]: math.degrees(plant._link(joint)) for joint in JOINTS}

    # The stock prior contains stop geometry and rotor phase calibration. It
    # never receives the settled pose, simulated zero or encoder turn choice.
    for joint in JOINTS:
        motor = plant._motor(joint)
        if joint in FIVEBAR:
            plant.hidden[joint] += FIVE_BAR_OUTPUT_TURN_RAD * (1 if kick >= 0 else -1)
        else:
            phase = math.radians(plant.rotor_phase_deg[joint])
            plant.hidden[joint] = motor - wrap_turn(motor + phase, TURN_RAD[joint])
    sim.power_up({role: plant.signs[role] * sim.joint_rad(role) for role in sim.states})
    sim.data.time = 0
    for values in plant.log.values():
        values.clear()
    plant._record(None)
    result["boot_readings_deg"] = {ROLE[joint]: math.degrees(plant.raw(joint)) for joint in JOINTS}

    # An empty phase list starts the stock procedure at phase zero on the
    # already settled plant. A reset here would place it back at the cut pose.
    procedure = routine_check.procedure_for(ROW)
    report = run_episode(procedure, plant, start, routine_check.prior_for("nominal"), resume_phases=[])
    result["report"] = asdict(report) | {"homes_j1": True}
    result["outcome_class"] = routine_ruler.outcome_class(result["report"])
    result["accepted"] = (result["outcome_class"] == "homed" and not report.guard_breach_ticks
                          and not report.self_contact_ticks and not report.belt_after_liftoff_ticks)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", type=int, action="append", required=True)
    parser.add_argument("--kick", type=float, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(not 0 <= cell < len(routine_ruler.grid_cells()) for cell in args.cell):
        parser.error("--cell must index the stock homing start grid")
    if any(not math.isfinite(kick) for kick in args.kick):
        parser.error("--kick must be finite")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in args.cell:
        for kick in args.kick:
            rows.append(trial(cell, kick))
            args.out.write_text(json.dumps({"procedure": ROW, "simulation": True, "cases": rows}, indent=2) + "\n")
            row = rows[-1]
            print(cell, kick, row.get("outcome", row.get("outcome_class")), "accepted:", row["accepted"], flush=True)
    return 0 if all(row["accepted"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
