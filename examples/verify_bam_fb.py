"""Exercise the skill on the stock BAM FB twin's tray and near-fold starts."""

from functools import partial
import json
import math

from bam_fivebar.kinematics import forward_pose, inverse_pose, tool_ik
from bam_rack_twin.hardware import full_arm
from bam_rack_twin.hardware.fivebar_homed import ladder_bench
from bam_rack_twin.hardware.fivebar_run import bench_real

from robot_skills import recover_to_ready


def main():
    geometry = bench_real()
    bench = ladder_bench(geometry)
    cell = full_arm.full_arm_cell("cap")
    compensation = full_arm.load_full_arm_comp(full_arm.FULL_ARM_COMP, geometry)
    tray_tcp = (0.400, 0.596)
    tray_pose = inverse_pose(bench, *tool_ik(bench, *full_arm.FULL_ARM_TOOL.j4_of(tray_tcp)))
    fold_pose = forward_pose(geometry, math.radians(64), math.radians(-291))
    results = {}
    for name, pose in (("tray", tray_pose), ("near_fold", fold_pose)):
        twin = full_arm.full_arm_twin(
            geometry, cell, start_motors=(pose.j2, pose.c1), watchdog_s=math.inf
        )
        execute = partial(
            full_arm.recover_to_ready, twin, twin.servo_map_truth, bench, compensation, cell
        )
        outcome = recover_to_ready(execute)
        results[name] = {"ready": outcome.ready, **outcome.evidence}

    print(json.dumps(results, indent=2))
    tray = results["tray"]
    near_fold = results["near_fold"]
    if not (
        tray["ready"] and tray["lift_m"] > 0
        and max(map(abs, tray["off_ready_deg"])) <= math.degrees(full_arm.RECOVER_REACH_RAD)
        and not near_fold["ready"] and near_fold["result"].startswith("refused:")
        and near_fold["rest_fold_margin"] < full_arm.RECOVER_FOLD_MARGIN_MIN
    ):
        raise SystemExit("BAM FB recovery did not match the stock twin's expected outcomes")


if __name__ == "__main__":
    main()
