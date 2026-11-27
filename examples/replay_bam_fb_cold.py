"""Replay the recorded BAM FB cold shoulder pose through stock recovery in the twin."""

import argparse
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
from unittest.mock import patch

from bam_fivebar.kinematics import fold_margins, forward_pose, pose_violations
from bam_fivebar.recovery import branch_of, kind_of
from bam_rack_twin.hardware import full_arm
from bam_rack_twin.hardware.fivebar_homed import ladder_bench
from bam_rack_twin.hardware.fivebar_run import bench_real

from robot_skills import recover_to_ready


def describe_pose(bench, pose):
    branch = branch_of(bench, pose)
    return {
        "j2_deg": math.degrees(pose.j2),
        "c1_deg": math.degrees(pose.c1),
        "j3_deg": math.degrees(pose.j3),
        "branch": asdict(branch),
        "configuration": kind_of(branch).value,
        "fold_margin": fold_margins(bench, pose.j2, pose.j3, pose.c1).minimum,
        "stock_sample_problems": pose_violations(bench, pose),
    }


def replay(optical_record, homing_record):
    optical = optical_record["abs_deg"]
    geometry = bench_real()
    bench = ladder_bench(geometry)
    start_j2 = math.radians(optical["J2_craig"])
    start_c1 = math.remainder(math.radians(optical["C1_craig"]), math.tau)
    start = forward_pose(bench, start_j2, start_c1)
    if start is None:
        raise ValueError("The recorded shoulders do not close on the stock assembly")

    cell = full_arm.full_arm_cell("cap")
    target = forward_pose(bench, *full_arm.ready_motors(bench, cell))
    if target is None:
        raise ValueError("The stock Ready target does not close on the operating assembly")

    twin = full_arm.full_arm_twin(geometry, cell, start_motors=(start_j2, start_c1))
    compensation = full_arm.load_full_arm_comp(full_arm.FULL_ARM_COMP, geometry)
    start_time = twin.read().t_s
    # WHY: The twin truth map isolates the stock pose refusal from a separate
    # stale-reference refusal in the real arm's archived homing record.
    with patch.object(twin, "send", wraps=twin.send) as send:
        outcome = recover_to_ready(
            partial(full_arm.recover_to_ready, twin, twin.servo_map_truth, bench, compensation, cell)
        )
    return {
        "optical_pose_stamp_utc": optical_record["pose_stamp_utc"],
        "start": describe_pose(bench, start),
        "stock_target": describe_pose(bench, target),
        "stock_rest_margin_min": full_arm.RECOVER_FOLD_MARGIN_MIN,
        "stock_sample_margin_min": bench.envelope.fold_margin_min,
        "stock_recovery": dict(outcome.evidence),
        "ready": outcome.ready,
        "five_bar_command_count": send.call_count,
        "simulated_elapsed_s": twin.read().t_s - start_time,
        "archived_references_checked_utc": homing_record["checked_utc"],
        "archived_references_valid": homing_record["valid"],
        "archived_reference_refusal": homing_record["stock_refusal"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optical", type=Path, help="Recorded optical_sag.json")
    parser.add_argument("homing", type=Path, help="Archived current-homing.json")
    args = parser.parse_args()
    report = replay(json.loads(args.optical.read_text()), json.loads(args.homing.read_text()))
    print(json.dumps(report, indent=2))
    # These are witnesses from the archived t=0 path screen, independent of the
    # stock button's result string and the twin's own classification.
    if not (
        report["start"]["branch"] == {"closure": -1, "secondary": -1, "straight": 1}
        and report["stock_target"]["configuration"] == "working"
        and not report["stock_target"]["stock_sample_problems"]
        and math.isclose(report["start"]["j3_deg"], 3.10, abs_tol=0.01)
        and math.isclose(report["start"]["fold_margin"], 0.01962, abs_tol=0.00001)
        and report["start"]["stock_sample_problems"]
        and report["archived_references_valid"] is False
        and not report["ready"]
        and report["five_bar_command_count"] == 0
        and report["simulated_elapsed_s"] == 0.0
        and report["stock_recovery"]["result"].startswith("refused: the rest is ")
    ):
        raise SystemExit("The measured cold-start reproduction changed")


if __name__ == "__main__":
    main()
