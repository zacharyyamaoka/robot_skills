"""How many of each look's proposals fail IK at their grasp pose, and why: select_grasps over every look in a folder.

    <the viewer's python> ik_census.py LOOKS_FOLDER [--robot bam_fivebar] [--json OUT.json]

Per look and in total: proposals, IK OK (and how many only through the jaw-symmetric twin), each failure mode, each refusal reason (the
robot's own words, numbers stripped), what select_grasps finally rejected, and the run's own reach yardstick beside it (the five-bar's
reach map ``reach_map_ok``; the UR cell's ik_on_branch ``cell_ik_ok``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import looks as looks_io  # noqa: E402
from kinematics import kinematics_for  # noqa: E402

from robot_skills.pick_loop.grasp_select import select_grasps  # noqa: E402


def reason_key(detail: str) -> str:
    head = detail.split(" | yaw + 180 deg")[0].split(" (grasp centre")[0]
    return re.sub(r"-?\d+(\.\d+)?", "N", head)[:90]


def census(paths, robot: str | None = None) -> dict:
    cache: dict = {}
    rows, total = [], Counter()
    reasons, kinds = Counter(), Counter()
    for path in paths:
        look = looks_io.load(path)
        if robot and look.robot != robot:
            continue
        kin = kinematics_for(look.doc, cache)
        verdicts = select_grasps(look.proposals, look.robot_state, kin, look.scene, look.params)
        row = Counter(proposals=len(verdicts))
        for v in verdicts:
            doc = look.proposal_doc(v.candidate.object_id)
            if v.ik.ok:
                row["ik_ok"] += 1
                row["ik_ok_by_twin"] += v.ik.flipped
            else:
                row[f"ik_{v.ik.failure.value}"] += 1
                reasons[reason_key(v.ik.detail)] += 1
            if v.reject_kind:
                kinds[v.reject_kind] += 1
            row["chosen"] += v.chosen
            if "reach_map_ok" in doc:
                row["reach_map_ok"] += doc["reach_map_ok"]
                row["ik_ok_and_reach_map_ok"] += v.ik.ok and doc["reach_map_ok"]
            if "cell_ik_ok" in doc:
                row["cell_ik_ok"] += doc["cell_ik_ok"]
                row["agrees_with_cell"] += v.ik.ok == doc["cell_ik_ok"]
        rows.append({"look": look.name, "robot": look.robot, **row})
        total.update(row)
    return {"looks": len(rows), "total": dict(total), "ik_reasons": dict(reasons.most_common()), "rejected_by": dict(kinds), "rows": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("looks", type=Path)
    parser.add_argument("--robot", default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    out = census(looks_io.folder(args.looks), args.robot)
    t = out["total"]
    n = max(t.get("proposals", 0), 1)
    print(f"{out['looks']} looks, {t.get('proposals', 0)} proposals: IK OK {t.get('ik_ok', 0)} ({100 * t.get('ik_ok', 0) / n:.0f} %), "
          f"{t.get('ik_ok_by_twin', 0)} of them only at yaw + 180 deg")
    for key in sorted(k for k in t if k.startswith("ik_") and k not in ("ik_ok", "ik_ok_by_twin", "ik_ok_and_reach_map_ok")):
        print(f"  {key[3:]:<16} {t[key]:4d}  ({100 * t[key] / n:.0f} %)")
    print("refusals, the robot's words:")
    for reason, count in out["ik_reasons"].items():
        print(f"  {count:4d}  {reason}")
    if "reach_map_ok" in t:
        print(f"reach map (the run's rank check) says reachable: {t['reach_map_ok']}; IK OK and reach map OK: {t.get('ik_ok_and_reach_map_ok', 0)}")
    if "cell_ik_ok" in t:
        print(f"the cell's ik_on_branch says OK: {t['cell_ik_ok']}; agreement with this IK: {t['agrees_with_cell']} of {t['proposals']}")
    print(f"select_grasps rejected: {out['rejected_by']}; chosen: {t.get('chosen', 0)}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
