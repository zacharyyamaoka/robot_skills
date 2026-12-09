#!/usr/bin/env python3
"""J1's real-arm acceptance: every EXPOSED park return in real pick sessions, rung or quiet by the trace detector.

    python3 -s /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/j1_park_ring_check.py <run folder> [<run folder> ...]

Per move of the session's j1.npz (50 Hz, rows only while a leg plays) whose name ends at the park ("...->park"): J1's swing and peak
speed from the measured angle, and the detector the noise session calibrated on 35 sound-checked holds (2026-12-08): p95 of
|tick-to-tick change of J1's measured speed| / 0.02 s; >= 800 deg/s^2 = RING (rings read 1041-1270, quiet returns 60-350, one 699).
EXPOSED = a swing >= 10 deg arriving at >= 16 deg/s peak (no slower return rang in 109). PASS: >= 15 exposed returns, 0 rings.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

RING_DEG_S2 = 800.0
EXPOSED_SWING_DEG = 10.0
EXPOSED_PEAK_DEG_S = 16.0
MIN_EXPOSED = 15
PARK_BOUND_DEG = 0.3  # Zach (relayed 2026-12-08): softer is fine inside ~0.3 deg


def returns(run: Path) -> list[dict]:
    z = np.load(run / "j1.npz", allow_pickle=True)
    t, q, move, names = z["t"], np.degrees(z["joint_rad"]), z["move"], [str(n) for n in z["move_names"]]
    target = np.degrees(z["target_rad"])
    rows = []
    for index, name in enumerate(names):
        if name.split("->")[-1].strip().split(" ")[0] != "park":
            continue
        for segment in np.split(np.nonzero(move == index)[0], np.nonzero(np.diff(np.nonzero(move == index)[0]) > 1)[0] + 1):
            if len(segment) < 6:
                continue
            tt, qq = t[segment], q[segment]
            speed = np.diff(qq) / np.diff(tt)
            detector = float(np.percentile(np.abs(np.diff(speed)) / 0.02, 95))
            swing, peak = float(abs(qq[-1] - qq[0])), float(np.max(np.abs(speed)))
            rest = float(qq[-1] - target[segment][-1])  # where the leg's last logged row sat against its target (the park error)
            rows.append({"run": run.name, "move": name, "t": float(tt[0]), "swing_deg": swing, "peak_deg_s": peak, "detector": detector, "rest_deg": rest,
                         "exposed": swing >= EXPOSED_SWING_DEG and peak >= EXPOSED_PEAK_DEG_S, "ring": detector >= RING_DEG_S2})
    return rows


def main(folders: list[str]) -> int:
    rows = [row for folder in folders for row in returns(Path(folder))]
    for row in rows:
        mark = ("RING" if row["ring"] else "quiet") if row["exposed"] else "(not exposed)"
        print(f"{row['run'][-16:]}  t {row['t']:7.1f} s  {row['move'][:34]:34s}  swing {row['swing_deg']:5.1f} deg  peak {row['peak_deg_s']:5.1f} deg/s  "
              f"detector {row['detector']:6.0f} deg/s^2  rest {row['rest_deg']:+.2f} deg  {mark}")
    exposed = [row for row in rows if row["exposed"]]
    rings = sum(row["ring"] for row in exposed)
    verdict = "PASS" if len(exposed) >= MIN_EXPOSED and rings == 0 else ("TOO FEW" if rings == 0 else "FAIL")
    worst = max((abs(row["rest_deg"]) for row in rows), default=float("nan"))
    print(f"\n{verdict}: {rings} rings in {len(exposed)} exposed park returns (need >= {MIN_EXPOSED}, 0 rings); worst park-leg end error "
          f"{worst:.2f} deg (bound ~{PARK_BOUND_DEG}; the leg's last logged row, before the hold settles)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
