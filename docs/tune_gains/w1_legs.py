#!/usr/bin/env python3
"""W1's real moves (bam_fb_v2 first wrist, CAN 14, GIM4305-10): every move of W1's command in every real repick session of 2026-12-08,
with its command, feed-forward, board reading and torque - the evidence set W1's twin is judged on (w1_twin.py) and its friction and load
timing are identified from (w1_identify.py). Offline only: reads the archive, moves nothing.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/w1_legs.py

A move: W1's command leaves rest (under 0.02 deg a tick for >= 5 ticks) and comes back to rest, swinging >= 3 deg. Its window runs from
10 ticks before to 15 after (or to 2 ticks after a trip). A trip: the box guard's own row (``guard_tripped`` rises) with W1's one-tick
error step over 0.95 x the 0.7 deg line; a "command jump" when the command itself moved > 100 deg/s in one of the last 3 ticks (the stick-slip lane's
3 of 23: a step in the command, not the board), else a "lurch". WHY every move, not one named leg: the box's timeline.npz names the plan's
moves but not first_grasp's descents, and the lurches all sit on those descents' last ticks (the leg the claw's FF load term peaks on).

Per move (rows at the box's ~50 Hz exchange): t, W1 board / command (board frame, rad), the sent velocity, the sent feed-forward, the
board's torque and i_q, W1's kp_scale, and the claw's measured tilt (``tilt_rad``: W1 off L2's measured angle, so tilt - W1 = L2's
measured angle up to a constant: the five-bar's own lag is readable from it).

Split: by session, numpy default_rng(20261208), half FIT half HELD_OUT, drawn here before any twin or fit reads a move.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from pathlib import Path

import numpy as np

RUNS = "/archive/datasets/bam_rig/minipc/runs"
SESSIONS = "pick_loop_full_arm_repick_real_20261208T*"
OUT = Path("/home/bam/bam_ws/reports/media/tune-gains-w1-2026-12-08")
LEGS = OUT / "legs.json"
STEP_LINE_RAD = math.radians(0.7)  # full_arm WRIST_STEP_TRIP_DEG: the one-tick line the box trips W1 on
COMMAND_JUMP_DEG_S = 100.0
REST_RAD = math.radians(0.02)
REST_TICKS = 5
MIN_SWING_DEG = 3.0
PRE, POST = 10, 15
SPLIT_SEED = 20261208


def session_env(log: Path) -> dict:
    text = log.read_text(errors="ignore") if log.exists() else ""

    def env(name: str, default=None):
        m = re.search(rf"\b{name}=([^\s|]+)", text)
        return m.group(1) if m else default

    return {"amps": float(env("BAM_PICK_WRIST_CURRENT_A", 2.0)), "wrist_rate_deg_s": env("BAM_PICK_WRIST_RATE_DEG_S"),
            "ff_dynamic": env("BAM_PICK_W1_FF_DYNAMIC", "off"), "ff_legs": env("BAM_PICK_W1_FF_DYNAMIC_LEGS", "all"),
            "away_lag": env("BAM_PICK_W1_FF_AWAY_LAG", "off"), "seam_ramp": env("BAM_PICK_W1_SEAM_RAMP", "off")}


def moves_of(cmd: np.ndarray) -> list[tuple[int, int]]:
    """(first moving row, last moving row) of every excursion of the command between rests."""

    still = np.r_[False, np.abs(np.diff(cmd)) < REST_RAD]
    out, k, n = [], 1, len(cmd)
    while k < n:
        if still[k]:
            k += 1
            continue
        start = k
        quiet = 0
        while k < n and quiet < REST_TICKS:
            quiet = quiet + 1 if still[k] else 0
            k += 1
        end = k - quiet
        if start >= REST_TICKS and np.all(still[start - REST_TICKS:start]):
            out.append((start, end))
    return out


def legs_of(folder: Path) -> list[dict]:
    sid = folder.name.split("_")[-1]
    env = session_env(folder.with_suffix(".log"))
    w = np.load(folder / "wrist_timeline.npz", allow_pickle=True)
    col = {str(c): i for i, c in enumerate(w["columns"])}
    ecol = {str(c): i for i, c in enumerate(w["exchange_columns"])}
    trace, ex = w["trace"], w["exchange"]
    t = trace[:, 0]
    q, cmd = trace[:, col["W1_board_rad"]], trace[:, col["W1_cmd_board_rad"]]
    tripped = np.nan_to_num(ex[:, ecol["guard_tripped"]])
    step = ex[:, ecol["W1_guard_error_step_rad"]]
    mode = trace[:, col["W1_mode"]]
    out = []
    for start, end in moves_of(np.nan_to_num(cmd)):
        lo, hi = start - PRE, min(len(t) - 1, end + POST)
        window = np.arange(lo, hi + 1)
        trip_row, trip_step, kind = None, None, None
        for k in window[1:]:
            if tripped[k] > tripped[k - 1]:
                if np.isfinite(step[k]) and abs(step[k]) >= 0.95 * STEP_LINE_RAD:
                    trip_row, trip_step = int(k), float(step[k])
                    jump = max(abs(cmd[j] - cmd[j - 1]) / max(t[j] - t[j - 1], 1e-3) for j in (k - 2, k - 1, k))
                    kind = "command jump" if math.degrees(jump) > COMMAND_JUMP_DEG_S else "lurch"
                else:
                    trip_row, kind = int(k), "other trip"
                break
        if trip_row is not None:
            window = window[window <= trip_row + 2]
        if len(window) < PRE + 5 or not np.all(np.isfinite(q[window])) or not np.all(np.isfinite(cmd[window])):
            continue
        swing = float(np.degrees(np.ptp(cmd[window])))
        if swing < MIN_SWING_DEG and trip_row is None:
            continue
        rows_t = t[window]
        in_move = (window >= start) & (window <= end)
        v_cmd = np.abs(np.diff(cmd[window])) / np.maximum(np.diff(rows_t), 1e-3)
        ff = trace[window, col["W1_ff_nm"]]
        out.append({
            "id": f"{sid}@{int(start)}", "session": sid, **env, "start_row": PRE, "end_row": int(min(end, window[-1]) - lo),
            "trip": kind, "trip_row": None if trip_row is None else int(trip_row - lo), "trip_step_deg": None if trip_step is None else math.degrees(trip_step),
            "peak_cmd_deg_s": float(np.degrees(np.max(v_cmd[in_move[1:]]))) if in_move[1:].any() else 0.0, "swing_deg": swing,
            "ff_rise_nm": float(np.max(np.abs(ff[in_move] - ff[0]))) if in_move.any() else 0.0,
            "position_mode": bool(np.all(mode[window] == mode[window][0])),
            "t": rows_t.tolist(), "q": q[window].tolist(), "cmd": cmd[window].tolist(),
            "vel": ex[window, ecol["W1_sent_vel_rad_s"]].tolist(), "ff": ff.tolist(),
            "torque": trace[window, col["W1_torque_nm"]].tolist(), "i_q": trace[window, col["W1_i_q_a"]].tolist(),
            "kp_scale": trace[window, col["W1_kp_scale"]].tolist(), "tilt": trace[window, col["tilt_rad"]].tolist(),
        })
    return out


def split(sessions: list[str]) -> dict[str, str]:
    order = sorted(set(sessions))
    pick = np.random.default_rng(SPLIT_SEED).permutation(len(order))
    held = {order[i] for i in pick[: len(order) // 2]}
    return {s: ("HELD_OUT" if s in held else "FIT") for s in order}


def load() -> list[dict]:
    return json.loads(LEGS.read_text())["legs"]


def main() -> None:
    legs = []
    for folder in sorted(glob.glob(os.path.join(RUNS, SESSIONS))):
        folder = Path(folder)
        if folder.is_dir() and (folder / "wrist_timeline.npz").exists():
            legs.extend(legs_of(folder))
    halves = split([leg["session"] for leg in legs])
    for leg in legs:
        leg["half"] = halves[leg["session"]]
    OUT.mkdir(parents=True, exist_ok=True)
    LEGS.write_text(json.dumps({"source": f"{RUNS}/{SESSIONS}", "split_seed": SPLIT_SEED, "legs": legs}))
    for amps in sorted({leg["amps"] for leg in legs}):
        mine = [leg for leg in legs if leg["amps"] == amps]
        print(f"{amps:g} A: {len(mine)} W1 moves, {sum(leg['trip'] == 'lurch' for leg in mine)} lurch trips, "
              f"{sum(leg['trip'] == 'command jump' for leg in mine)} command jumps, {sum(leg['trip'] == 'other trip' for leg in mine)} other trips")
    print("wrote", LEGS, len(legs), "moves;", sum(leg["half"] == "FIT" for leg in legs), "FIT")


if __name__ == "__main__":
    main()
