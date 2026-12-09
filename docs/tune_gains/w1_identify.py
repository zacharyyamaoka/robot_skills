#!/usr/bin/env python3
"""W1's friction and real load timing, IDENTIFIED from the real moves' FIT half (w1_legs.py), checked on the HELD_OUT half - then the
oracle: does W1's twin (w1_twin.py) reproduce the real lurch trips on HELD_OUT, and under which hypothesis. Sim / offline only.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/w1_identify.py

1. Friction (FIT): kinetic friction = the board's torque minus the static hold on steady ticks (board 2-80 deg/s, its speed changing
   < 3 deg/s a tick, the box's load term under 0.5 m/s^2, inside the move, no trip), fitted to f(v) = Fc + (Fs - Fc) exp(-(v/vs)^2)
   + b v (Stribeck when the data carries it); breakaway from every start from rest (lower bound: the largest |torque - hold| while the
   board is still under a moving command; upper: the same on its first moved tick). Held-out: the same bins against the fit.
2. Load timing (FIT): the twin replays every FIT move whose feed-forward carries the load term (|ff - rest| >= 0.2 N.m) with the
   identified friction under each load model (w1_twin.LoadModel: delay, gain, optional 2nd-order response) and scores the RMS of its
   tracking error against the real board's, rows up to the trip. The best is the model of record. The stiction-only hypothesis is
   delay 0 / gain 1 / no response (the feed-forward exactly right).
3. Oracle (HELD_OUT, run once): per model, twin trips vs real trips (lurch class), and the step sizes.
Writes w1_identified.json (the model of record; part of the twin) and OUT/identify.json (everything, for the report).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import w1_legs  # noqa: E402
import w1_twin as tw  # noqa: E402

RESULT = tw.OUT / "identify.json"
FF_RISE_NM = 0.2
WORKERS = int(os.environ.get("PIDTUNA_WORKERS", "8"))
STIBECK_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
STICTION_ONLY = tw.LoadModel()
DELAYS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
GAINS = (0.8, 1.0, 1.2)
RESPONSES = (None, (20.0, 0.2), (20.0, 0.5), (30.0, 0.3), (15.0, 0.5))


def moves(half: str | None = None) -> list[tw.Move]:
    out = []
    for leg in w1_legs.load():
        if leg["trip"] in ("command jump", "other trip") or not leg["position_mode"]:
            continue
        if half and leg["half"] != half:
            continue
        out.append(tw.prepare(leg))
    return out


# ---------------------------------------------------------------------------------------------------------------- 1. friction


def friction_samples(ms: list[tw.Move]) -> tuple[np.ndarray, np.ndarray]:
    speeds, forces = [], []
    for m in ms:
        lo, hi = m.extra["start_row"] + 2, (m.trip_row - 2) if m.trip_row is not None else m.extra["end_row"] - 2
        if hi - lo < 3:
            continue
        v = np.r_[0.0, np.diff(m.q) / np.diff(m.t)]
        dv = np.abs(np.r_[0.0, np.diff(v)])
        for k in range(lo, hi):
            speed = abs(math.degrees(v[k]))
            if 2.0 <= speed <= 80.0 and math.degrees(dv[k]) < 3.0 and abs(m.a_box[k]) < 0.5 and abs(m.vel[k]) > 1e-3 and np.sign(m.vel[k]) == np.sign(v[k]):
                speeds.append(abs(v[k]))
                forces.append(float(np.sign(v[k]) * (m.torque[k] - m.hold[k])))
    return np.asarray(speeds), np.asarray(forces)


def fit_friction(speed: np.ndarray, force: np.ndarray) -> dict:
    best = None
    for vs in STIBECK_GRID:
        basis = np.c_[np.ones_like(speed), np.exp(-(speed / vs) ** 2), speed]
        coef, *_ = np.linalg.lstsq(basis, force, rcond=None)
        rms = float(np.sqrt(np.mean((basis @ coef - force) ** 2)))
        if best is None or rms < best["rms_nm"]:
            best = {"coulomb_nm": float(coef[0]), "stribeck_excess_nm": float(coef[1]), "viscous_nm_s_rad": float(coef[2]), "stribeck_rad_s": vs, "rms_nm": rms}
    basis = np.c_[np.ones_like(speed), speed]
    coef, *_ = np.linalg.lstsq(basis, force, rcond=None)
    best["no_stribeck"] = {"coulomb_nm": float(coef[0]), "viscous_nm_s_rad": float(coef[1]), "rms_nm": float(np.sqrt(np.mean((basis @ coef - force) ** 2)))}
    return best


def binned(speed: np.ndarray, force: np.ndarray, edges=(0.035, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.4)) -> list[dict]:
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pick = (speed >= lo) & (speed < hi)
        if pick.sum() >= 5:
            out.append({"speed_rad_s": float(np.median(speed[pick])), "median_nm": float(np.median(force[pick])), "p25_nm": float(np.percentile(force[pick], 25)),
                        "p75_nm": float(np.percentile(force[pick], 75)), "n": int(pick.sum())})
    return out


def breakaways(ms: list[tw.Move]) -> list[dict]:
    """Each start from rest: the board still (< 0.02 deg a tick) while its command has left; bounds on the breakaway it met."""

    out = []
    for m in ms:
        k0 = m.extra["start_row"]
        still = np.abs(np.r_[0.0, np.diff(m.q)]) < math.radians(0.02)
        k = k0
        lows = []
        while k < len(m.q) - 1 and still[k]:
            lows.append(abs(m.torque[k] - m.hold[k]))
            k += 1
        if k >= len(m.q) - 1:
            continue
        out.append({"id": m.id, "stuck_ticks": k - k0, "lower_nm": max(lows) if lows else None, "upper_nm": float(abs(m.torque[k] - m.hold[k]))})
    return out


def breakaway_estimate(rows: list[dict]) -> dict:
    mids = [0.5 * (r["lower_nm"] + r["upper_nm"]) for r in rows if r["lower_nm"] is not None]
    uppers = [r["upper_nm"] for r in rows]
    return {"starts": len(rows), "stuck_starts": len(mids), "midpoint_p10_p50_p90_nm": np.percentile(mids, [10, 50, 90]).tolist() if mids else None,
            "upper_p50_nm": float(np.median(uppers)) if uppers else None}


# ---------------------------------------------------------------------------------------------------------------- 2. load timing


def _score_job(job) -> dict:
    move, model, friction = job
    load = tw.needed(move, model)
    r = tw.replay(move, ff=move.ff, load=load, friction=friction)
    end = (move.trip_row if move.trip_row is not None else move.extra["end_row"] + 5) + 1
    n = min(end, len(r.error_deg))
    real = np.degrees(move.q[:n] - move.cmd[:n])
    return {"id": move.id, "trip_real": move.trip == "lurch", "trip_twin": r.trip_row is not None, "twin_trip_row": r.trip_row,
            "real_trip_row": move.trip_row, "sq": float(np.sum((r.error_deg[:n] - real) ** 2)), "n": n, "twin_max_step": r.max_step_deg,
            "twin_max_error": r.max_error_deg, "real_step": move.extra.get("real_step"), "amps": move.amps}


def evaluate(ms: list[tw.Move], models: list[tw.LoadModel], friction: tw.Friction) -> dict[str, dict]:
    jobs = [(m, model, friction) for model in models for m in ms]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(_score_job, jobs, chunksize=16))
    out = {}
    for i, model in enumerate(models):
        mine = rows[i * len(ms):(i + 1) * len(ms)]
        tp = sum(r["trip_real"] and r["trip_twin"] for r in mine)
        fn = sum(r["trip_real"] and not r["trip_twin"] for r in mine)
        fp = sum(not r["trip_real"] and r["trip_twin"] for r in mine)
        tn = sum(not r["trip_real"] and not r["trip_twin"] for r in mine)
        out[model.label()] = {"model": {"delay_ticks": model.delay_ticks, "gain": model.gain, "wn_rad_s": model.wn_rad_s, "zeta": model.zeta},
                              "rms_deg": float(math.sqrt(sum(r["sq"] for r in mine) / max(sum(r["n"] for r in mine), 1))),
                              "rms_trips_deg": float(math.sqrt(sum(r["sq"] for r in mine if r["trip_real"]) / max(sum(r["n"] for r in mine if r["trip_real"]), 1))),
                              "tp": tp, "fn": fn, "fp": fp, "tn": tn, "rows": mine}
    return out


def with_real_steps(ms: list[tw.Move]) -> list[tw.Move]:
    for m in ms:
        if m.trip_row is not None:
            e = np.degrees(m.q - m.cmd)
            m.extra["real_step"] = float(e[m.trip_row] - e[m.trip_row - 1])
    return ms


def main() -> None:
    fit_all, held_all = moves("FIT"), moves("HELD_OUT")
    # 1. friction
    speed, force = friction_samples(fit_all)
    friction_fit = fit_friction(speed, force)
    hs, hf = friction_samples(held_all)
    starts_fit, starts_held = breakaways(fit_all), breakaways(held_all)
    breakaway = breakaway_estimate(starts_fit)
    static = max(friction_fit["coulomb_nm"] + max(friction_fit["stribeck_excess_nm"], 0.0), breakaway["midpoint_p10_p50_p90_nm"][1] if breakaway["midpoint_p10_p50_p90_nm"] else 0.0)
    friction = tw.Friction(coulomb_nm=max(friction_fit["coulomb_nm"], 0.0), static_nm=static, stribeck_rad_s=friction_fit["stribeck_rad_s"],
                           viscous_nm_s_rad=max(friction_fit["viscous_nm_s_rad"], 0.0))
    predicted_held = friction_fit["coulomb_nm"] + friction_fit["stribeck_excess_nm"] * np.exp(-(hs / friction_fit["stribeck_rad_s"]) ** 2) + friction_fit["viscous_nm_s_rad"] * hs
    print("friction FIT", json.dumps(friction_fit), "breakaway", json.dumps(breakaway), "-> twin", friction, flush=True)
    # 2. load timing on FIT (moves with the load term)
    fit = with_real_steps([m for m in fit_all if np.max(np.abs(m.ff - m.ff[0])) >= FF_RISE_NM])
    held = with_real_steps([m for m in held_all if np.max(np.abs(m.ff - m.ff[0])) >= FF_RISE_NM])
    models = [tw.LoadModel(d, g, *(r or (None, 1.0))) for r in RESPONSES for d in DELAYS for g in GAINS]
    scores = evaluate(fit, models, friction)
    ranked = sorted(scores.items(), key=lambda item: item[1]["rms_deg"])
    best_label, best = ranked[0]
    print("FIT load models (top 8 by RMS):", flush=True)
    for label, s in ranked[:8]:
        print(f"  {label:48s} rms {s['rms_deg']:.3f} deg (trips {s['rms_trips_deg']:.3f})  TP {s['tp']} FN {s['fn']} FP {s['fp']} TN {s['tn']}")
    stiction = scores[STICTION_ONLY.label()]
    print(f"  stiction only: rms {stiction['rms_deg']:.3f}  TP {stiction['tp']} FN {stiction['fn']} FP {stiction['fp']}")
    record = tw.LoadModel(**best["model"])
    # 3. oracle on HELD_OUT, once: stiction only, the model of record, and the model of record with a frictionless joint
    oracle = evaluate(held, [STICTION_ONLY, record], friction)
    oracle_no_friction = evaluate(held, [record], tw.Friction(0.0, 0.0, 0.2, 0.0))
    for label, s in [*oracle.items(), *(("frictionless " + k, v) for k, v in oracle_no_friction.items())]:
        print(f"HELD_OUT {label:58s} rms {s['rms_deg']:.3f}  TP {s['tp']} FN {s['fn']} FP {s['fp']} TN {s['tn']}")
    tw.IDENTIFIED.write_text(json.dumps({
        "why": "W1 twin's friction and load timing, identified by docs/tune_gains/w1_identify.py on the FIT half of the 2026-12-08 real moves "
               "(w1_legs.py, split seed 20261208); judged once on HELD_OUT",
        "friction": {"coulomb_nm": friction.coulomb_nm, "static_nm": friction.static_nm, "stribeck_rad_s": friction.stribeck_rad_s,
                     "viscous_nm_s_rad": friction.viscous_nm_s_rad},
        "load": best["model"], "load_label": best_label}, indent=1) + "\n")
    RESULT.write_text(json.dumps({
        "friction_fit": friction_fit, "friction_twin": friction.__dict__, "breakaway_fit": breakaway, "breakaway_held": breakaway_estimate(starts_held),
        "friction_bins_fit": binned(speed, force), "friction_bins_held": binned(hs, hf),
        "friction_held_rms_nm": float(np.sqrt(np.mean((predicted_held - hf) ** 2))) if len(hf) else None, "friction_samples": {"fit": len(speed), "held": len(hs)},
        "fit_moves": len(fit), "held_moves": len(held), "fit_scores": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in scores.items()},
        "record": best_label, "oracle": oracle, "oracle_frictionless": oracle_no_friction}, default=float))
    print("wrote", tw.IDENTIFIED, RESULT)


if __name__ == "__main__":
    main()
