#!/usr/bin/env python3
"""Can real deployment logs improve PD gains while the robot's model stays FIXED? Offline, from recorded logs only.

Zach's rule (2026-12-02): the model (kinematics, inertia, friction, feed-forward) is calibrated and held; a tuner may change only kp / kd.
This script tests whether that is safe on real data, with a natural A/B: the same tapes played on the same joint at two gain levels.

    python3 /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/real_logs_check.py --workers 6   # everything (~40-80 min on a loaded host)
    python3 /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/real_logs_check.py --quick      # a small subset, to check the plumbing

Case 1 (CAN 11 pendulum, One Dof Test Rack):
  A = board kp 400 / kd 8 / ilimit 0.5, B = board kp 800 / kd 12 / ilimit 1.0 (flashed 2026-11-30T09:22:59Z), the runner's per-command
  kp_scale / kd_scale 2.0 on both, ki 16000 on both (integral only at holds: ilimit_scale 0 moving, 1 holding, as the runner sent it).
  1a. predict tracking at B from the logs at A ONLY: each A run's own command stream (targets, the commanded feed-forward, the integral
      scale per row) replayed through the twin of record with the board's PID at B. No refit: twin can11-r18a (adopted 2026-11-18, before
      every log used here) and its board terms. Compare with the real B logs of the same tapes (+-20 % on joint RMS, the twin gate).
  1b. the deployed-stage search on the latest logs (2026-12-02 held-out suite, 35 files at B): a trust region of (wn, zeta) around the
      deployed gains on the LOGGED tapes, model fixed, pidtuna's Objective gates; propose, or stay - naming the gate that binds, with numbers
      (``gate_audit``: which gate rejects which candidate, and the best candidate with each gate lifted alone).
  1c. comparison only, NOT allowed as the model: what pidtuna.identify re-identifies from the same logs (pidtuna.finetune's step 2).
Case 2 (bam_fb arm J2 / C1): whether the same A/B can be run from the pick logs; real-only numbers and the reasons it cannot.

The twin runs inside the pinned rack runner tree's venv (bam_rack_twin + MuJoCo); this script re-executes itself there when the current
interpreter lacks them. Nothing here opens a device: BAM_LANE_NO_DEVICES=1 is set, and only recorded files are read.

Outputs: /home/bam/bam_ws/src/core/robot_skills/reports/media/tune-gains-real-2026-12-02/ (results.json + PNGs; reports/media is
gitignored) and docs/tune_gains/results-2026-12-02.json beside this file (the key numbers, committed). Twin replays are cached (--cache).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

RUNNER_TREE = Path("/archive/datasets/bam_rig/rack_2026-11-30/runner_tree_bcfa5afe0")  # deployment config.hardware.Runner.tree
RUNNER_PY = RUNNER_TREE / "src/dev/bam_rack_twin/.venv/bin/python"


def _reexec_if_needed() -> None:
    """Re-run this file under the runner tree's venv when numpy / matplotlib / bam_rack_twin / mujoco are not importable here."""

    needed = ("numpy", "matplotlib", "bam_rack_twin", "mujoco")
    if all(importlib.util.find_spec(name) is not None for name in needed):
        return
    if os.environ.get("TUNE_GAINS_REEXEC") or not RUNNER_PY.exists():
        missing = [name for name in needed if importlib.util.find_spec(name) is None]
        raise SystemExit(f"missing {missing} and no runner venv at {RUNNER_PY}")
    # WHY no bytecode: the venv's sources are the rack runner's pinned tree; a replay must not write into it
    env = {**os.environ, "TUNE_GAINS_REEXEC": "1", "BAM_LANE_NO_DEVICES": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("VIRTUAL_ENV", None)
    os.execve(str(RUNNER_PY), [str(RUNNER_PY), str(Path(__file__).resolve()), *sys.argv[1:]], env)


if __name__ == "__main__":
    _reexec_if_needed()

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections.abc import Iterable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

os.environ.setdefault("BAM_LANE_NO_DEVICES", "1")  # WHY: belt and braces - nothing in this file may ever open a device
PIDTUNA_SRC = Path("/home/bam/pidtuna/src")
if str(PIDTUNA_SRC) not in sys.path:
    sys.path.insert(0, str(PIDTUNA_SRC))

DEG = 180.0 / math.pi
TAU = 2.0 * math.pi
HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "reports" / "media" / "tune-gains-real-2026-12-02"  # the real path (the /home/bam/robot_skills symlink is a convenience)
KEY_RESULTS = HERE / "results-2026-12-02.json"  # the key numbers, committed (reports/media is gitignored)
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "robot_skills_tune_gains_real_logs"
CODE_VERSION = "2026-12-02.1"  # bump when the twin job changes what it computes (the cache key carries it)

# ------------------------------------------------------------------------------------------------------------- the recorded logs
# The G3 ladder (arm_motion_bench workspace v2 tours, dev 40 tasks / holdout 12 tasks, at 0.1-1.0 of max speed): the SAME plans at A on
# 2026-11-30 00:11Z+ (sessions *_1129) and at B from 08:54Z (sessions *_hgi1_1130, the TTA ladder v2 that won the flash).
LADDER = Path("/archive/datasets/bam_rig/rack_2026-11-29/tta_can11_workspace/real")
# The speed sweep's anchor rung (0 -> -180 -> 0 deg at 0.8 s/leg, 422 deg/s peak): the same samples at A (2026-11-29) and B (2026-11-30).
SWEEP_A = Path("/archive/datasets/bam_rig/rack_2026-11-29/can11_speed_sweep/real/can11_speed_sweep_1129/runs/s13_can11_samples.npz")
SWEEP_B = Path("/archive/datasets/bam_rig/rack_2026-11-30/can11_speed_sweep_v2/real/can11_speed_sweep_v2_1130/runs/s01_can11_samples.npz")
# The latest logs at B: the frozen held-out suite (35 files) played 2026-12-02 20:22-20:56Z.
LATEST = Path("/archive/datasets/bam_rig/rack_2026-12-02/can11_heldout_1202")
TWIN = "can11-r18a"  # the twin of record the deployment predicts with (builder can11_speed_sweep_1130.TWIN), adopted 2026-11-18T03:57Z
TWIN_DOC = Path("/archive/datasets/bam_rig/onedof_2026-11-15/sim/twins/can11/can11-r18a.json")
BOARD_CFG_B = Path("/archive/datasets/bam_rig/rack_2026-11-30/tta_can11_v2/board_config/can11-20261130T092259Z-write.json")
CAP_NM = 12.6  # the runner's CAN 11 cap (every plan's cap_nm)
TWIN_BAND = 0.20  # Zach's twin gate: joint RMS within +-20 %

# The arm (Case 2)
ARM_ROOT = Path("/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real")
ARM_A = ARM_ROOT / "pick_loop_full_arm_repick_real_171631"  # J2 / C1 at the record's gains x1.4 on every leg
ARM_B = ARM_ROOT / "pick_loop_full_arm_repick_real_175245"  # + fast legs x2.0 kp / x1.5 kd per command (plan fast_leg.moving_gains)


# ------------------------------------------------------------------------------------------------------------------- loaders
def read_board_config(path: str | Path) -> dict[str, float]:
    """A moteus_tool --dump-config file (``key value`` lines) as {key: float}; non-numeric values are skipped."""

    out: dict[str, float] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def _session_cfg(npz: Path) -> Path | None:
    for folder in (npz.parent.parent, npz.parent):  # <session>/runs/<run>.npz -> <session>/board_configs/can11.cfg
        candidate = folder / "board_configs" / "can11.cfg"
        if candidate.is_file():
            return candidate
    return None


def load_pendulum_logs(npz_paths: Iterable[str | Path], *, group: str = "", level: str = "") -> list[dict[str, Any]]:
    """CAN 11 runner logs as plain arrays (output frame, SI; angles rad, board zero). One dict per run:

    t (s from the first row, prelude included), q_ref / qd_ref (the commanded target), q / qd / tau (the board's reply: position, velocity,
    torque register), ff (the whole commanded feed-forward torque, N.m: the logged gravity + inertia model column + the runner's Coulomb
    tanh and viscous terms on qd_ref, exactly what the board was sent), ilimit_scale (per row, as sent), prelude_s, origin_rad (the hanging
    bottom the tape is written about), gains (the board's flashed kp / kd / ki / ilimit from the session's config dump, the per-command
    kp_scale / kd_scale, and the effective SI gains kp_si = kp kp_scale / 2 pi, kd_si = kd kd_scale / 2 pi), reason, source (the npz)."""

    logs = []
    for path in map(Path, npz_paths):
        meta = json.loads(path.with_suffix(".json").read_text())
        args = meta.get("args") or {}
        with np.load(path) as archive:
            arrays = {name: np.asarray(archive[name], float) for name in archive.files if archive[name].dtype.kind in "fiub"}
        qd_ref = arrays["qd_target"]
        coulomb = float(args.get("ff_coulomb_nm") or 0.0)
        band = float(args.get("ff_band_rad_s") or 0.05)
        viscous = float(args.get("ff_viscous_nm_per_rad_s") or 0.0)
        ff = (np.nan_to_num(arrays.get("ff_model_nm", np.zeros_like(qd_ref))) + np.nan_to_num(arrays.get("ff_cog_nm", np.zeros_like(qd_ref)))
              + (coulomb * np.tanh(qd_ref / band) if coulomb else 0.0) + viscous * qd_ref)
        cfg_path = _session_cfg(path)
        cfg = read_board_config(cfg_path) if cfg_path else {}
        kp, kd = cfg.get("servo.pid_position.kp", math.nan), cfg.get("servo.pid_position.kd", math.nan)
        kp_scale, kd_scale = float(args.get("kp_scale_cmd", 1.0) or 1.0), float(args.get("kd_scale_cmd", 1.0) or 1.0)
        gains = {"kp": kp, "kd": kd, "ki": cfg.get("servo.pid_position.ki", math.nan), "ilimit": cfg.get("servo.pid_position.ilimit", math.nan),
                 "kp_scale": kp_scale, "kd_scale": kd_scale, "kp_si": kp * kp_scale / TAU, "kd_si": kd * kd_scale / TAU,
                 "ilimit_scale_moving": float(args.get("ilimit_scale_cmd", 0.0) or 0.0), "ilimit_scale_hold": args.get("ilimit_scale_hold"),
                 "max_current_A": cfg.get("servo.max_current_A", math.nan), "max_power_W": cfg.get("servo.max_power_W", math.nan),
                 "source": str(cfg_path) if cfg_path else None}
        logs.append({
            "t": arrays["t"] - arrays["t"][0], "q_ref": arrays["q_target"], "qd_ref": qd_ref, "q": arrays["q"], "qd": arrays["qd"],
            "tau": arrays["tau"], "ff": ff, "ilimit_scale": np.nan_to_num(arrays.get("ilimit_scale_cmd", np.zeros_like(qd_ref))),
            "prelude_s": float(meta.get("prelude_s") or 0.0), "origin_rad": float(args.get("origin_rad", 0.0) or 0.0), "gains": gains,
            "reason": str(meta.get("reason", "complete")), "cap_nm": float(args.get("cap_nm", CAP_NM) or CAP_NM), "source": str(path),
            "group": group, "level": level, "label": f"{group} {level} {path.parent.parent.name}/{path.name}".strip(),
        })
    return logs


ARM_RECORD_GAINS = {"J2": (144.0, 8.0), "C1": (200.0, 4.0)}  # bam_rack_twin records (summary.json gains.record_gains), board units


def _commanded_motion_s(t: np.ndarray, q_ref: np.ndarray) -> float:
    """Seconds between the first and the last row whose commanded position moves (a leg's motion without its settle)."""

    if t.size < 2:
        return 0.0
    moving = np.nonzero(np.any(np.abs(np.diff(q_ref, axis=0)) > 1e-7, axis=1))[0]
    return float(t[moving[-1] + 1] - t[moving[0]]) if moving.size else 0.0


FAST_LEG_MATCH_S = 0.04  # a timeline move is a plan fast leg when its commanded motion lasts that leg's seconds to +-2 host ticks (50 Hz)
# WHY 2 ticks, not 4: at 4 the 0.43 s drop turn (never fast) matched the 0.36 s lift


def load_arm_logs(run_dirs: Iterable[str | Path]) -> list[dict[str, Any]]:
    """bam_fb pick runs as plain arrays, one dict per timeline move (segment) per run.

    timeline.npz: per move ``m<index>_<name>`` columns [t, J2 q, C1 q, J1 q] measured (repick.write_tick_records' docstring; board frame,
    rad, 50 Hz host ticks), timeline_command.npz: [t, J2 q_cmd, C1 q_cmd] on the same ticks (sppm_record.write_command_records).
    ``ff`` and ``qd_ref`` are None: the runner holds each leg's feed-forward and board torque in memory (the timeline entries'
    "feedforward" / "board_torque") but neither writer saves them. board_timeline.npz (J2 / C1 torque, i_q, mode at ~30 Hz on the board
    exchange's own clock) is returned per run as ``board``, not cut per move.
    gains: the record's J2 / C1 kp / kd (board units) times the session's per-command scales (summary.json gains.scales); a fast leg's
    command additionally carries the plan's ``moving_gains`` (kp, kd multipliers) - ``fast_leg_gains`` is that multiplier when THIS move
    is a fast leg, else None. Which move was a fast leg is not logged by name (run 175245's 0.34 s lift is named "grasp-lift_(slow)"), so
    it is matched by timing: the move's commanded motion lasts one of the plans' fast-leg ``seconds`` (``FAST_LEG_MATCH_S``)."""

    out = []
    for folder in map(Path, run_dirs):
        summary = json.loads((folder / "summary.json").read_text())
        scales = (summary.get("gains") or {}).get("scales") or {}
        record = (summary.get("gains") or {}).get("record_gains") or {k: list(v) for k, v in ARM_RECORD_GAINS.items()}
        fast_legs = []
        for plan in sorted((folder / "plans").glob("c*.json")):
            moves = (json.loads(plan.read_text()).get("plan_summary") or {}).get("moves") or {}
            for key, move in moves.items():
                leg = (move or {}).get("fast_leg") if isinstance(move, dict) else None
                if leg and leg.get("fast") and leg.get("moving_gains"):
                    fast_legs.append({"plan": plan.name, "move": key, "leg": leg.get("key"), "seconds": float(leg["seconds"]),
                                      "moving_gains": tuple(float(v) for v in leg["moving_gains"])})
        measured, command = np.load(folder / "timeline.npz"), np.load(folder / "timeline_command.npz")
        board = np.load(folder / "board_timeline.npz", allow_pickle=True)
        board_trace = {str(name): board["trace"][:, i] for i, name in enumerate(board["columns"])}
        gains = {joint: {"kp": record[joint][0] * scales.get(joint, [1, 1])[0], "kd": record[joint][1] * scales.get(joint, [1, 1])[1]}
                 for joint in ("J2", "C1")}
        for key in measured.files:
            m, c = measured[key], command[key]
            motion_s = _commanded_motion_s(c[:, 0], c[:, 1:3])
            matches = [leg for leg in fast_legs if motion_s > 0 and abs(leg["seconds"] - motion_s) <= FAST_LEG_MATCH_S]
            match = min(matches, key=lambda leg: abs(leg["seconds"] - motion_s)) if matches else None
            out.append({"run": folder.name, "move": key, "name": key.split("_", 1)[1], "t": m[:, 0], "q": m[:, 1:3], "j1": m[:, 3],
                        "q_ref": c[:, 1:3], "t_ref": c[:, 0], "qd_ref": None, "ff": None, "gains": gains, "motion_s": motion_s,
                        "fast_leg_gains": match["moving_gains"] if match else None, "fast_leg": match,
                        "fast_leg_matches": sorted({f"{leg['plan']}:{leg['leg']} {leg['seconds']:g} s" for leg in matches}), "board": board_trace,
                        "source": str(folder)})
    return out


# ---------------------------------------------------------------------------------------------------------- the twin (runner venv)
def twin_spec(npz: str | Path, *, board: Mapping[str, float] | None = None, power_npz: str | Path | None = None, tag: str = "",
              twin: str = TWIN) -> dict[str, Any]:
    """One twin replay: ``npz``'s own command stream through ``twin`` (default the twin of record, TWIN), with the board's position-loop
    config overridden by ``board`` (kp, kd, ki, ilimit in board units; max_current_A) and the board's power settings read from
    ``power_npz``'s session dump (default its own)."""

    return {"npz": str(npz), "board": dict(board or {}), "power_npz": str(power_npz) if power_npz else None, "twin": twin, "tag": tag}


def _spec_key(spec: Mapping[str, Any]) -> str:
    body = json.dumps({k: v for k, v in spec.items() if k != "tag"}, sort_keys=True) + CODE_VERSION
    return hashlib.sha1(body.encode()).hexdigest()[:20]


def _twin_job(job: tuple[dict[str, Any], str]) -> str:
    """Runs in a worker: pendulum_twin.replay_setup + replay, with the board config overridden BEFORE the drive and PID are drawn from it.

    WHY a copy of replay_setup's steps and not pendulum_twin.replay: replay draws the PID and the drive from the board AS IT WAS at the run
    (Station.at its start); a prediction at other gains needs the same run with another board. Every other step is replay_setup's, in its
    order (``check_parity`` proves bit equality with pendulum_twin.replay when nothing is overridden)."""

    spec, out_path = job
    os.environ["BAM_LANE_NO_DEVICES"] = "1"
    from bam_rack_twin import pendulum_twin as pt
    from bam_rack_twin.evidence import coulomb_feedforward_output_nm, load_run, logged_feedforward_output_nm, to_output_frame

    name = "can11"
    npz = Path(spec["npz"]).resolve()
    record_path = Path(pt.LIVE_RECORD_PATH)
    twin = pt.resolve_twin(name, spec["twin"])
    real = load_run(npz.parent, npz)
    station = pt.record_station(name, record_path=record_path)
    run = to_output_frame(real, station)
    if spec["board"]:
        run = dataclasses.replace(run, station=dataclasses.replace(run.station, board_pid={**run.station.board_pid, **spec["board"]}))
    position = run.controlled & np.isfinite(run.voltage) & (run.voltage > 0)
    bus_v = float(np.median(run.voltage[position])) if position.any() else pt.BUS_V
    rest, _, since = pt.today_rest(name, pt._facts_of(pt.load_facts(), name))
    rest = rest if since is not None and real.started_utc >= since else None
    power_npz = Path(spec["power_npz"]).resolve() if spec.get("power_npz") else npz
    with np.load(power_npz) as archive:
        power_at = float(archive["wall"][0])
    label, parameters = pt.twin_parameters(name, twin, bus_v=bus_v, item=None, record_path=record_path,
                                           trajectory_limits=str((real.meta.get("args") or {}).get("trajectory_limits", "board")), rest_rad=rest,
                                           board=run.station, power_config=pt.board_power_config(name, power_npz, at_s=power_at))
    block = (twin.get("overrides") or {}).get("offset_ripple") if isinstance(twin, Mapping) else None
    if block is not None:
        parameters, source = pt.with_offset_ripple(parameters, block, npz, station.can_id, version=str(twin.get("version")))
        label = f"{label}, its k = 5 ripple from the run's offset reading ({source})"
    played = pt.as_sent(run)
    feedforward = (coulomb_feedforward_output_nm(real.semantics, played.station, played.qd_target)
                   + logged_feedforward_output_nm(played.run.arrays, played.station, rows=played.t.size))
    joint = pt.joint_twin(run.station, parameters, scene_dir=os.environ.get("TUNE_GAINS_SCENES"))
    began = time.perf_counter()
    replayed = joint.replay(played, 0.0)
    result = pt._result(run, replayed, parameters, feedforward_nm=feedforward, label=label, prelude_s=float(real.meta.get("prelude_s") or 0.0))
    pid = run.station.output_pid()
    meta = {"spec": spec, "label": label, "twin_version": parameters.version, "bus_v": bus_v, "sim_s": time.perf_counter() - began,
            "board_pid": {k: run.station.board_pid.get(k) for k in ("kp", "kd", "ki", "ilimit", "max_current_A")},
            "pid_output_frame": dataclasses.asdict(pid), "kp_scale": real.semantics.kp_scale, "kd_scale": real.semantics.kd_scale,
            "axis_inertia_kg_m2": float(joint.axis_inertia_kg_m2), "armature_kg_m2": float(parameters.armature_kg_m2),
            "damping_nm_s_rad": float(parameters.damping_nm_s_rad or 0.0), "torque_scale": float(parameters.torque_scale or 1.0),
            "gravity_nm": float(parameters.gravity_nm or 0.0), "gravity_bottom_rad": float(parameters.gravity_bottom_rad or 0.0),
            "current_loop_hz": parameters.current_loop_hz, "command_delay_s": parameters.command_delay_s, "encoder_pll_hz": parameters.encoder_pll_hz,
            "power_limit": parameters.power_limit, "current_limit": parameters.current_limit}
    np.savez_compressed(out_path, **{k: np.asarray(v) for k, v in result.items() if k != "offset_ripple_source"},
                        meta=np.asarray(json.dumps(meta, default=str)))
    return out_path


def run_twin_jobs(specs: Sequence[dict[str, Any]], cache: Path, workers: int) -> list[dict[str, Any]]:
    """Every spec through the twin (cached by spec), results in the specs' order: arrays + ``meta``."""

    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TUNE_GAINS_SCENES", str(cache / "scenes"))
    paths = [cache / f"{_spec_key(spec)}.npz" for spec in specs]
    todo = [(spec, str(path)) for spec, path in zip(specs, paths) if not path.is_file()]
    todo = list({path: (spec, path) for spec, path in todo}.values())
    if todo:
        # WHY longest first: the 266 s tours otherwise start last and hold the pool's tail
        todo.sort(key=lambda job: -np.load(job[0]["npz"])["t"].size)
        print(f"twin: {len(todo)} replays ({len(specs) - len(todo)} cached), {workers} workers", flush=True)
        began = time.perf_counter()
        import multiprocessing

        with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
            for index, done in enumerate(pool.map(_twin_job, todo), start=1):
                if index % 10 == 0 or index == len(todo):
                    print(f"  {index}/{len(todo)} ({time.perf_counter() - began:.0f} s)", flush=True)
    results = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            item = {name: np.asarray(archive[name]) for name in archive.files if name != "meta"}
            item["meta"] = json.loads(str(archive["meta"]))
        results.append(item)
    return results


# ---------------------------------------------------------------------------------------------------------------- scoring
def _trace(log: Mapping[str, Any], *, q=None, qd=None, tau=None, kp_si: float | None = None, kd_si: float | None = None, label: str = ""):
    """A pidtuna Trace of ``log``'s tape: the real reply, or (q, qd, tau) from a twin replay of the same command stream."""

    from pidtuna.types import Controller, Gains, Tape, Trace

    tape = Tape(name=log["label"], kind="logged", motion_class=log["group"])
    gains = Gains(kp=log["gains"]["kp_si"] if kp_si is None else kp_si, kd=log["gains"]["kd_si"] if kd_si is None else kd_si)
    return Trace(tape=tape, controller=Controller(gains, label=label), t=np.asarray(log["t"], float),
                 q=np.asarray(log["q"] if q is None else q, float), qd=np.asarray(log["qd"] if qd is None else qd, float),
                 tau_nm=np.asarray(log["tau"] if tau is None else tau, float), q_target=np.asarray(log["q_ref"], float),
                 qd_target=np.asarray(log["qd_ref"], float), tau_ff_nm=np.asarray(log["ff"], float), torque_cap_nm=float(log["cap_nm"]),
                 prelude_s=float(log["prelude_s"]), reason=log["reason"], source=log["source"])


def twin_trace(log: Mapping[str, Any], result: Mapping[str, Any], *, label: str):
    meta = result["meta"]
    pid = meta["pid_output_frame"]
    return _trace(log, q=result["q"], qd=result["qd"], tau=result["tau"], kp_si=pid["kp"] / TAU * meta["kp_scale"],
                  kd_si=pid["kd"] / TAU * meta["kd_scale"], label=label)


def metrics(traces) -> dict[str, Any]:
    """pidtuna's score of the traces, in degrees for people (mrad kept for the cost)."""

    from pidtuna.score import score

    s = score(traces)
    to_deg = DEG / 1000.0
    return {"rms_deg": s.tracking_rms_mrad * to_deg, "stop_p90_deg": s.stop_p90_mrad * to_deg, "stop_max_deg": s.stop_max_mrad * to_deg,
            "max_error_deg": s.max_error_mrad * to_deg, "stops": s.stops, "ringing_mrad": s.ringing_mrad, "chatter_nm": s.chatter_nm,
            "saturation": s.saturation, "crossings": s.crossings, "complete": bool(s.complete), "score": s}


def _public(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "score"}


def within(predicted: float, real: float, band: float = TWIN_BAND) -> bool:
    return bool(math.isfinite(predicted) and math.isfinite(real) and real > 0 and abs(predicted / real - 1.0) <= band)


# -------------------------------------------------------------------------------------------------------- Case 1a: A -> B
def ladder_pairs(quick: bool) -> dict[tuple[str, str], dict[str, list[Path]]]:
    """(split, rung) -> {"A": [npz...], "B": [npz...]}: the same plan at both gain levels."""

    pairs: dict[tuple[str, str], dict[str, list[Path]]] = {}
    for session in sorted(LADDER.glob("amb_pendulum_*_ff_board_i_v2_*")):
        if not session.is_dir():
            continue
        level = "B" if session.name.endswith("_hgi1_1130") else "A" if session.name.endswith("_1129") else None
        if level is None:
            continue
        split, rung = session.name.split("_")[2], session.name.split("_")[3].removeprefix("s")
        pairs.setdefault((split, rung), {"A": [], "B": []})[level] += sorted((session / "runs").glob("s*_can11_samples.npz"))
    if quick:
        pairs = {key: value for key, value in pairs.items() if key in (("holdout", "1"), ("holdout", "0.5"))}
        pairs = {key: {level: value[level][:1] for level in value} for key, value in pairs.items()}
    return pairs


def b_board() -> dict[str, float]:
    """The B board as flashed (config-write receipt's ``after`` values) plus its max current (20 A at both levels of the ladder)."""

    changed = json.loads(BOARD_CFG_B.read_text())["changed"]
    return {"kp": changed["servo.pid_position.kp"]["after"], "kd": changed["servo.pid_position.kd"]["after"],
            "ki": 16000.0, "ilimit": changed["servo.pid_position.ilimit"]["after"], "max_current_A": 20.0}


def case_1a(cache: Path, workers: int, quick: bool) -> dict[str, Any]:
    pairs = ladder_pairs(quick)
    board_b = b_board()
    logs = {key: {level: load_pendulum_logs(paths, group=f"{key[0]} x{key[1]}", level=level) for level, paths in value.items()}
            for key, value in pairs.items()}
    specs, index = [], []
    for key, value in logs.items():
        for log in value["A"]:
            specs += [twin_spec(log["source"], tag="twin@A on A"), twin_spec(log["source"], board=board_b, tag="twin@B on A (prediction)")]
            index += [(key, "A", log, "twin_A"), (key, "A", log, "pred_B")]
        for log in value["B"]:
            specs.append(twin_spec(log["source"], tag="twin@B on B"))
            index.append((key, "B", log, "twin_B_on_B"))
    # the speed sweep's anchor rung: A on 2026-11-29 (72 W power ceiling, 19.4 A) and B on 2026-11-30 (900 W -> 525 W effective, 20 A):
    # the prediction takes B's whole board config, power included, from B's session dump (board config, not B's motion)
    sweep_a, sweep_b = load_pendulum_logs([SWEEP_A], group="sweep 0.8 s/leg", level="A"), load_pendulum_logs([SWEEP_B], group="sweep 0.8 s/leg", level="B")
    sweep_board = {**board_b, "max_current_A": sweep_b[0]["gains"]["max_current_A"]}
    specs += [twin_spec(SWEEP_A, tag="twin@A on A"), twin_spec(SWEEP_A, board=sweep_board, power_npz=SWEEP_B, tag="twin@B on A (prediction)"),
              twin_spec(SWEEP_B, tag="twin@B on B")]
    results = run_twin_jobs(specs, cache, workers)
    sweep_results = results[-3:]
    results = results[:-3]

    by_key: dict[tuple[str, str], dict[str, list]] = {}
    for (key, _, log, kind), result in zip(index, results):
        cell = by_key.setdefault(key, {"real_A": [], "real_B": [], "twin_A": [], "pred_B": [], "twin_B_on_B": [], "pairs": []})
        cell[kind].append(twin_trace(log, result, label=kind))
        if kind == "pred_B":
            cell["pairs"].append((log, result))
    for key, value in logs.items():
        by_key[key]["real_A"] = [_trace(log, label="real A") for log in value["A"]]
        by_key[key]["real_B"] = [_trace(log, label="real B") for log in value["B"]]

    rows = []
    for key in sorted(by_key, key=lambda k: (k[0], float(k[1]))):
        cell = by_key[key]
        m = {name: metrics(cell[name]) for name in ("real_A", "real_B", "twin_A", "pred_B", "twin_B_on_B")}
        scaled = m["real_A"]["rms_deg"] * m["pred_B"]["rms_deg"] / m["twin_A"]["rms_deg"]
        rows.append({
            "tape": f"{key[0]} x{key[1]}", "split": key[0], "rung": float(key[1]),
            "runs_A": [log["source"] for log in logs[key]["A"]], "runs_B": [log["source"] for log in logs[key]["B"]],
            **{f"{name}": _public(value) for name, value in m.items()},
            "pred_over_real_rms": m["pred_B"]["rms_deg"] / m["real_B"]["rms_deg"],
            "pred_rms_within_20pct": within(m["pred_B"]["rms_deg"], m["real_B"]["rms_deg"]),
            "pred_scaled_rms_deg": scaled, "pred_scaled_within_20pct": within(scaled, m["real_B"]["rms_deg"]),
            "pred_over_real_stop_p90": m["pred_B"]["stop_p90_deg"] / m["real_B"]["stop_p90_deg"],
            "pred_stop_p90_within_20pct": within(m["pred_B"]["stop_p90_deg"], m["real_B"]["stop_p90_deg"]),
            "real_change_rms": m["real_B"]["rms_deg"] / m["real_A"]["rms_deg"] - 1.0,
            "predicted_change_rms": m["pred_B"]["rms_deg"] / m["twin_A"]["rms_deg"] - 1.0,
            "no_change_baseline_within_20pct": within(m["real_A"]["rms_deg"], m["real_B"]["rms_deg"]),
            "twin_A_within_20pct": within(m["twin_A"]["rms_deg"], m["real_A"]["rms_deg"]),
            "twin_B_on_B_within_20pct": within(m["twin_B_on_B"]["rms_deg"], m["real_B"]["rms_deg"]),
            "repeat_spread_real_B_rms_deg": [metrics([trace])["rms_deg"] for trace in cell["real_B"]],
        })
    pooled = {name: _public(metrics([trace for cell in by_key.values() for trace in cell[name]]))
              for name in ("real_A", "real_B", "twin_A", "pred_B", "twin_B_on_B")}
    ratios = [row["pred_over_real_rms"] for row in rows]
    stop_ratios = [row["pred_over_real_stop_p90"] for row in rows]

    sa, sb = sweep_a[0], sweep_b[0]
    sweep = {"tape": "speed sweep 0 -> -180 -> 0 deg, 0.8 s/leg", "run_A": sa["source"], "run_B": sb["source"],
             "real_A": _public(metrics([_trace(sa)])), "real_B": _public(metrics([_trace(sb)])),
             "twin_A": _public(metrics([twin_trace(sa, sweep_results[0], label="twin A")])),
             "pred_B": _public(metrics([twin_trace(sa, sweep_results[1], label="pred B")])),
             "twin_B_on_B": _public(metrics([twin_trace(sb, sweep_results[2], label="twin B on B")])),
             "board_A": sa["gains"], "board_B": sb["gains"]}
    sweep["pred_over_real_rms"] = sweep["pred_B"]["rms_deg"] / sweep["real_B"]["rms_deg"]
    sweep["pred_rms_within_20pct"] = within(sweep["pred_B"]["rms_deg"], sweep["real_B"]["rms_deg"])
    return {
        "what": "Predict tracking at B (board kp 800 / kd 12 / ilimit 1.0) from logs at A (400 / 8 / 0.5) ONLY: each A run's own command stream "
                "through twin can11-r18a with the board PID at B, no refit. Compared with the real B logs of the same plans.",
        "board_A": logs[next(iter(logs))]["A"][0]["gains"], "board_B": logs[next(iter(logs))]["B"][0]["gains"], "board_B_override": board_b,
        "rows": rows, "pooled": pooled,
        "pooled_pred_over_real_rms": pooled["pred_B"]["rms_deg"] / pooled["real_B"]["rms_deg"],
        "pooled_within_20pct": within(pooled["pred_B"]["rms_deg"], pooled["real_B"]["rms_deg"]),
        "median_pred_over_real_rms": float(np.median(ratios)), "median_within_20pct": bool(abs(float(np.median(ratios)) - 1.0) <= TWIN_BAND),
        "tapes_within_20pct": int(sum(row["pred_rms_within_20pct"] for row in rows)), "tapes": len(rows),
        "tapes_scaled_within_20pct": int(sum(row["pred_scaled_within_20pct"] for row in rows)),
        "no_change_baseline_tapes_within_20pct": int(sum(row["no_change_baseline_within_20pct"] for row in rows)),
        "median_pred_over_real_stop_p90": float(np.median(stop_ratios)),
        "tapes_stop_p90_within_20pct": int(sum(row["pred_stop_p90_within_20pct"] for row in rows)),
        "sweep_anchor": sweep, "twin_meta_example": results[0]["meta"] if results else None,
        "_by_key": by_key,
    }


# ---------------------------------------------------------------------------------------- Case 1b: the deployed-stage search
def latest_runs(quick: bool) -> list[Path]:
    runs = sorted(LATEST.glob("2026*_can11_heldout_1202_b*_real/real/runs/s*_can11_samples.npz"))
    return runs[:4] if quick else runs


def fixed_model(meta: Mapping[str, Any]):
    """The CALIBRATED model in the board's own torque units (the plant gets torque_scale x the firmware's torque, so kp / kd act on the
    plant scaled by it): J, b and gravity's spring about the hanging bottom from twin can11-r18a's own terms. Nothing fitted here."""

    from pidtuna.types import PlantModel

    scale = float(meta["torque_scale"])
    coulomb = float(json.loads(TWIN_DOC.read_text())["overrides"]["friction_lugre"]["coulomb_nm"])  # LuGre's sliding level (only the linear-range bound reads it)
    return PlantModel(inertia_kg_m2=meta["axis_inertia_kg_m2"] / scale, viscous_nm_s_rad=meta["damping_nm_s_rad"] / scale, coulomb_nm=coulomb / scale,
                      gravity_sin_nm=meta["gravity_nm"] / scale, stiffness_nm_rad=meta["gravity_nm"] / scale, source="calibrated twin can11-r18a")


def board_loop(velocity_noise_rad_s: float):
    """CAN 11's configured loop for pidtuna's analytic bounds (board config dump 2026-11-30T09:22:59Z): 30 kHz control (servo.pwm_rate_hz),
    current loop 200 Hz (servo.pid_dq_hz), encoder PLL 200 Hz (motor_position.sources.0.pll_filter_hz; its velocity integral is a critically
    damped low-pass with w_n = 2 pi 200 / 2.48, 2 zeta / w_n = 3.95 ms behind - pidtuna's first-order filter at w_n / (4 pi) = 40 Hz carries
    that lag), one control tick of delay, the encoder's count at the output (16384 cpr x 10:1), the 12.6 N.m cap, and the velocity noise
    measured at the logs' holds."""

    from pidtuna.analytic import LoopModel

    wn_pll = TAU * 200.0 / 2.48
    return LoopModel(delay_s=1.0 / 30000.0, torque_bandwidth_hz=200.0, velocity_filter_hz=wn_pll / (2.0 * TAU), loop_hz=30000.0,
                     velocity_noise_rad_s=velocity_noise_rad_s, position_quantum_rad=TAU / (16384 * 10), torque_cap_nm=CAP_NM)


def gain_margin_exact_pll(model, kp: float, kd: float) -> float:
    """The same loop as pidtuna.analytic.gain_margin with the board's PLL as it is (2nd order, zeta 1): position estimate
    (2 wn s + wn^2) / (s + wn)^2, velocity estimate s wn^2 / (s + wn)^2. A cross-check of the first-order stand-in, not the gate."""

    from pidtuna.analytic import FREQUENCIES

    s = 1j * FREQUENCIES
    wn = TAU * 200.0 / 2.48
    position = (2 * wn * s + wn**2) / (s + wn) ** 2
    velocity = s * wn**2 / (s + wn) ** 2
    plant = 1.0 / ((1.0 + s / (TAU * 200.0)) * (model.inertia_kg_m2 * s * s + model.viscous_nm_s_rad * s + model.stiffness_nm_rad))
    open_loop = (kp * position + kd * velocity) * np.exp(-s * 1.5 / 30000.0) * plant
    phase = np.unwrap(np.angle(open_loop))
    crossing = np.nonzero(phase < -math.pi)[0]
    return math.inf if not len(crossing) else float(1.0 / abs(open_loop[crossing[0]]))


def velocity_noise_at_holds(logs: Sequence[Mapping[str, Any]]) -> float:
    """RMS of the board's reported velocity over the settled second half of every hold (target still >= 0.25 s): the sensor's noise."""

    from pidtuna.score import holds

    values = []
    for log in logs:
        trace = _trace(log).window()
        for start, end in holds(trace):
            values.append(trace.qd[start + (end - start) // 2 : end + 1])
    return float(np.sqrt(np.mean(np.concatenate(values) ** 2))) if values else 0.0


# Each rejection reason -> the gate that raised it (pidtuna.tune.rejections' wording, then this script's own checks)
GATES = (("aborted", "evidence"), ("no stop evidence", "evidence"), ("rings", "ringing"), ("saturates", "saturation"), ("chatter", "chatter (twin)"),
         ("tracks", "tracking slack"), ("stop p90", "stop ceiling"), ("damping", "damping band"), ("analytic bound: gain margin", "gain margin"),
         ("analytic bound: quantization", "quantization"), ("analytic bound: linear range", "linear range"), ("kd ", "kd noise budget"))
ALL_GATES = frozenset(gate for _, gate in GATES)
PIDTUNA_FINETUNE_GATES = frozenset({"evidence", "ringing", "saturation", "chatter (twin)", "tracking slack", "stop ceiling"})  # fine_tune's rejections()


def gate_of(reason: str) -> str:
    return next((gate for prefix, gate in GATES if reason.startswith(prefix)), "other")


def gate_audit(rows: Sequence[Mapping[str, Any]], bar_ratio: float, applied: Iterable[str]) -> dict[str, Any]:
    """Which gate decides: per gate the candidates it refuses, the best candidate with each gate lifted ALONE, and the binding statement
    with numbers. ``bar_ratio``: the cost ratio (candidate / deployed, on the twin) a proposal must reach (1 - min_improvement)."""

    applied = frozenset(applied)
    finite = [row for row in rows if math.isfinite(row["cost_ratio"])]

    def refused_by(row) -> set[str]:
        return set(row["gates"]) & applied

    def why(row) -> str:
        return "; ".join(reason for reason in row["rejected"] if gate_of(reason) in applied) or "admissible"

    def summary(row) -> dict[str, Any] | None:
        return None if row is None else {"label": row["label"], "kp_board": row["kp_board"], "kd_board": row["kd_board"], "zeta": row["zeta"],
                                         "cost_ratio": row["cost_ratio"], "refused_by": sorted(refused_by(row)), "reasons": why(row)}

    admissible = [row for row in finite if not refused_by(row)]
    best = min(admissible, key=lambda row: row["cost_ratio"]) if admissible else None
    winners = sorted((row for row in finite if row["cost_ratio"] <= bar_ratio), key=lambda row: row["cost_ratio"])
    lifted = {}
    for gate in sorted({gate for row in finite for gate in refused_by(row)}):
        free = [row for row in finite if not (refused_by(row) - {gate})]
        top = min(free, key=lambda row: row["cost_ratio"]) if free else None
        lifted[gate] = {**(summary(top) or {}), "beats_bar": bool(top is not None and top["cost_ratio"] <= bar_ratio)}
    if best is not None and best["cost_ratio"] <= bar_ratio:
        binding = f"none: {best['label']} passes every gate at cost x{best['cost_ratio']:.3f} (bar x{bar_ratio:.2f})"
    elif not winners:
        top = min(finite, key=lambda row: row["cost_ratio"]) if finite else None
        binding = ("min_improvement: even with every gate lifted no candidate reaches the bar"
                   + (f" - the cheapest, {top['label']} (kp {top['kp_board']:.0f} / kd {top['kd_board']:.1f}), costs x{top['cost_ratio']:.3f} of the deployed "
                      f"gains on the twin, needs <= x{bar_ratio:.2f}" if top else "")
                   + (f"; best admissible: {best['label']} at x{best['cost_ratio']:.3f}" if best else "; none admissible"))
    else:
        common = set.intersection(*(refused_by(row) for row in winners))
        single = [gate for gate, value in lifted.items() if value["beats_bar"]]
        head = (" + ".join(sorted(common)) if common else "no single gate") + ": "
        binding = (head + f"{len(winners)} candidate(s) beat the deployed twin cost by >= {100 * (1 - bar_ratio):.0f} % and every one is refused - "
                   + " | ".join(f"{row['label']} (kp {row['kp_board']:.0f} / kd {row['kd_board']:.1f}, cost x{row['cost_ratio']:.3f}): {why(row)}" for row in winners)
                   + (f". Lifting ONE gate admits a winner only for: {', '.join(single)}" if single else ". No single lifted gate admits a winner")
                   + (f"; best admissible: {best['label']} at x{best['cost_ratio']:.3f}" if best else "; none admissible"))
    return {"gates_applied": sorted(applied), "candidates": len(rows), "cost_bar_ratio": bar_ratio,
            "refused_per_gate": {gate: sum(gate in refused_by(row) for row in finite) for gate in sorted(applied)},
            "admissible": [row["label"] for row in admissible], "best_admissible": summary(best),
            "beating_bar_ignoring_gates": [summary(row) for row in winners], "lift_one_gate": lifted, "binding": binding, "_best_row": best}


def hold_noise(logs: Sequence[Mapping[str, Any]], real_chatter_nm: float) -> dict[str, float]:
    """The sensor noise the twin does not carry, from the settled half of every logged hold: row-to-row velocity and position steps (RMS over
    sqrt 2, pidtuna.score.chatter_nm's own measure) and the real hold chatter they produce under the deployed gains."""

    from pidtuna.score import HOLD_MIN_ROWS, holds

    dv, dq = [], []
    for log in logs:
        trace = _trace(log).window()
        for start, end in holds(trace):
            if end - start < HOLD_MIN_ROWS:
                continue
            rows = slice(start + (end - start) // 2, end + 1)
            dv.append(np.diff(trace.qd[rows]))
            dq.append(np.diff(trace.q[rows]))
    step = lambda parts: float(np.sqrt(np.mean(np.concatenate(parts) ** 2)) / math.sqrt(2.0)) if parts else 0.0  # noqa: E731
    return {"velocity_step_noise_rad_s": step(dv), "position_step_noise_rad": step(dq), "real_chatter_nm": real_chatter_nm,
            "model": "chatter(kp, kd)^2 = real^2 + (kd^2 - kd_dep^2) dv^2 + (kp^2 - kp_dep^2) dq^2 (independent noise; UNCONFIRMED)"}


def hardware_chatter_nm(hw: Mapping[str, float], gains, deployed) -> float:
    """The hold chatter a candidate would show ON THE BOARD (information only): the deployed gains' real chatter with the kd x velocity-noise
    and kp x position-noise terms rescaled to the candidate's gains."""

    value = (hw["real_chatter_nm"] ** 2 + (gains.kd**2 - deployed.kd**2) * hw["velocity_step_noise_rad_s"] ** 2
             + (gains.kp**2 - deployed.kp**2) * hw["position_step_noise_rad"] ** 2)
    return float(math.sqrt(max(value, 0.0)))


def case_1b(cache: Path, workers: int, quick: bool, *, runs: Sequence[Path] | None = None, label: str = "heldout 2026-12-02") -> dict[str, Any]:
    from pidtuna import gains as gainlib
    from pidtuna.analytic import gain_margin, limits
    from pidtuna.finetune import TWIN_FIDELITY, WN_STEPS, ZETA_STEPS
    from pidtuna.tune import cost, refine_zetas, rejections
    from pidtuna.types import Gains, Objective

    objective = Objective()  # damping 0.8 (band 0.65-1.0), gain margin 2, tracking slack 1.10, max saturation 2 %, min improvement 10 %
    # WHY runs / label: heldout_checks.py runs the same search on the 2026-11-30 logs to nominate, then scores on these
    runs = latest_runs(quick) if runs is None else list(runs)
    logs = load_pendulum_logs(runs, group=label, level="B")
    deployed_board = {"kp": logs[0]["gains"]["kp"], "kd": logs[0]["gains"]["kd"]}
    kp_scale, kd_scale = logs[0]["gains"]["kp_scale"], logs[0]["gains"]["kd_scale"]
    deployed_ilimit = logs[0]["gains"]["ilimit"]
    levels = {(log["gains"]["kp"], log["gains"]["kd"], log["gains"]["ki"], log["gains"]["ilimit"], log["gains"]["kp_scale"], log["gains"]["kd_scale"]) for log in logs}
    if len(levels) != 1:
        raise SystemExit(f"the latest logs are not one gain level: {sorted(levels)}")
    deployed_results = run_twin_jobs([twin_spec(log["source"], tag="twin deployed") for log in logs], cache, workers)
    meta = deployed_results[0]["meta"]
    model = fixed_model(meta)
    deployed = Gains(kp=deployed_board["kp"] * kp_scale / TAU, kd=deployed_board["kd"] * kd_scale / TAU)
    wn_d, zeta_d = gainlib.bandwidth_of(deployed, model)
    noise = velocity_noise_at_holds(logs)
    loop = board_loop(noise)

    real = metrics([_trace(log) for log in logs])
    twin_dep = metrics([twin_trace(log, result, label="deployed") for log, result in zip(logs, deployed_results)])
    fidelity = abs(twin_dep["rms_deg"] / real["rms_deg"] - 1.0)
    deployed_band_ok = objective.damping_band[0] <= zeta_d <= objective.damping_band[1]

    # the candidates: pidtuna.finetune's trust region (wn x 0.85 / 1 / 1.15, zeta_deployed -0.1 / 0 / +0.1, floor 0.3) and, because the
    # deployed zeta sits below the Objective's damping band, the band's own zetas (0.65, 0.8, 1.0) at the same wn steps - those are OUTSIDE
    # pidtuna's zeta trust region (a kd step of ~2x), labelled "damping band"
    trust_zetas = sorted({max(0.3, zeta_d + step) for step in ZETA_STEPS})
    grid = []
    for wn_step in WN_STEPS:
        for zeta in sorted(set(trust_zetas) | set(refine_zetas(objective))):
            gains = gainlib.closed_form(model, wn=wn_d * wn_step, zeta=zeta)
            if wn_step == 1.0 and abs(zeta - zeta_d) < 1e-9:
                gains = deployed
            family = "trust region" if any(abs(zeta - z) < 1e-9 for z in trust_zetas) else "damping band"
            grid.append({"wn_step": wn_step, "zeta": zeta, "family": family, "label": f"{family}: wn x{wn_step:g}, zeta {zeta:.2f}",
                         "gains_si": gains, "kp_board": gains.kp * TAU / kp_scale, "kd_board": gains.kd * TAU / kd_scale})
    candidates = [row for row in grid if not (row["wn_step"] == 1.0 and abs(row["zeta"] - zeta_d) < 1e-9)]
    if quick:
        # WHY one wn step, every zeta: the quick run's first three (all wn x0.85, all trust region) said "none admissible" without ever
        # trying a damping-band candidate
        candidates = [row for row in candidates if row["wn_step"] == 1.0]
    specs = [twin_spec(log["source"], board={"kp": row["kp_board"], "kd": row["kd_board"]}, tag=f"candidate {i}")
             for i, row in enumerate(candidates) for log in logs]
    # pidtuna's own spelling of "ki 0" on a board whose ki is set: that ki with ilimit 0 (gains.board_spelling) - the deployed kp / kd, integral
    # off. INFORMATION ONLY (what the board's hold integral buys): it is never a proposal, the search holds the board's ki / ilimit as flashed
    specs += [twin_spec(log["source"], board={"ilimit": 0.0}, tag="deployed, ki 0 (ilimit 0)") for log in logs]
    results = run_twin_jobs(specs, cache, workers)
    n = len(logs)
    ringing_cap = min(max(3.0 * twin_dep["ringing_mrad"], 0.05), objective.ringing_cap_mrad)  # finetune.fine_tune's own caps
    chatter_cap = max(1.5 * twin_dep["chatter_nm"], 0.02)
    reference_cost = cost(twin_dep["score"], twin_dep["score"], objective)
    bar = (1.0 - objective.min_improvement) * reference_cost
    kd_noise_cap = loop.chatter_fraction * loop.torque_cap_nm / noise if noise > 0 else math.inf
    hw = hold_noise(logs, real["chatter_nm"])
    rows = []
    ki0 = {"wn_step": 1.0, "zeta": zeta_d, "family": "ki 0 (information only)", "label": "deployed kp / kd with ilimit 0 (ki off)", "gains_si": deployed,
           "kp_board": deployed_board["kp"], "kd_board": deployed_board["kd"], "ilimit": 0.0}
    for i, row in enumerate(candidates + [ki0]):
        chunk = results[i * n : (i + 1) * n]
        m = metrics([twin_trace(log, result, label=row["family"]) for log, result in zip(logs, chunk)])
        g = row["gains_si"]
        wn, zeta = gainlib.bandwidth_of(g, model)
        bounds = limits(model, loop, g, margin=objective.gain_margin, min_damping=objective.damping_band[0])
        reasons = rejections(m["score"], twin_dep["score"], objective, ringing_mrad=ringing_cap, chatter_nm=chatter_cap)
        if not (objective.damping_band[0] - 1e-9 <= zeta <= objective.damping_band[1] + 1e-9):
            reasons.append(f"damping {zeta:.3f} outside the band {objective.damping_band}")
        for name in ("gain margin", "quantization", "linear range"):
            if not bounds[name]:
                reasons.append(f"analytic bound: {name}")
        if g.kd > kd_noise_cap:
            reasons.append(f"kd {g.kd:.3g} over the velocity-noise budget {kd_noise_cap:.3g} N.m.s/rad")
        c = cost(m["score"], twin_dep["score"], objective)
        # WHY: what the kd change does to the error while moving - its correlation with the commanded acceleration (the velocity command is
        # held per ~10 ms row, so a bigger kd pulls the joint toward a stale velocity in every acceleration)
        moved = [(np.abs(res["qd_target"]) > 1e-9, res, dep) for res, dep in zip(chunk, deployed_results)]
        extra = np.concatenate([(res["q"] - dep["q"])[mask] for mask, res, dep in moved])
        accel = np.concatenate([np.gradient(res["qd_target"], res["t"])[mask] for mask, res, dep in moved])
        accel_corr = float(np.corrcoef(extra, accel)[0, 1]) if extra.size > 2 and np.std(extra) > 0 else math.nan
        rows.append({"label": row["label"], "family": row["family"], "wn_step": row["wn_step"], "zeta_target": row["zeta"], "wn_rad_s": wn, "zeta": zeta,
                     "kp_si": g.kp, "kd_si": g.kd, "kp_board": row["kp_board"], "kd_board": row["kd_board"], "ilimit": row.get("ilimit", deployed_ilimit),
                     "kp_over_deployed": g.kp / deployed.kp, "kd_over_deployed": g.kd / deployed.kd,
                     "gain_margin": gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, g, loop, model.stiffness_nm_rad),
                     "gain_margin_exact_pll": gain_margin_exact_pll(model, g.kp, g.kd), "bounds": bounds,
                     "hardware_chatter_estimate_nm": hardware_chatter_nm(hw, g, deployed),
                     "moving_error_change_rms_deg": float(np.sqrt(np.mean(extra**2)) * DEG), "moving_error_change_corr_with_commanded_accel": accel_corr,
                     "twin": _public(m), "cost": c, "cost_ratio": c / reference_cost, "rejected": reasons, "gates": sorted({gate_of(r) for r in reasons})})
    search = [row for row in rows if not row["family"].startswith("ki 0")]
    audit = gate_audit(search, bar / reference_cost, ALL_GATES)
    best = audit["_best_row"]
    trust = [row for row in search if row["family"] == "trust region"]
    # pidtuna.finetune.fine_tune as written: its trust region, its rejections() only (no damping band, no analytic bounds)
    finetune_literal = gate_audit(trust, bar / reference_cost, PIDTUNA_FINETUNE_GATES)
    if fidelity > TWIN_FIDELITY:
        verdict, proposal = f"stay: the fixed-model twin is {100 * fidelity:.0f} % off the logs' tracking (> {100 * TWIN_FIDELITY:.0f} %)", None
    elif best is None or best["cost"] > bar:
        verdict, proposal = "stay: " + audit["binding"], None
    else:
        verdict, proposal = (f"propose kp {best['kp_board']:.0f} / kd {best['kd_board']:.2f} (board units at kp/kd_scale {kp_scale:g}/{kd_scale:g}; "
                             f"{best['label']}): twin cost {100 * (1 - best['cost_ratio']):.0f} % below the deployed gains'"), best
    deployed_row = {"tracking_rms_deg": twin_dep["rms_deg"], "stop_p90_deg": twin_dep["stop_p90_deg"]}
    return {
        "what": "pidtuna.finetune's deployed stage with the model FIXED (twin can11-r18a, never re-identified): a (wn, zeta) trust region around the "
                f"deployed gains, plus the Objective's damping-band zetas at the same wn steps, on the LOGGED tapes of {label} "
                "(each run's own command stream and feed-forward), pidtuna Objective gates + its analytic bounds; propose or stay.",
        "runs": [log["source"] for log in logs], "runs_count": len(logs),
        "deployed_board": {**deployed_board, "ki": logs[0]["gains"]["ki"], "ilimit": deployed_ilimit, "kp_scale": kp_scale, "kd_scale": kd_scale,
                           "config": logs[0]["gains"]["source"]},
        "deployed_si": {"kp": deployed.kp, "kd": deployed.kd, "wn_rad_s": wn_d, "zeta": zeta_d, "in_damping_band": deployed_band_ok,
                        "trust_region_zetas": trust_zetas, "damping_band": objective.damping_band,
                        "gain_margin": gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, deployed, loop, model.stiffness_nm_rad),
                        "gain_margin_exact_pll": gain_margin_exact_pll(model, deployed.kp, deployed.kd)},
        "fixed_model": {"inertia_kg_m2": model.inertia_kg_m2, "viscous_nm_s_rad": model.viscous_nm_s_rad, "stiffness_nm_rad": model.stiffness_nm_rad,
                        "coulomb_nm": model.coulomb_nm, "units": "board torque (twin torque_scale divided out)", "twin_meta": meta,
                        "note": "the twin's whole axis inertia is its bare-hinge armature (MuJoCo mass matrix 0.12011 = armature 0.12011): "
                                "gravity is a torque term, the link has no separate body inertia"},
        "objective": {**dataclasses.asdict(objective), "damping_band": objective.damping_band},
        "loop": dataclasses.asdict(loop), "velocity_noise_at_holds_rad_s": noise, "hold_noise": hw,
        "real_deployed": _public(real), "twin_deployed": _public(twin_dep), "twin_fidelity": fidelity, "twin_fidelity_limit": TWIN_FIDELITY,
        "twin_vs_real_deployed": {"stop_p90_ratio": twin_dep["stop_p90_deg"] / real["stop_p90_deg"] if real["stop_p90_deg"] else math.nan,
                                  "ringing_ratio": twin_dep["ringing_mrad"] / real["ringing_mrad"] if real["ringing_mrad"] else math.nan,
                                  "chatter_ratio": twin_dep["chatter_nm"] / real["chatter_nm"] if real["chatter_nm"] else math.nan,
                                  "note": f"the twin carries no sensor noise: its hold chatter is {twin_dep['chatter_nm'] / real['chatter_nm']:.3f}x the "
                                          "real logs', so its chatter gate (max(1.5 x twin, 0.02 N.m), finetune.fine_tune's) cannot bind - "
                                          "hardware_chatter_estimate_nm is a noise-aware estimate (information, not a gate; pidtuna's noise gate is "
                                          "the analytic kd budget)" if real["chatter_nm"] else ""},
        "gates": {"ringing_cap_mrad": ringing_cap, "chatter_cap_nm": chatter_cap, "kd_noise_budget_nm_s_rad": kd_noise_cap,
                  "min_improvement": objective.min_improvement, "cost_bar_ratio": bar / reference_cost, "reference_cost": reference_cost,
                  "stop_ceiling_mrad": max(twin_dep["score"].stop_p90_mrad, 0.05), "tracking_ceiling_mrad": objective.tracking_slack * twin_dep["score"].tracking_rms_mrad},
        "candidates": rows, "verdict": verdict, "gate_audit": audit, "pidtuna_finetune_literal_trust_region": finetune_literal,
        "proposal": None if proposal is None else {**{k: proposal[k] for k in ("label", "kp_board", "kd_board", "kp_si", "kd_si", "wn_rad_s", "zeta", "cost_ratio")},
                                                    "predicted_twin": {"tracking_rms_deg": proposal["twin"]["rms_deg"], "stop_p90_deg": proposal["twin"]["stop_p90_deg"]},
                                                    "deployed_twin": deployed_row},
        "_logs": logs, "_model": model,
    }


def case_1c(logs: Sequence[Mapping[str, Any]], model) -> dict[str, Any]:
    """COMPARISON ONLY: what pidtuna.identify re-identifies from the same logs (fine_tune's step 2), against the calibrated model."""

    from pidtuna.identify import drift, identify
    from pidtuna.types import PlantModel

    calibrated = PlantModel(inertia_kg_m2=model.inertia_kg_m2, viscous_nm_s_rad=model.viscous_nm_s_rad, coulomb_nm=model.coulomb_nm,
                            gravity_sin_nm=model.gravity_sin_nm, source="calibrated")
    # WHY the angle about the hanging bottom: identify fits g_s sin q + g_c cos q in the trace's own angle; the bottom is the board's 0.2578 rad
    shifted = []
    for log in logs:
        bottom = 0.257822
        moved = {**log, "q": log["q"] - bottom, "q_ref": log["q_ref"] - bottom}
        shifted.append(_trace(moved))
    try:
        found = identify(shifted, priors=calibrated)
        change = drift(calibrated, found)
        return {"label": "RE-IDENTIFIED, NOT ALLOWED AS THE MODEL (comparison only)", "model": {k: v for k, v in dataclasses.asdict(found).items() if k != "ci95"},
                "ci95": {k: list(v) for k, v in (found.ci95 or {}).items()}, "drift_vs_calibrated": change,
                "note": "pidtuna.finetune.fine_tune would rebuild its twin from this model and search there; its twin (ServoSim) plays only "
                        "waypoint / chirp Tapes, not these sampled logged tapes, so its proposal is not computed here."}
    except Exception as error:  # noqa: BLE001 - a comparison only; its failure is a finding, not a crash
        return {"label": "RE-IDENTIFIED, NOT ALLOWED AS THE MODEL (comparison only)", "error": repr(error)}


# ------------------------------------------------------------------------------------------------------------ Case 2: the arm
def case_2() -> dict[str, Any]:
    segments = load_arm_logs([ARM_A, ARM_B])
    rows = []
    for seg in segments:
        if seg["t"].size < 3:
            continue
        error = seg["q"] - seg["q_ref"]
        speed = np.abs(np.diff(seg["q_ref"], axis=0)) / np.maximum(np.diff(seg["t_ref"])[:, None], 1e-6)
        fast = seg["fast_leg_gains"]
        gains = {j: {"kp": g["kp"] * (fast[0] if fast else 1.0), "kd": g["kd"] * (fast[1] if fast else 1.0)} for j, g in seg["gains"].items()}
        rows.append({"run": seg["run"], "move": seg["move"], "name": seg["name"], "rows": int(seg["t"].size), "seconds": float(seg["t"][-1] - seg["t"][0]),
                     "commanded_motion_s": seg["motion_s"], "rate_hz": float(1.0 / np.median(np.diff(seg["t"]))),
                     "rms_deg": {j: float(np.sqrt(np.mean(error[:, i] ** 2)) * DEG) for i, j in enumerate(("J2", "C1"))},
                     "peak_cmd_deg_s": {j: float(np.max(speed[:, i]) * DEG) if speed.size else 0.0 for i, j in enumerate(("J2", "C1"))},
                     "fast_leg (timing-matched)": seg["fast_leg_matches"], "gains_board_as_commanded": gains, "source": seg["source"]})
    fast_b = [row for row in rows if row["run"] == ARM_B.name and row["fast_leg (timing-matched)"]]
    pairs = []
    names = {row["name"] for row in rows if row["run"] == ARM_A.name} & {row["name"] for row in rows if row["run"] == ARM_B.name}
    for name in sorted(names):
        a = [row for row in rows if row["run"] == ARM_A.name and row["name"] == name]
        b = [row for row in rows if row["run"] == ARM_B.name and row["name"] == name]
        pairs.append({"name": name, "B legs fast (timing-matched)": sum(bool(r["fast_leg (timing-matched)"]) for r in b), "count_A": len(a), "count_B": len(b),
                      **{f"commanded_motion_s_{side}": [round(r["commanded_motion_s"], 3) for r in rs] for side, rs in (("A", a), ("B", b))},
                      **{f"rms_{j}_deg_A": float(np.mean([r["rms_deg"][j] for r in a])) for j in ("J2", "C1")},
                      **{f"rms_{j}_deg_B": float(np.mean([r["rms_deg"][j] for r in b])) for j in ("J2", "C1")},
                      **{f"peak_cmd_{j}_deg_s_A": float(np.mean([r["peak_cmd_deg_s"][j] for r in a])) for j in ("J2", "C1")},
                      **{f"peak_cmd_{j}_deg_s_B": float(np.mean([r["peak_cmd_deg_s"][j] for r in b])) for j in ("J2", "C1")}})
    board = segments[0]["board"] if segments else {}
    board_rates = {seg["run"]: float(1.0 / np.median(np.diff(seg["board"]["t_s"]))) for seg in segments}
    rows_per_fast_leg = [row["rows"] for row in fast_b]
    return {
        "verdict": "CAN'T: the arm's fast legs at x2.8 / x2.1 cannot be predicted from its x1.4 legs with a fixed-model twin from these logs",
        "because": [
            "No commanded feed-forward and no commanded velocity were written: timeline.npz holds [t, J2 q, C1 q, J1 q] (repick.write_tick_records) "
            "and timeline_command.npz [t, J2 q_cmd, C1 q_cmd] (sppm_record.write_command_records). The runner keeps each leg's 'feedforward' and "
            "'board_torque' arrays in its in-memory timeline (repick.py, the leg runner's run(): gravity + RNEA inertial 'full_ff' on fast legs, "
            "Coulomb tanh, plus RepickSession.send's _friction / _j2_detent / _five_gain_factor / _moving_gains) but neither writer saves them, so "
            "no twin can be driven with what the boards were sent (the pendulum replay uses exactly that column, ff_model_nm).",
            "J2 and C1 drive one closed five-bar chain carrying the UR wrist and claw (W1-W3 move during the same legs): each motor's load depends on "
            "the other and on the wrist, so no single-joint twin applies; the full-arm models found (sim2real sim.homing.fullarm_* = the homing "
            "contact world, its replay_vs_real = the wrist homing run; bam_arm_fb_sim = its own ladder tapes) have no replay-a-logged-pick entry "
            "point - UNCONFIRMED that nothing else in bam_ws has one.",
            "No same-tape A/B: the two runs flew different plans (items, poses, leg times). The fast legs of run 175245, matched by timing to the "
            f"plans' fast_leg seconds ({len(fast_b)} legs: " + ", ".join(f"{r['name']} {r['commanded_motion_s']:.2f} s" for r in fast_b)
            + ") have no same-duration counterpart in run 171631 (its lift is a 5.6 s slow line, its park-hover 1.03 s, its lift-park 1.09-1.10 s).",
            f"Board torque / i_q are on the board exchange's own clock at ~{min(board_rates.values()):.0f}-{max(board_rates.values()):.0f} Hz, "
            "not the 50 Hz command ticks; a fast leg is "
            f"{min(rows_per_fast_leg, default=0)}-{max(rows_per_fast_leg, default=0)} position rows (0.35-1.5 s of motion plus settle), too few "
            "for a held-out stop or ringing score.",
            "J2 / C1 motors were swapped 2026-11-22; which calibrated arm model (inertia, friction per motor) is of record after the swap was not "
            "checked here (UNCONFIRMED).",
        ],
        "what_would_make_it_possible": "write each leg's in-memory 'feedforward' (and the per-command kp/kd scales) into timeline_command.npz, "
                                       "fly the SAME plan at both gain levels, and give the full-arm twin a replay-a-logged-run entry point",
        "runs": {"A (x1.4 every leg)": str(ARM_A), "B (x1.4; fast legs x2.0 kp / x1.5 kd more -> x2.8 / x2.1)": str(ARM_B)},
        "record_gains_board": ARM_RECORD_GAINS, "timeline_columns": "timeline.npz [t, J2 q, C1 q, J1 q]; timeline_command.npz [t, J2 q_cmd, C1 q_cmd]",
        "board_timeline_columns": list(board.keys()), "board_rate_hz": board_rates, "fast_leg_match_s": FAST_LEG_MATCH_S,
        "same_named_legs_real_only (different trajectories: NOT an A/B)": pairs, "segments": rows,
    }


# ---------------------------------------------------------------------------------------------------------------- plots
def plots(out: Path, a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    rows = a["rows"]
    labels = [row["tape"] for row in rows] + ["sweep 0.8 s"]
    series = {"real A (400/8)": [r["real_A"]["rms_deg"] for r in rows] + [a["sweep_anchor"]["real_A"]["rms_deg"]],
              "twin at A": [r["twin_A"]["rms_deg"] for r in rows] + [a["sweep_anchor"]["twin_A"]["rms_deg"]],
              "PREDICTED B from A": [r["pred_B"]["rms_deg"] for r in rows] + [a["sweep_anchor"]["pred_B"]["rms_deg"]],
              "real B (800/12)": [r["real_B"]["rms_deg"] for r in rows] + [a["sweep_anchor"]["real_B"]["rms_deg"]]}
    colors = {"real A (400/8)": "#9aa5b1", "twin at A": "#c9d2dc", "PREDICTED B from A": "#d9822b", "real B (800/12)": "#2b6cb0"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(labels))
    width = 0.2
    for i, (name, values) in enumerate(series.items()):
        axes[0].bar(x + (i - 1.5) * width, values, width, label=name, color=colors[name])
    axes[0].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("joint RMS tracking error (deg)")
    axes[0].set_title("CAN 11: tracking at B predicted from logs at A only (twin can11-r18a, model fixed) vs the real B logs")
    axes[0].legend(fontsize=8, ncol=4)
    ratios = [r["pred_over_real_rms"] for r in rows] + [a["sweep_anchor"]["pred_over_real_rms"]]
    axes[1].bar(x, [100 * (v - 1) for v in ratios], color=["#2f855a" if abs(v - 1) <= TWIN_BAND else "#c53030" for v in ratios])
    axes[1].axhspan(-100 * TWIN_BAND, 100 * TWIN_BAND, color="#2f855a", alpha=0.08)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("predicted / real B - 1 (%)")
    axes[1].set_title("prediction error per tape (band = Zach's +-20 % twin gate)")
    fig.tight_layout()
    path = out / "predicted_vs_real_rms_per_tape.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    made.append(path.name)

    # every tape's error over time (first repeat): real A, predicted B (from A's log only), real B - degrees
    keys = sorted(a["_by_key"], key=lambda k: (k[0], float(k[1])))
    fig, axes = plt.subplots(len(keys), 1, figsize=(13, 2.1 * len(keys)), squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        cell = a["_by_key"][key]
        row = next(r for r in rows if r["tape"] == f"{key[0]} x{key[1]}")
        for trace, name, color, width in ((cell["real_A"][0], "real A", colors["real A (400/8)"], 0.6),
                                          (cell["real_B"][0], "real B", colors["real B (800/12)"], 0.7),
                                          (cell["pred_B"][0], "predicted B (from A's log)", colors["PREDICTED B from A"], 0.7)):
            w = trace.window()
            ax.plot(w.t - w.t[0], (w.q - w.q_target) * DEG, lw=width, label=name, color=color)
        ax.set_ylabel("deg", fontsize=8)
        ax.set_title(f"{key[0]} tour x{key[1]}: RMS real A {row['real_A']['rms_deg']:.3f} / predicted B {row['pred_B']['rms_deg']:.3f} / "
                     f"real B {row['real_B']['rms_deg']:.3f} deg (pred/real {row['pred_over_real_rms']:.2f})", fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=8, ncol=3, loc="upper right")
    axes[-1, 0].set_xlabel("s from the tape's start")
    fig.suptitle("CAN 11 tracking error q - q_target per tape (first repeat): predicted at B from the A log only vs the real B log", fontsize=11)
    fig.tight_layout()
    path = out / "error_timeseries_per_tape.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    made.append(path.name)

    # the proposal's cost surface
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for row in b["candidates"]:
        if row["family"].startswith("ki 0"):
            continue
        ok = not row["rejected"]
        edge = "#2b6cb0" if row["family"] == "trust region" else "#c05621"
        ax.scatter(row["kp_board"], row["kd_board"], c=[row["cost_ratio"]], cmap="viridis_r", vmin=0.5, vmax=1.5, s=150,
                   marker="o" if ok else "X", edgecolors=edge, linewidths=1.6)
        ax.annotate(f"x{row['cost_ratio']:.2f}\nz {row['zeta']:.2f}", (row["kp_board"], row["kd_board"]), fontsize=7, xytext=(7, 3), textcoords="offset points")
    dep = b["deployed_board"]
    ax.scatter(dep["kp"], dep["kd"], marker="*", s=320, c="#d9822b", edgecolors="k", label=f"deployed {dep['kp']:g} / {dep['kd']:g} (cost x1.00, zeta {b['deployed_si']['zeta']:.2f})")
    ax.scatter([], [], marker="o", facecolors="none", edgecolors="#2b6cb0", label="trust region (zeta deployed +-0.1)")
    ax.scatter([], [], marker="o", facecolors="none", edgecolors="#c05621", label="damping band zetas 0.65 / 0.8 / 1.0 (outside the trust region)")
    sm = plt.cm.ScalarMappable(cmap="viridis_r", norm=plt.Normalize(0.5, 1.5))
    fig.colorbar(sm, ax=ax, label="twin cost / deployed (stop p90 + tracking RMS; lower is better; bar x0.90)")
    ax.set_xlabel("board kp (N.m/rev; x kp_scale 2 per command)")
    ax.set_ylabel("board kd (N.m.s/rev; x kd_scale 2 per command)")
    ax.set_title("Deployed-stage search on the 2026-12-02 logs, model fixed (twin can11-r18a)\n"
                 "o = passes every gate, X = refused (reasons in results.json)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    import textwrap

    fig.text(0.01, 0.005, "\n".join(textwrap.wrap("verdict: " + b["verdict"], 150)[:3]), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = out / "proposal_cost_surface.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    made.append(path.name)
    return made


def check_parity(cache: Path) -> dict[str, Any]:
    """The twin job with nothing overridden against pendulum_twin.replay itself on one run: they must agree bit for bit."""

    from bam_rack_twin import pendulum_twin as pt

    run = sorted((LADDER / "amb_pendulum_holdout_s1_ff_board_i_v2_1129" / "runs").glob("s01_can11_samples.npz"))[0]
    ours = run_twin_jobs([twin_spec(run, tag="parity")], cache, 1)[0]
    theirs = pt.replay("can11", run, twin=TWIN)
    return {"run": str(run), "max_abs_dq_rad": float(np.max(np.abs(ours["q"] - theirs["q"]))), "max_abs_dtau_nm": float(np.max(np.abs(ours["tau"] - theirs["tau"])))}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    return value


def key_numbers(results: Mapping[str, Any]) -> dict[str, Any]:
    """The committed summary (docs/tune_gains/results-2026-12-02.json): every headline number with its source logs; the full results.json
    (every candidate, every replay's meta) stays under reports/media, which git ignores."""

    a, b, c, arm = (results[k] for k in ("case_1a_prediction", "case_1b_deployed_search", "case_1c_reidentified_comparison_only", "case_2_arm"))
    pick = lambda m: {k: m[k] for k in ("rms_deg", "stop_p90_deg", "max_error_deg", "ringing_mrad", "chatter_nm", "saturation", "stops")}  # noqa: E731
    return {
        "schema": "robot_skills/tune-gains-real-logs-key/1", "written_utc": results["written_utc"], "script": results["script"],
        "full_results": str(OUT / "results.json"), "question": results["question"],
        "twin": {k: results["twin"][k] for k in ("name", "document", "created_utc", "runner_tree", "board_loop", "parity_with_pendulum_twin_replay")},
        "case_1a_prediction": {
            "what": a["what"], "board_A": a["board_A"], "board_B": a["board_B"], "board_B_override": a["board_B_override"],
            "tapes": [{"tape": r["tape"], "runs_A": r["runs_A"], "runs_B": r["runs_B"],
                       **{f"{name}_rms_deg": r[name]["rms_deg"] for name in ("real_A", "twin_A", "pred_B", "real_B", "twin_B_on_B")},
                       **{f"{name}_stop_p90_deg": r[name]["stop_p90_deg"] for name in ("real_A", "pred_B", "real_B")},
                       "pred_over_real_rms": r["pred_over_real_rms"], "pred_rms_within_20pct": r["pred_rms_within_20pct"],
                       "pred_scaled_rms_deg": r["pred_scaled_rms_deg"], "pred_scaled_within_20pct": r["pred_scaled_within_20pct"],
                       "pred_over_real_stop_p90": r["pred_over_real_stop_p90"], "real_change_rms": r["real_change_rms"],
                       "predicted_change_rms": r["predicted_change_rms"], "no_change_baseline_within_20pct": r["no_change_baseline_within_20pct"]}
                      for r in a["rows"]],
            "pooled": {name: pick(value) for name, value in a["pooled"].items()},
            **{k: a[k] for k in ("pooled_pred_over_real_rms", "pooled_within_20pct", "median_pred_over_real_rms", "median_within_20pct",
                                 "tapes_within_20pct", "tapes", "tapes_scaled_within_20pct", "no_change_baseline_tapes_within_20pct",
                                 "median_pred_over_real_stop_p90", "tapes_stop_p90_within_20pct")},
            "sweep_anchor": {k: (pick(v) if isinstance(v, dict) and "rms_deg" in v else v) for k, v in a["sweep_anchor"].items()},
        },
        "case_1b_deployed_search": {
            "verdict": b["verdict"], "runs": b["runs"], "deployed_board": b["deployed_board"], "deployed_si": b["deployed_si"],
            "fixed_model": {k: v for k, v in b["fixed_model"].items() if k != "twin_meta"}, "real_deployed": pick(b["real_deployed"]),
            "twin_deployed": pick(b["twin_deployed"]), "twin_fidelity": b["twin_fidelity"], "twin_vs_real_deployed": b["twin_vs_real_deployed"],
            "gates": b["gates"], "hold_noise": b["hold_noise"], "gate_audit": b["gate_audit"],
            "pidtuna_finetune_literal_trust_region": b["pidtuna_finetune_literal_trust_region"], "proposal": b["proposal"],
            "candidates": [{"label": r["label"], "kp_board": r["kp_board"], "kd_board": r["kd_board"], "ilimit": r["ilimit"], "wn_rad_s": r["wn_rad_s"],
                            "zeta": r["zeta"], "cost_ratio": r["cost_ratio"], "twin_rms_deg": r["twin"]["rms_deg"], "twin_stop_p90_deg": r["twin"]["stop_p90_deg"],
                            "twin_ringing_mrad": r["twin"]["ringing_mrad"], "gain_margin": r["gain_margin"], "gain_margin_exact_pll": r["gain_margin_exact_pll"],
                            "hardware_chatter_estimate_nm": r["hardware_chatter_estimate_nm"],
                            "moving_error_change_corr_with_commanded_accel": r["moving_error_change_corr_with_commanded_accel"],
                            "rejected": r["rejected"]} for r in b["candidates"]],
        },
        "case_1c_reidentified_comparison_only": c,
        "case_2_arm": {k: arm[k] for k in ("verdict", "because", "what_would_make_it_possible", "runs", "record_gains_board", "timeline_columns", "board_rate_hz")},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="a small subset (plumbing check)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 3)))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    parity = check_parity(args.cache)
    print(f"parity with pendulum_twin.replay: {parity}", flush=True)
    a = case_1a(args.cache, args.workers, args.quick)
    print(f"1a: pooled predicted/real B RMS {a['pooled_pred_over_real_rms']:.3f}, median {a['median_pred_over_real_rms']:.3f}, "
          f"{a['tapes_within_20pct']}/{a['tapes']} tapes within 20 %", flush=True)
    b = case_1b(args.cache, args.workers, args.quick)
    print(f"1b: {b['verdict']}", flush=True)
    print(f"1b binding: {b['gate_audit']['binding']}", flush=True)
    c = case_1c(b["_logs"], b["_model"])
    arm = case_2()
    images = plots(args.out, a, b)
    twin_doc = json.loads(TWIN_DOC.read_text())
    results = {
        "schema": "robot_skills/tune-gains-real-logs/1", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": str(Path(__file__).resolve()), "quick": args.quick, "wall_s": time.perf_counter() - began,
        "question": "Can data from real deployments improve the PD gains while the model (kinematics, inertia, friction, feed-forward) is held fixed?",
        "twin": {"name": TWIN, "document": str(TWIN_DOC), "adopted_utc": twin_doc.get("adopted_utc"), "created_utc": twin_doc.get("created_utc"),
                 "overrides": twin_doc.get("overrides"), "runner_tree": str(RUNNER_TREE),
                 "board_loop": "moteus PID twin at 30 kHz (bam_sim MoteusActuatorBinding), the board's kp / kd / ki / ilimit in output units, per-command "
                               "kp_scale / kd_scale / ilimit_scale as logged, the commanded feed-forward as logged, the 12.6 N.m cap, the drive "
                               "(current, back-EMF, power) from the board config, current loop 200 Hz, command delay 0, MuJoCo physics at 0.2 ms; "
                               "host commands at the run's own logged row times (~100 Hz), the velocity command held per row as sent; NO encoder "
                               "PLL and no sensor noise in the twin (encoder_pll_hz None: the PD acts on the true position / velocity, where the "
                               "board's runs a 200 Hz PLL)",
                 "parity_with_pendulum_twin_replay": parity},
        "case_1a_prediction": a, "case_1b_deployed_search": b, "case_1c_reidentified_comparison_only": c, "case_2_arm": arm, "images": images,
    }
    (args.out / "results.json").write_text(json.dumps(_jsonable(results), indent=1) + "\n")
    if not args.quick:  # WHY full runs only: the committed summary must never be a --quick subset
        KEY_RESULTS.write_text(json.dumps(_jsonable(key_numbers(_jsonable(results))), indent=1) + "\n")
    print(f"wrote {args.out / 'results.json'} and {images} in {time.perf_counter() - began:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
