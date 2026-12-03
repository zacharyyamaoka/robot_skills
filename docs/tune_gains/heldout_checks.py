#!/usr/bin/env python3
"""Two held-out tests of the deployed-stage kp / kd selector on REAL data, the model held fixed. Offline: reads recorded files only.

    python3 /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/heldout_checks.py wrist    # Test W (the wrist kp ladder, 2026-11-14)
    python3 /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/heldout_checks.py can11    # Test C1 + C2 (CAN 11)
    python3 /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/heldout_checks.py can11-search    # Test C3 (a find over /archive)
    python3 /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/heldout_checks.py plots

Test W - the wrist (W1 / W2 / W3 on CAN 14 / 15 / 16), a matched PD-only intervention: r1 (wrist_ab_090842, 09:08:42Z) and r2 (wrist_ab_090920,
  09:09:20Z) flew a byte-identical plan with bit-identical commanded q / qd / feed-forward on every scored tick; only the per-command kp / kd
  scales differ (checked here, ``w_only_kpkd``). Blind evidence uses only what existed before 09:09:20Z: r1's log, the runner's own twin runs
  (archived 09:08:38Z / 09:09:17Z), and PID tuna's full-arm twin as of then (bam_pid_tunning @ 3871fecc8, its ledger last written
  2026-11-13T20:07Z, label m9 = ledger posteriors + ROTOR_RIPPLE, which landed 2026-11-13T21:41Z). (a) r2's J and per-joint tracking RMS
  predicted from r1 replayed at r2's gains; (b) the deployed-stage selector (robot_skills.skills.tune_gains.deployed.propose / twin_of:
  pidtuna fine_tune with the twin FIXED to the given model) on r1's logs, and what r2's real result says about its direction.
Test C - CAN 11 (the pendulum), PD-only:
  C1 a real pair where only kp / kd changed: round 8 (2026-11-17), A = 400 / 8 at 11:54Z, B = 800 / 12 at 12:14Z, ki 16000 / ilimit 0.5 on both,
     43 waypoint runs each. Predicted from A alone with the twin standing then (can11-r8e: held-out, it predates both sessions) and with the
     twin of record now (can11-r18a: RETROSPECTIVE, its lineage was fitted on round8/can11_kp4 = B).
  C2 twin-only nomination: the deployed-stage search run on the 2026-11-30 B logs (holdout split), its choice scored by twin replay of the
     UNSEEN 2026-12-02 held-out suite (35 runs).
  C3 an /archive search for CAN 11 logs at any other kp / kd with ilimit 1.0 (a real log at a nominated gain).

PROTOCOL: every prediction is written into heldout-2026-12-02.json (``protocol`` logs the order) BEFORE the outcome it is scored against is
loaded. Replays (twin batches) wait until no ``tune_gains_can11`` process is alive (another agent's CAN 11 rehearsal) and use --workers (2).
Outputs: docs/tune_gains/heldout-2026-12-02.json (committed) and PNGs under reports/media/tune-gains-real-2026-12-02/. Nothing opens a device.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER_PY = Path("/archive/datasets/bam_rig/rack_2026-11-30/runner_tree_bcfa5afe0/src/dev/bam_rack_twin/.venv/bin/python")


def _reexec_if_needed() -> None:
    """Re-run this file under the rack runner tree's venv (bam_rack_twin + MuJoCo + matplotlib), as real_logs_check.py does."""

    if len(sys.argv) > 1 and sys.argv[1] in ("_wrist-arm-worker", "can11-search"):
        # the worker runs under bam_pid_tunning's own venv; the metadata search needs only json + numpy, and the runner venv lives on /archive,
        # whose imports starve under the idle I/O class the search must run at
        return
    needed = ("numpy", "matplotlib", "bam_rack_twin", "mujoco")
    if all(importlib.util.find_spec(name) is not None for name in needed):
        return
    if os.environ.get("TUNE_GAINS_REEXEC") or not RUNNER_PY.exists():
        raise SystemExit(f"missing {[n for n in needed if importlib.util.find_spec(n) is None]} and no runner venv at {RUNNER_PY}")
    # WHY no bytecode: the venv's sources are the rack runner's pinned tree; nothing here may write into it
    env = {**os.environ, "TUNE_GAINS_REEXEC": "1", "BAM_LANE_NO_DEVICES": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("VIRTUAL_ENV", None)
    os.execve(str(RUNNER_PY), [str(RUNNER_PY), str(Path(__file__).resolve()), *sys.argv[1:]], env)


if __name__ == "__main__":
    _reexec_if_needed()

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

os.environ.setdefault("BAM_LANE_NO_DEVICES", "1")
sys.path.insert(0, str(HERE))
import real_logs_check as rlc  # noqa: E402

RESULTS = HERE / "heldout-2026-12-02.json"
OUT = rlc.OUT
DEG = rlc.DEG
BAND = rlc.TWIN_BAND  # +-20 % on joint RMS
ROBOT_SKILLS_SRC = HERE.parent.parent / "src"

# ------------------------------------------------------------------------------------------------------------------- Test W inputs
W_ROOT = Path("/archive/datasets/bam_rig/rack_2026-11-14/wrist_kp_ladder")
W_R1 = W_ROOT / "r1_kp150_real" / "wrist_ab_090842"
W_R2 = W_ROOT / "r2_kp300_real" / "wrist_ab_090920"
W_T1 = W_ROOT / "r1_kp150_twin" / "wrist_ab_090838_twin"  # the runner's own twin on the same plan at r1's gains, before r1
W_T2 = W_ROOT / "r2_kp300_twin" / "wrist_ab_090917_twin"  # ... at r2's gains, 3 s before r2: a blind prediction already in the archive
W_R2_START_UTC = "2026-11-14T09:09:20Z"
W_JOINTS = {"revolute_11": ("W1", 14), "revolute_14": ("W2", 15), "revolute_17": ("W3", 16), "revolute_5": ("CLAW", 17)}
W_TUNED = ("revolute_11", "revolute_14", "revolute_17")  # the claw's scales are 1.0 on both rungs
FF_BAND_RAD_S = 0.05  # the runner's Coulomb feed-forward band (fitted: tanh(qd_ref / 0.05) reproduces ff_nm - tau_g at correlation 1.000)
PT_COMMIT = "3871fecc8"  # bam_pid_tunning at the last bam_ws commit before r1 (2026-11-14T09:06:45Z)
PT_SUBTREE = "src/core/mdp/setup/bam_pid_tunning"
PT_PY = Path("/home/bam/bam_ws/src/core/mdp/setup/bam_pid_tunning/.venv/bin/python")
PT_LEDGER = Path("/archive/datasets/bam_rig/rack_2026-11-13/pid_tuna_full_arm/ledger.jsonl")  # last written 2026-11-13T20:07:40Z
PT_LABEL = "m9"  # the ledger's posteriors + bam_fb_v2.ROTOR_RIPPLE (dbe34d0c0, 2026-11-13T21:41Z)

# ------------------------------------------------------------------------------------------------------------------- Test C inputs
R8 = Path("/archive/datasets/bam_rig/onedof_2026-11-15/round8")
R8_A = R8 / "real" / "can11"
R8_B = R8 / "can11_kp4" / "real" / "can11"
R8_TWINS = {"held_out": "can11-r8e", "retrospective": "can11-r18a"}
R8_TWIN_WHY = {
    "can11-r8e": "the adopted twin standing before round 8 was recorded (round-9 twin can11-r9c, 2026-11-17T11:02Z, names it 'the standing twin'); "
                 "A was recorded from 11:54Z, B from 12:14Z: it never saw either",
    "can11-r18a": "adopted 2026-11-18T03:57Z, after round 8; its family was fitted on round 8 (can11-r10a, 2026-11-17T12:56Z: 'gravity / inertia / "
                  "k=5 ripple re-fit on rounds 4-8 repeats (round8/can11_kp4 dtau fit)'), its offset-ripple law was checked on every CAN 11 run "
                  "to 2026-11-18 and it was judged on round 8 A's held-out runs: RETROSPECTIVE, never held-out for this pair",
}
NOV30_HOLDOUT = sorted(rlc.LADDER.glob("amb_pendulum_holdout_s*_ff_board_i_v2_hgi1_1130/runs/s*_can11_samples.npz"))


# ---------------------------------------------------------------------------------------------------------------- the results file
def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text()) if RESULTS.is_file() else {"schema": "robot_skills/tune-gains-heldout/1", "protocol": []}


def save_results(results: Mapping[str, Any]) -> None:
    RESULTS.write_text(json.dumps(rlc._jsonable(dict(results)), indent=1) + "\n")


def log_step(results: dict[str, Any], step: str, event: str) -> None:
    """Append to the protocol log and write the file NOW: the order on disk is the evidence that a prediction preceded its outcome."""

    results.setdefault("protocol", []).append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": step, "event": event})
    save_results(results)
    print(f"[{step}] {event}", flush=True)


def wait_for_peer(poll_s: float = 30.0) -> None:
    """Hold a replay batch while another agent's CAN 11 rehearsal (examples/tune_gains_can11.py) is alive: the host is short of memory."""

    while True:
        listing = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False).stdout.splitlines()
        alive = [line for line in listing if "tune_gains_can11" in line and str(os.getpid()) != line.split()[0]]
        if not alive:
            return
        print(f"waiting for {len(alive)} tune_gains_can11 process(es) to exit", flush=True)
        time.sleep(poll_s)


def ratio_row(predicted: float, real: float) -> dict[str, Any]:
    ok = bool(math.isfinite(predicted) and math.isfinite(real) and real > 0)
    return {"predicted": predicted, "real": real, "ratio": predicted / real if ok else math.nan, "within_20pct": rlc.within(predicted, real)}


# ======================================================================================================================== Test W
def _record(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "wrist_ab.json").read_text())


def _scored_ticks(record: Mapping[str, Any]) -> tuple[int, int]:
    marks = record["marks"]
    return int(marks[0]["tick_start"]), int(marks[-1]["tick_end"])


def runner_scores(record: Mapping[str, Any]) -> dict[str, Any]:
    """The runner's own score (wrist_ab_metrics): J over all four joints, J over the three wrist joints, per joint tracking RMS / J / roughness."""

    per = record["score"]["per_joint"]
    joints = {j: {"tracking_rms_deg": per[j]["tracking_rms_deg_mean"], "J": per[j]["J_mean"], "roughness_deg_s": per[j]["roughness_mean"],
                  "p95_deg": per[j]["p95_deg_mean"], "settle_err_deg": per[j]["settle_err_deg_mean"]} for j in per}
    return {"J": record["score"]["J"], "J_wrist": float(np.mean([joints[j]["J"] for j in W_TUNED])), "joints": joints}


def w_archived_twin_prediction(r1: Mapping[str, Any], t1: Mapping[str, Any], t2: Mapping[str, Any]) -> dict[str, Any]:
    """The runner's twin (the deployed twin of record that gated each rung), archived BEFORE r2 ran: absolute, and scaled by r1's real
    (the ratio predictor real_logs_check.py 1a calls pred_scaled, committed in b992ce7 before this test was looked at)."""

    real1, twin1, twin2 = runner_scores(r1), runner_scores(t1), runner_scores(t2)
    out = {"source": {"r1_real": str(W_R1), "twin_at_r1": str(W_T1), "twin_at_r2": str(W_T2)},
           "twin_written_utc": {"at_r1": t1["started_utc"], "at_r2": t2["started_utc"]}, "twin_model": t2.get("twin"),
           "real_r1": real1, "twin_r1": twin1, "twin_r2": twin2, "predicted_r2": {}}
    for key in ("J", "J_wrist"):
        scaled = real1[key] * twin2[key] / twin1[key] if twin1[key] else math.nan
        out["predicted_r2"][key] = {"absolute": twin2[key], "scaled_by_r1": scaled}
    for joint in W_TUNED:
        a, b, r = twin1["joints"][joint]["tracking_rms_deg"], twin2["joints"][joint]["tracking_rms_deg"], real1["joints"][joint]["tracking_rms_deg"]
        out["predicted_r2"][joint] = {"absolute": b, "scaled_by_r1": r * b / a if a else math.nan}
    return out


def w_feedforward(r1: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """What the runner sent as feed-forward ("torque_ff model"): gravity at the reference + c tanh(qd_ref / 0.05). c per joint fitted on r1's
    scored ticks from ff_nm - tau_g (commanded values; the fit's correlation is reported)."""

    lo, hi = _scored_ticks(r1)
    out = {}
    for joint, data in r1["joints"].items():
        rows = [row for row in data["rows"] if lo <= row["tick"] < hi]
        extra = np.array([row["ff_nm"] - row["tau_g"] for row in rows])
        shape = np.tanh(np.array([row["qd_ref"] for row in rows]) / FF_BAND_RAD_S)
        moving = np.abs(shape) > 1e-6
        if not moving.any():
            out[joint] = {"coulomb_nm": 0.0, "corr": math.nan}
            continue
        c = float(np.dot(shape[moving], extra[moving]) / np.dot(shape[moving], shape[moving]))
        out[joint] = {"coulomb_nm": c, "band_rad_s": FF_BAND_RAD_S, "corr": float(np.corrcoef(shape[moving], extra[moving])[0, 1])}
    return out


def w_gains_board(record: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Per joint the board-unit kp / kd the run commanded: the as-found config x the per-command scales (arguments.kp_scale / kd_scale)."""

    args = record["arguments"]
    out = {}
    for index, (joint, (_, can)) in enumerate(W_JOINTS.items()):
        found = record["gains"][str(can)]["as_found"]
        out[joint] = {"kp": found["servo.pid_position.kp"] * args["kp_scale"][index], "kd": found["servo.pid_position.kd"] * args["kd_scale"][index],
                      "ki": found["servo.pid_position.ki"], "ilimit": found["servo.pid_position.ilimit"],
                      "kp_scale": args["kp_scale"][index], "kd_scale": args["kd_scale"][index], "can_id": can}
    return out


def w_only_kpkd(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> dict[str, Any]:
    """Does r1 -> r2 change ONLY kp / kd? Plan bytes, every record key that differs (rows aside), the commanded channels tick by tick."""

    import hashlib

    plans = {name: hashlib.sha256((folder / "plan.json").read_bytes()).hexdigest() for name, folder in (("r1", W_R1), ("r2", W_R2))}

    def diffs(x, y, path="") -> list[str]:
        if type(x) is not type(y):
            return [f"{path}: type"]
        if isinstance(x, dict):
            return [d for k in sorted(set(x) | set(y)) for d in (diffs(x.get(k), y.get(k), f"{path}/{k}") if k in x and k in y else [f"{path}/{k}: missing"])]
        if isinstance(x, list):
            return [f"{path}: length {len(x)} vs {len(y)}"] if len(x) != len(y) else [d for i, (u, v) in enumerate(zip(x, y)) for d in diffs(u, v, f"{path}[{i}]")]
        return [] if x == y else [f"{path}: {str(x)[:80]} | {str(y)[:80]}"]

    keys = {k: diffs(r1[k], r2[k], k) for k in r1 if k not in ("joints", "moves", "score", "score_sim", "lock", "started_utc", "ended_utc", "videos", "tap",
                                                                  "late_ticks", "final", "bus", "coverage", "marks", "sim", "rest_deg", "approach")}
    lo1, hi1 = _scored_ticks(r1)
    lo2, hi2 = _scored_ticks(r2)
    channels = {}
    for joint in r1["joints"]:
        a = {row["tick"]: row for row in r1["joints"][joint]["rows"]}
        b = {row["tick"]: row for row in r2["joints"][joint]["rows"]}
        n = min(hi1 - lo1, hi2 - lo2)
        cell = {}
        for column in ("q_ref", "qd_ref", "qdd_ref", "q_target", "qd_target", "ff_nm", "tau_g"):
            d = np.array([abs(a[lo1 + k][column] - b[lo2 + k][column]) for k in range(n) if lo1 + k in a and lo2 + k in b])
            cell[column] = {"ticks": int(d.size), "identical": int(np.sum(d == 0)), "max_abs": float(d.max()) if d.size else math.nan}
        channels[joint] = cell
    commanded = ("q_ref", "qd_ref", "qdd_ref", "q_target", "qd_target", "ff_nm")
    identical = all(channels[j][c]["identical"] == channels[j][c]["ticks"] > 0 for j in channels for c in commanded)
    return {"plan_sha256": plans, "plan_bytes_identical": plans["r1"] == plans["r2"],
            "record_differences": {k: v for k, v in keys.items() if v},
            "scored_ticks": {"r1": [lo1, hi1], "r2": [lo2, hi2]}, "channels": channels, "commanded_channels_bit_identical": identical,
            "rest_deg": {"r1": r1["rest_deg"], "r2": r2["rest_deg"]},
            "verdict": ("only kp / kd changed in what was commanded: plan bytes identical; the record's 'plan' differs only in plan/file (its own "
                        "path) and 'gravity' only in relation.*.kp_nm_per_deg / spring_slope_deg_per_nm, which the runner DERIVES from the kp it "
                        "sent (kp x scale / 360) - a report of the gain, not an input; q_ref / qd_ref / qdd_ref / q_target / qd_target / ff_nm are "
                        "bit-identical on every scored tick; tau_g (gravity at the MEASURED pose, a diagnostic) differs by <= 0.004 N.m. Not "
                        "controlled: the start pose (rest differs <= 0.017 deg) and 38 s of time between the runs")
            if identical and plans["r1"] == plans["r2"] else "NOT only kp / kd: see record_differences / channels"}


# ------------------------------------------------------------------------------------------------- Test W: PID tuna's full-arm twin
def pt_tree(cache: Path) -> Path:
    """bam_pid_tunning as it was at PT_COMMIT, extracted once (git archive; read-only on bam_ws)."""

    root = cache / f"bam_pid_tunning_{PT_COMMIT}"
    tree = root / PT_SUBTREE
    if not (tree / "src" / "bam_pid_tunning" / "plants" / "bam_fb_v2.py").is_file():
        root.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", "/home/bam/bam_ws", "archive", PT_COMMIT, PT_SUBTREE], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
    return tree


def w_arm_twin(cache: Path, evidence: Path, sets: Mapping[str, Mapping[str, Mapping[str, float]]], ff: Mapping[str, Mapping[str, float]], *,
               twin: bool, tag: str) -> dict[str, Any]:
    """Run the worker under bam_pid_tunning's venv: the evidence's own synchronized reference replayed on the m9 full-arm twin under each
    gain set (``twin``), or only the real evidence scored with the same scorer (``twin=False``). Memory-capped by the caller's scope."""

    tree = pt_tree(cache)
    work = cache / "wrist_work"
    work.mkdir(parents=True, exist_ok=True)
    ledger = work / "ledger.jsonl"
    if not ledger.is_file():  # WHY a copy: tiers.Ledger opens its file for append; the archive stays untouched
        ledger.write_bytes(PT_LEDGER.read_bytes())
    spec = {"tree": str(tree), "evidence": str(evidence / "wrist_ab.json"), "sets": sets, "ff": ff, "label": PT_LABEL, "work": str(work),
            "ledger": str(ledger), "twin": twin}
    spec_path, out_path = work / f"spec_{tag}.json", work / f"out_{tag}.json"
    spec_path.write_text(json.dumps(spec))
    if twin:
        wait_for_peer()
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env.update({"PYTHONPATH": f"{tree / 'src'}:{tree / 'docs'}", "PYTHONDONTWRITEBYTECODE": "1", "MUJOCO_GL": "egl", "OPENBLAS_NUM_THREADS": "1",
                "BAM_LANE_NO_DEVICES": "1"})
    began = time.perf_counter()
    subprocess.run([str(PT_PY), str(Path(__file__).resolve()), "_wrist-arm-worker", str(spec_path), str(out_path)], env=env, check=True)
    result = json.loads(out_path.read_text())
    result["wall_s"] = time.perf_counter() - began
    return result


def _wrist_arm_worker(spec_path: str, out_path: str) -> int:
    """(bam_pid_tunning's venv) docs/wrist_ab_replay.py's replay at PT_COMMIT with the sets given, the runner's feed-forward (the twin's own
    static gravity + the logged Coulomb term) and the runner's own four scored moves; writes nothing outside the spec's work dir."""

    from dataclasses import replace

    spec = json.loads(Path(spec_path).read_text())
    import full_arm_tiers as tiers_cli
    from wrist_ab_replay import read_evidence, score
    from wrist_ab_sim import WRIST

    from bam_pid_tunning import tiers
    from bam_pid_tunning.plants import bam_fb_v2 as fb
    from bam_pid_tunning.types import Controller, Feedforward, Gains, Tape

    work = Path(spec["work"])
    document = json.loads(Path(spec["evidence"]).read_text())
    real = read_evidence(Path(spec["evidence"]))
    wrist = [fb.BY_ROLE[role] for role in WRIST if fb.BY_ROLE[role].can_id in real]
    # the runner's four scored moves (its marks), in the evidence's own clock (t from the first kept row of the first wrist joint)
    first = document["joints"][wrist[0].joint]["rows"]
    kept = [row for row in first if row.get("mode", 10) == 10 and not row.get("fault")]
    t_of = {row["tick"]: float(row["t"]) - float(kept[0]["t"]) for row in kept}
    moves = [(t_of[m["tick_start"]], t_of[m["motion_end_tick"]], t_of[m["tick_end"] - 1]) for m in document["marks"]]

    def summary(per_can: Mapping[str, Any]) -> dict[str, Any]:
        out = {}
        for d in wrist:
            rows = per_can[str(d.can_id)].get("moves") or []
            out[d.joint] = {"J": per_can[str(d.can_id)].get("J", math.nan), "tracking_rms_deg": float(np.mean([r["rms_deg"] for r in rows])) if rows else math.nan,
                            "roughness_deg_s": float(np.mean([r["roughness_deg_s"] for r in rows])) if rows else math.nan, "moves": rows}
        finite = [v["J"] for v in out.values() if math.isfinite(v["J"])]
        return {"joints": out, "J": float(np.mean(finite)) if len(finite) == len(out) else math.nan,
                "J_wrist": float(np.mean([out[j]["J"] for j in ("revolute_11", "revolute_14", "revolute_17")]))}

    result = {"evidence": spec["evidence"], "moves_s": moves, "real": summary({str(d.can_id): score(real[d.can_id]["t"], real[d.can_id]["q"], real[d.can_id]["q_ref"],
                                                                                                         real[d.can_id]["qd"], real[d.can_id]["qd_ref"], real[d.can_id]["tau"],
                                                                                                         real[d.can_id]["cap"], moves) for d in wrist})}
    if spec["twin"]:
        ledger = tiers.Ledger(Path(spec["ledger"]))
        drives = tiers_cli.drives_for(spec["label"], ledger, work)
        home_deg = dict(fb.HOME_DEG)
        for d in wrist:
            home_deg[d.joint] = math.degrees(float(real[d.can_id]["q_ref"][0]))
        full = fb.full_arm(work / f"arm_{spec['label']}", drives=drives, label=spec["label"], home_deg=home_deg)
        joints = []
        for servo in full.arm.joints:
            data = real.get(servo.can_id)
            if data is None:
                joints.append(servo)
                continue
            span = float(np.max(np.abs(data["q_ref"] - data["q_ref"][0]))) + 0.1
            speed = float(np.max(np.abs(data["qd_ref"]))) * 1.5 + 0.5
            cap = data["cap"] if math.isfinite(data["cap"]) else servo.torque_limit_nm
            joints.append(replace(servo, torque_limit_nm=cap, envelope=replace(servo.envelope, travel_rad=span, max_speed_rad_s=speed, max_torque_nm=cap,
                                                                               gain_scale_range=(1e-3, 1e3), kd_scale_range=(1e-3, 1e3))))
        full = replace(full, arm=replace(full.arm, joints=tuple(joints)))
        tapes = {d.joint: Tape(name=f"{Path(spec['evidence']).parent.name}#{d.can_id}", kind="samples", motion_class="ab",
                               legs=tuple((float(a), float(b - real[d.can_id]["q_ref"][0]), float(c))
                                          for a, b, c in zip(real[d.can_id]["t"], real[d.can_id]["q_ref"], real[d.can_id]["qd_ref"])))
                 for d in wrist}
        result["model_version"] = full.version
        result["drives"] = fb.truth_table(drives)
        result["twin"] = {}
        for name, by_joint in spec["sets"].items():
            sim = full.sim(static_model_feedforward=True)  # the runner's torque_ff "model": the model's gravity at the reference ...
            controllers = {}
            for servo in full.arm.joints:
                gains = by_joint.get(servo.name)
                if gains is None:
                    controllers[servo.name] = servo.as_found
                    continue
                coulomb = spec["ff"].get(servo.name, {})  # ... + the Coulomb term it logged
                controllers[servo.name] = Controller(Gains.from_moteus(gains["kp"], gains["kd"]),
                                                     Feedforward(coulomb_nm=coulomb.get("coulomb_nm", 0.0), band_rad_s=coulomb.get("band_rad_s", 0.05)), label=name)
            controllers = tiers_cli.without_box_gravity(controllers)
            traces = sim.run_arm(tapes, controllers)
            per_can = {}
            for d in wrist:
                w = traces[d.joint].window()
                ts = w.t - w.t[0]
                per_can[str(d.can_id)] = (score(ts, w.q - w.q[0] + real[d.can_id]["q_ref"][0], w.q_target - w.q_target[0] + real[d.can_id]["q_ref"][0],
                                                w.qd, w.qd_target, w.tau_nm, w.torque_cap_nm, moves)
                                          if traces[d.joint].complete else {"J": math.nan, "reason": traces[d.joint].reason})
            result["twin"][name] = summary(per_can)
    Path(out_path).write_text(json.dumps(result, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    return 0


# ------------------------------------------------------------------------------------------------------ Test W: the selector
def _ledger_priors() -> dict[str, Any]:
    """Per joint the newest ledger posterior that real rows stand behind (full_arm_tiers.drives_for's own rule) as a pidtuna PlantModel."""

    from pidtuna.types import PlantModel

    out = {}
    for line in PT_LEDGER.read_text().splitlines():
        row = json.loads(line)
        if row.get("joint") and (row.get("measured_rows") or 0) > 0 and row.get("posterior"):
            p = row["posterior"]
            out[row["joint"]] = PlantModel(inertia_kg_m2=p["inertia_kg_m2"], viscous_nm_s_rad=max(0.0, p["viscous_nm_s_rad"]), coulomb_nm=p["coulomb_nm"],
                                           gravity_sin_nm=p.get("gravity_sin_nm", 0.0), gravity_cos_nm=p.get("gravity_cos_nm", 0.0),
                                           band_rad_s=p.get("band_rad_s", 0.01), source=f"PID tuna ledger posterior ({p.get('source', '')})")
    return out


def _wrist_trace(record: Mapping[str, Any], joint: str, gains_si, ff, *, pre_s: float = 0.5):
    """r1 or r2's rows of one joint as a pidtuna Trace over the scored ticks (with ``pre_s`` of the hold before as the prelude)."""

    from pidtuna.types import Controller, Tape, Trace

    lo, hi = _scored_ticks(record)
    rows = [row for row in record["joints"][joint]["rows"] if lo - int(round(pre_s * 50)) <= row["tick"] < hi and row.get("mode", 10) == 10 and not row.get("fault")]
    t = np.array([row["t"] for row in rows]) - rows[0]["t"]
    col = lambda name: np.array([row[name] for row in rows], float)  # noqa: E731
    q_ref, qd_ref = col("q_ref"), col("qd_ref")
    tape = Tape(name=f"{joint} wrist_ab", kind="samples", motion_class="wrist_ab", legs=tuple(zip(t.tolist(), (q_ref - q_ref[0]).tolist(), qd_ref.tolist())))
    return Trace(tape=tape, controller=Controller(gains_si, ff, label="logged"), t=t, q=col("q"), qd=col("qd"), tau_nm=col("tau"), q_target=q_ref,
                 qd_target=qd_ref, tau_ff_nm=col("ff_nm"), torque_cap_nm=float(record["joints"][joint]["cap_nm"]), prelude_s=pre_s,
                 source=str(record.get("arguments", {}).get("out")))


def w_selector(r1: Mapping[str, Any], gains1: Mapping[str, Any], gains2: Mapping[str, Any], ff: Mapping[str, Any]) -> dict[str, Any]:
    """robot_skills' deployed stage (propose = pidtuna fine_tune, twin = twin_of: a ServoSim of the GIVEN priors, never the re-identified model)
    per wrist joint on r1's logs; plus that same fixed twin played at r2's gains on r1's tape (a single-joint prediction of r2)."""

    sys.path[:0] = [str(rlc.PIDTUNA_SRC), str(ROBOT_SKILLS_SRC)]
    from pidtuna import gains as gainlib
    from pidtuna.analytic import LoopModel
    from pidtuna.plant import run_many
    from pidtuna.score import score
    from pidtuna.types import Controller, Envelope, Feedforward, Gains, Objective, Servo
    from robot_skills.skills.tune_gains.deployed import propose, twin_of

    priors = _ledger_priors()
    out = {"code": {"robot_skills": "skills/tune_gains/deployed.py @ 8c319e0 (propose, twin_of)", "pidtuna": str(rlc.PIDTUNA_SRC)}, "joints": {}}
    for joint in W_TUNED:
        role, can = W_JOINTS[joint]
        model = priors[joint]
        g1 = Gains.from_moteus(gains1[joint]["kp"], gains1[joint]["kd"])
        g2 = Gains.from_moteus(gains2[joint]["kp"], gains2[joint]["kd"])
        feed = Feedforward(coulomb_nm=ff[joint]["coulomb_nm"], band_rad_s=FF_BAND_RAD_S, gravity_sin_nm=model.gravity_sin_nm, gravity_cos_nm=model.gravity_cos_nm)
        log = _wrist_trace(r1, joint, g1, feed)
        cap = log.torque_cap_nm
        loop = LoopModel(delay_s=0.00025, torque_bandwidth_hz=200.0, velocity_filter_hz=400.0, loop_hz=4000.0, velocity_noise_rad_s=0.002,
                         position_quantum_rad=2 * math.pi / 163840.0, torque_cap_nm=cap)  # bam_fb_v2.GIM_LOOP at PT_COMMIT
        envelope = Envelope(travel_rad=float(np.ptp(log.q_target)) + 0.1, max_speed_rad_s=float(np.max(np.abs(log.qd_target))) * 1.5 + 0.5, max_torque_nm=cap,
                            origin_rad=float(log.q_target[0]))
        servo = Servo(name=f"{role} (CAN {can})", gains=g1, envelope=envelope, torque_limit_nm=cap, command_rate_hz=50.0, can_id=can, priors=model,
                      feedforward=feed, loop=loop)
        twin = twin_of(servo)
        proposal = propose(servo, g1, [log], twin, Objective(), feedforward=feed)
        wn1, z1 = gainlib.bandwidth_of(g1, model)
        wn2, z2 = gainlib.bandwidth_of(g2, model)
        wnp, zp = gainlib.bandwidth_of(proposal.proposed, model)
        plant = twin(None)
        at_r2, = run_many(plant, [(log.tape, Controller(g2, feed, label="r2 gains"))])
        at_r1 = proposal.twin_deployed
        s_r2 = score([at_r2])
        board = lambda g: {"kp": g.kp * rlc.TAU, "kd": g.kd * rlc.TAU}  # noqa: E731
        out["joints"][joint] = {
            "role": role, "priors": dataclasses.asdict(model), "deployed_r1_board": board(g1), "r2_board": board(g2),
            "deployed_wn_zeta": [wn1, z1], "r2_wn_zeta": [wn2, z2], "r2_step": {"wn_ratio": wn2 / wn1, "zeta_change": z2 - z1, "kp_ratio": g2.kp / g1.kp, "kd_ratio": g2.kd / g1.kd},
            "proposed_board": board(proposal.proposed), "proposed_wn_zeta": [wnp, zp], "changes": bool(proposal.changes),
            "step": {"wn_ratio": wnp / wn1, "zeta_change": zp - z1, "kp_ratio": proposal.proposed.kp / g1.kp, "kd_ratio": proposal.proposed.kd / g1.kd},
            "predicted_cost_ratio": proposal.predicted_gain, "fidelity": proposal.fidelity, "notes": list(proposal.notes),
            "logged_r1": {"tracking_rms_deg": proposal.logged.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": proposal.logged.stop_p90_mrad * DEG / 1e3},
            "twin_r1": {"tracking_rms_deg": at_r1.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": at_r1.stop_p90_mrad * DEG / 1e3},
            "twin_proposed": {"tracking_rms_deg": proposal.twin_proposed.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": proposal.twin_proposed.stop_p90_mrad * DEG / 1e3},
            "twin_at_r2_gains": {"tracking_rms_deg": s_r2.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": s_r2.stop_p90_mrad * DEG / 1e3},
            "candidates": [{"label": row["label"], "board": board(row["gains"]), "cost_ratio": row["cost"] / max(1e-12, rlc_cost_ref(proposal)),
                            "rejected": row["rejected"], "tracking_rms_deg": row["score"].tracking_rms_mrad * DEG / 1e3} for row in proposal.candidates],
        }
    return out


def rlc_cost_ref(proposal) -> float:
    from pidtuna.tune import cost
    from pidtuna.types import Objective

    return cost(proposal.twin_deployed, proposal.twin_deployed, Objective())


def w_score_selector_on_r2(r2: Mapping[str, Any], gains2: Mapping[str, Any], ff: Mapping[str, Any]) -> dict[str, Any]:
    """r2's real tracking RMS / stop p90 per joint with pidtuna's scorer on the same window the selector saw on r1 (loaded AFTER predicting)."""

    from pidtuna.score import score
    from pidtuna.types import Feedforward, Gains

    out = {}
    for joint in W_TUNED:
        g2 = Gains.from_moteus(gains2[joint]["kp"], gains2[joint]["kd"])
        s = score([_wrist_trace(r2, joint, g2, Feedforward(coulomb_nm=ff[joint]["coulomb_nm"], band_rad_s=FF_BAND_RAD_S))])
        out[joint] = {"tracking_rms_deg": s.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": s.stop_p90_mrad * DEG / 1e3}
    return out


def selector_choice_line(selector: Mapping[str, Any], real_r2: Mapping[str, Any]) -> str:
    """One line: what the deployed-stage selector chose on each wrist joint from r1's logs, next to what r2's real run then showed."""

    parts, lifted = [], []
    for joint in W_TUNED:
        sel = selector["joints"][joint]
        role = W_JOINTS[joint][0]
        choice = ("STAY" if not sel["changes"] else f"step to kp {sel['proposed_board']['kp']:.0f} / kd {sel['proposed_board']['kd']:.2f}")
        parts.append(f"{role} {choice} at kp {sel['deployed_r1_board']['kp']:.1f} / kd {sel['deployed_r1_board']['kd']:.3f} (predicted cost ratio "
                     f"{sel['predicted_cost_ratio']:.2f}, twin {100 * sel['fidelity']:.0f} % off r1's tracking)")
        ok = [c for c in sel["candidates"] if not c["rejected"]]
        best = min(ok, key=lambda c: c["cost_ratio"]) if ok else None
        if best:
            lifted.append(f"{role} {best['label']} = kp {best['board']['kp']:.0f} / kd {best['board']['kd']:.2f} x{best['cost_ratio']:.2f}")
        real = real_r2[joint]["tracking_rms_deg"] / sel["logged_r1"]["tracking_rms_deg"] - 1.0
        parts[-1] += f"; r2 real (kp x{sel['r2_step']['kp_ratio']:.2f}, kd x{sel['r2_step']['kd_ratio']:.2f}) tracking {100 * real:+.0f} %"
    return ("Selector on r1's logs: " + " | ".join(parts) + ". Binding gate on all three: twin fidelity (> 30 %). With that gate lifted, its cheapest "
            "admissible step (twin-only, never flown): " + "; ".join(lifted) + ".")


def test_w(cache: Path, workers: int) -> dict[str, Any]:
    results = load_results()
    w = results.setdefault("test_W", {})
    w["data"] = {"r1": {"run": str(W_R1), "started_utc": None}, "r2": {"run": str(W_R2), "started_utc": W_R2_START_UTC},
                 "runner_twin_r1": str(W_T1), "runner_twin_r2": str(W_T2), "model": {"pid_tuna_code": f"bam_ws {PT_COMMIT} ({PT_SUBTREE})",
                 "pid_tuna_ledger": str(PT_LEDGER), "ledger_last_written": "2026-11-13T20:07:40Z", "label": PT_LABEL}}
    r1, t1, t2 = _record(W_R1), _record(W_T1), _record(W_T2)
    w["data"]["r1"]["started_utc"] = r1["started_utc"]
    gains1 = w_gains_board(r1)
    ff = w_feedforward(r1)
    w["feedforward_from_r1"] = ff
    # ---- predictions (only r1 and what existed before 09:09:20Z)
    w["held_out"] = {"what": "chosen and computed from data before 2026-11-14T09:09:20Z only (r1's log, twins archived before r2, PID tuna's twin "
                             "as of 3871fecc8 + its ledger of 2026-11-13); scored on r2"}
    w["held_out"]["runner_twin"] = w_archived_twin_prediction(r1, t1, t2)
    # r2's gains are its run ARGUMENTS (the scales it would send) - read from the r2 twin's arguments, archived before r2 ran
    gains2 = w_gains_board(t2)
    w["gains_board"] = {"r1": gains1, "r2": gains2, "source_r2": "the r2 twin's arguments (archived 09:09:17Z, identical scales to r2's)"}
    log_step(results, "W", "runner-twin predictions of r2 written (archived twin runs at 09:08:38Z / 09:09:17Z; r2 not loaded by this script)")
    sets = {"r1": {j: {"kp": gains1[j]["kp"], "kd": gains1[j]["kd"]} for j in W_JOINTS}, "r2": {j: {"kp": gains2[j]["kp"], "kd": gains2[j]["kd"]} for j in W_JOINTS}}
    arm = w_arm_twin(cache, W_R1, sets, ff, twin=True, tag="r1")
    pred = {}
    for key in ("J", "J_wrist"):
        pred[key] = {"absolute": arm["twin"]["r2"][key], "scaled_by_r1": arm["real"][key] * arm["twin"]["r2"][key] / arm["twin"]["r1"][key]}
    for joint in W_TUNED:
        a, b = arm["twin"]["r1"]["joints"][joint]["tracking_rms_deg"], arm["twin"]["r2"]["joints"][joint]["tracking_rms_deg"]
        pred[joint] = {"absolute": b, "scaled_by_r1": arm["real"]["joints"][joint]["tracking_rms_deg"] * b / a}
    w["held_out"]["pid_tuna_m9"] = {"model_version": arm.get("model_version"), "drives": arm.get("drives"), "wall_s": arm.get("wall_s"),
                                    "scorer": "bam_pid_tunning docs/wrist_ab_replay.score at 3871fecc8 on the runner's four scored moves",
                                    "real_r1_same_scorer": arm["real"], "twin_r1": arm["twin"]["r1"], "twin_r2": arm["twin"]["r2"], "predicted_r2": pred}
    log_step(results, "W", "PID tuna m9 replay of r1's commands at r1 and r2 gains written (r2 not loaded)")
    w["held_out"]["selector"] = w_selector(r1, gains1, gains2, ff)
    log_step(results, "W", "deployed-stage selector on r1 written (r2 not loaded)")
    # ---- outcomes: r2 loaded only now
    r2 = _record(W_R2)
    log_step(results, "W", "r2 loaded")
    w["only_kpkd"] = w_only_kpkd(r1, r2)
    real2 = runner_scores(r2)
    real2_same = w_arm_twin(cache, W_R2, sets, ff, twin=False, tag="r2_real")["real"]
    selector_real = w_score_selector_on_r2(r2, gains2, ff)
    rt = w["held_out"]["runner_twin"]["predicted_r2"]
    pt = w["held_out"]["pid_tuna_m9"]["predicted_r2"]
    scored = {"runner_twin": {}, "pid_tuna_m9": {}, "selector_twin": {}}
    for key in ("J", "J_wrist"):
        scored["runner_twin"][key] = {kind: ratio_row(rt[key][kind], real2[key]) for kind in ("absolute", "scaled_by_r1")}
        scored["pid_tuna_m9"][key] = {kind: ratio_row(pt[key][kind], real2_same[key]) for kind in ("absolute", "scaled_by_r1")}
    for joint in W_TUNED:
        scored["runner_twin"][joint] = {kind: ratio_row(rt[joint][kind], real2["joints"][joint]["tracking_rms_deg"]) for kind in ("absolute", "scaled_by_r1")}
        scored["pid_tuna_m9"][joint] = {kind: ratio_row(pt[joint][kind], real2_same["joints"][joint]["tracking_rms_deg"]) for kind in ("absolute", "scaled_by_r1")}
        sel = w["held_out"]["selector"]["joints"][joint]
        logged1 = sel["logged_r1"]["tracking_rms_deg"]
        scaled = logged1 * sel["twin_at_r2_gains"]["tracking_rms_deg"] / sel["twin_r1"]["tracking_rms_deg"]
        scored["selector_twin"][joint] = {"absolute": ratio_row(sel["twin_at_r2_gains"]["tracking_rms_deg"], selector_real[joint]["tracking_rms_deg"]),
                                          "scaled_by_r1": ratio_row(scaled, selector_real[joint]["tracking_rms_deg"]),
                                          "direction": {"selector_step": sel["step"], "r2_step": sel["r2_step"],
                                                        "selector_moves_kp_up": sel["step"]["kp_ratio"] > 1.0 + 1e-9,
                                                        "real_r1_to_r2_tracking_change": selector_real[joint]["tracking_rms_deg"] / logged1 - 1.0,
                                                        "twin_r1_to_proposed_change": sel["twin_proposed"]["tracking_rms_deg"] / sel["twin_r1"]["tracking_rms_deg"] - 1.0}}
    w["held_out"]["scored_on_r2"] = scored
    w["selector_choice"] = selector_choice_line(w["held_out"]["selector"], selector_real)
    w["real_r2"] = {"runner_score": real2, "same_scorer_as_pid_tuna": real2_same, "pidtuna_score_selector_window": selector_real}
    w["real_r1"] = {"runner_score": runner_scores(r1)}
    w["retrospective"] = {"what": "numbers chosen or read with r2 in view - none are fitted to r2 here; this field holds only the r1 -> r2 REAL change "
                                  "(the outcome itself) for reference",
                          "real_change_J": real2["J"] / runner_scores(r1)["J"] - 1.0,
                          "real_change_tracking": {j: real2["joints"][j]["tracking_rms_deg"] / runner_scores(r1)["joints"][j]["tracking_rms_deg"] - 1.0 for j in W_TUNED}}
    log_step(results, "W", "scored on r2")
    results["test_W"] = w
    save_results(results)
    return w


# ======================================================================================================================== Test C
def r8_runs(folder: Path) -> list[Path]:
    return sorted((folder / "runs").glob("s*_can11_waypoints.npz"))


def r8_group(npz: Path) -> str:
    schedule = json.loads(npz.with_suffix(".json").read_text()).get("schedule") or {}
    return str(schedule.get("trajectory") or "?").removeprefix("can11_")


def r8_commands_check(a_runs: Sequence[Path], b_runs: Sequence[Path]) -> dict[str, Any]:
    """A vs B: the board configs (whole dump, key by key), the session plans, every run's args, and the COMMANDED channels only (B's measured
    q / qd / tau are not read here)."""

    cfg_a, cfg_b = rlc.read_board_config(R8_A / "board_configs" / "can11.cfg"), rlc.read_board_config(R8_B / "board_configs" / "can11.cfg")
    same = lambda x, y: x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))  # noqa: E731 - NaN == NaN here
    config_diff = {k: [cfg_a.get(k), cfg_b.get(k)] for k in sorted(set(cfg_a) | set(cfg_b)) if not same(cfg_a.get(k), cfg_b.get(k))}
    sa, sb = json.loads((R8_A / "session.json").read_text()), json.loads((R8_B / "session.json").read_text())
    plan_diff = sorted({key for sa_step, sb_step in zip(sa["plan"]["steps"], sb["plan"]["steps"]) for key in set(sa_step) | set(sb_step)
                        if sa_step.get(key) != sb_step.get(key)})
    args, cmd = {}, {c: 0.0 for c in ("q_target", "qd_target", "ff_model_nm", "ilimit_scale_cmd")}
    rows_equal = 0
    for pa, pb in zip(a_runs, b_runs):
        ma, mb = json.loads(pa.with_suffix(".json").read_text()), json.loads(pb.with_suffix(".json").read_text())
        for k in set(ma.get("args") or {}) | set(mb.get("args") or {}):
            if (ma.get("args") or {}).get(k) != (mb.get("args") or {}).get(k):
                args.setdefault(k, 0)
                args[k] += 1
        with np.load(pa) as za, np.load(pb) as zb:
            n = min(za["t"].size, zb["t"].size)
            rows_equal += int(za["t"].size == zb["t"].size)
            for c in cmd:
                cmd[c] = max(cmd[c], float(np.nanmax(np.abs(za[c][:n] - zb[c][:n]))))
    return {"board_config_differences": config_diff, "session_plan_step_keys_that_differ": plan_diff, "runner_git_head": [sa["git_head"], sb["git_head"]],
            "session_wall": {"A": [sa["start_wall"], sa["end_wall"]], "B": [sb["start_wall"], sb["end_wall"]]},
            "run_args_that_differ (count of runs)": args, "runs": [len(a_runs), len(b_runs)], "same_row_count_runs": rows_equal,
            "commanded_max_abs_difference": {**cmd, "q_target_deg": cmd["q_target"] * DEG},
            "order": "A 2026-11-17T11:54-12:00Z then B 12:14-12:20Z, one session each, NOT interleaved (drift / temperature between them is not controlled)"}


def c1_round8(cache: Path, workers: int, results: dict[str, Any]) -> dict[str, Any]:
    a_runs, b_runs = r8_runs(R8_A), r8_runs(R8_B)
    c1 = {"data": {"A": str(R8_A), "B": str(R8_B)}, "twins": {kind: {"name": name, "why": R8_TWIN_WHY[name]} for kind, name in R8_TWINS.items()}}
    c1["only_kpkd"] = r8_commands_check(a_runs, b_runs)
    board_b = {k: rlc.read_board_config(R8_B / "board_configs" / "can11.cfg")[f"servo.pid_position.{k}"] for k in ("kp", "kd")}  # config, not outcomes
    c1["board_B_override"] = board_b
    logs_a = rlc.load_pendulum_logs(a_runs, group="round 8", level="A")
    groups = sorted({r8_group(p) for p in a_runs})
    specs, index = [], []
    for kind, twin in R8_TWINS.items():
        for log, path in zip(logs_a, a_runs):
            specs += [rlc.twin_spec(path, twin=twin, tag=f"{twin} at A on A"), rlc.twin_spec(path, board=board_b, twin=twin, tag=f"{twin} at B on A")]
            index += [(kind, "twin_A", log, r8_group(path)), (kind, "pred_B", log, r8_group(path))]
    wait_for_peer()
    replays = rlc.run_twin_jobs(specs, cache, workers)
    traces: dict[tuple[str, str, str], list] = {}
    for (kind, what, log, group), result in zip(index, replays):
        trace = rlc.twin_trace(log, result, label=what)
        traces.setdefault((kind, what, group), []).append(trace)
        traces.setdefault((kind, what, "pooled"), []).append(trace)
    real_a = {group: [rlc._trace(log) for log, p in zip(logs_a, a_runs) if r8_group(p) == group] for group in groups}
    real_a["pooled"] = [rlc._trace(log) for log in logs_a]
    pred = {}
    for kind in R8_TWINS:
        pred[kind] = {}
        for group in [*groups, "pooled"]:
            ra, ta, pb = rlc.metrics(real_a[group]), rlc.metrics(traces[(kind, "twin_A", group)]), rlc.metrics(traces[(kind, "pred_B", group)])
            pred[kind][group] = {"real_A": rlc._public(ra), "twin_A": rlc._public(ta), "pred_B": rlc._public(pb),
                                 "pred_B_rms_deg": pb["rms_deg"], "pred_B_scaled_rms_deg": ra["rms_deg"] * pb["rms_deg"] / ta["rms_deg"],
                                 "pred_B_stop_p90_deg": pb["stop_p90_deg"]}
    c1["predictions"] = pred
    results["test_C"]["C1_round8"] = c1
    log_step(results, "C1", f"predictions of B written for {list(R8_TWINS.values())} from A's {len(a_runs)} runs; B's measured q / qd / tau NOT yet loaded")
    # ---- outcomes
    logs_b = rlc.load_pendulum_logs(b_runs, group="round 8", level="B")
    log_step(results, "C1", "B's measured logs loaded")
    real_b = {group: [rlc._trace(log) for log, p in zip(logs_b, b_runs) if r8_group(p) == group] for group in groups}
    real_b["pooled"] = [rlc._trace(log) for log in logs_b]
    fidelity_specs = [rlc.twin_spec(path, twin=R8_TWINS["retrospective"], tag="r18a at B on B") for path in b_runs]
    fidelity_specs += [rlc.twin_spec(path, twin=R8_TWINS["held_out"], tag="r8e at B on B") for path in b_runs]
    wait_for_peer()
    fid = rlc.run_twin_jobs(fidelity_specs, cache, workers)
    n = len(b_runs)
    twin_b = {kind: [rlc.twin_trace(log, r, label="twin B on B") for log, r in zip(logs_b, fid[i * n : (i + 1) * n])] for i, kind in enumerate(("retrospective", "held_out"))}
    scored = {}
    for kind in R8_TWINS:
        scored[kind] = {}
        for group in [*groups, "pooled"]:
            rb = rlc.metrics(real_b[group])
            p = pred[kind][group]
            tb = rlc.metrics([t for t, path in zip(twin_b[kind], b_runs) if group == "pooled" or r8_group(path) == group])
            scored[kind][group] = {"real_B": rlc._public(rb), "twin_B_on_B": rlc._public(tb),
                                   "rms": ratio_row(p["pred_B_rms_deg"], rb["rms_deg"]), "rms_scaled_by_A": ratio_row(p["pred_B_scaled_rms_deg"], rb["rms_deg"]),
                                   "stop_p90": ratio_row(p["pred_B_stop_p90_deg"], rb["stop_p90_deg"]),
                                   "no_change_baseline": ratio_row(p["real_A"]["rms_deg"], rb["rms_deg"]),
                                   "real_change_rms": rb["rms_deg"] / p["real_A"]["rms_deg"] - 1.0, "predicted_change_rms": p["pred_B"]["rms_deg"] / p["twin_A"]["rms_deg"] - 1.0}
        scored[kind]["groups_within_20pct"] = sum(scored[kind][g]["rms"]["within_20pct"] for g in groups)
        scored[kind]["groups"] = len(groups)
    c1["scored"] = scored
    results["test_C"]["C1_round8"] = c1
    log_step(results, "C1", "scored on B")
    return c1


def r8_split(npz: Path) -> str:
    schedule = json.loads(npz.with_suffix(".json").read_text()).get("schedule") or {}
    return {"held_out": "held_out", "repeat": "repeat"}.get(str(schedule.get("split")), "return")


R8_SEEN_BY = {
    "can11-r8e": "nothing of round 8: adopted 2026-11-17T07:42:49Z (its file's time and adopted_utc), before A (11:54Z) and B (12:14Z); its document "
                 "references no round-8 run",
    "can11-r18a": {"A and B repeats (30 + 30)": "likely FITTED: r18a differs from r8e only in its k = 5 rotor ripple (cos / sin 0.0177 / 0.0788 N.m), "
                                                "within ~7 % of the r10 family's re-fit on 'rounds 4-8 repeats (round8/can11_kp4 dtau fit)' (r10a 0.0190 "
                                                "/ 0.0795); the h14a step between them is undocumented (UNCONFIRMED)",
                   "A designated held-out (12)": "SEEN in selection: r18a's own judging cards list round8/real/can11 s11 ... s83",
                   "B designated held-out (12)": "only through its offset-ripple law's provider check over every CAN 11 run to 2026-11-18 (a check, "
                                                 "not a fit) - UNCONFIRMED that nothing else used them",
                   "return (1 + 1)": "as the repeats (UNCONFIRMED)"},
    "selector": "none: C1 runs no selector (a twin prediction only); C2's selector saw only the 2026-11-30 logs",
}


def c1_regrade(cache: Path, workers: int, results: dict[str, Any]) -> dict[str, Any]:
    """Requested after review (2026-12-02): grade the round-8 prediction separately on the 12 designated held-out trajectories, the 30 repeats,
    the return, and all 43, with per-tape counts within +-20 % for RMS AND stop p90. The SAME cached replays as c1_round8: no model, board
    override or prediction changed; this only regroups what was already predicted and scored."""

    a_runs, b_runs = r8_runs(R8_A), r8_runs(R8_B)
    board_b = {k: rlc.read_board_config(R8_B / "board_configs" / "can11.cfg")[f"servo.pid_position.{k}"] for k in ("kp", "kd")}
    logs_a = rlc.load_pendulum_logs(a_runs, group="round 8", level="A")
    logs_b = rlc.load_pendulum_logs(b_runs, group="round 8", level="B")
    splits, tapes = [r8_split(p) for p in a_runs], [r8_group(p) for p in a_runs]
    if splits != [r8_split(p) for p in b_runs] or tapes != [r8_group(p) for p in b_runs]:
        raise SystemExit("round 8: A and B runs do not pair one to one by schedule")
    out = {"what": c1_regrade.__doc__.split("\n\n")[0].strip(), "seen_by": R8_SEEN_BY,
           "counts": {split: splits.count(split) for split in ("held_out", "repeat", "return")}}
    for kind, twin in R8_TWINS.items():
        specs = [rlc.twin_spec(path, board=board_b, twin=twin, tag=f"{twin} at B on A") for path in a_runs]
        specs += [rlc.twin_spec(path, twin=twin, tag=f"{twin} at A on A") for path in a_runs]
        replays = rlc.run_twin_jobs(specs, cache, workers)
        n = len(a_runs)
        pred = [rlc.twin_trace(log, r, label="pred B") for log, r in zip(logs_a, replays[:n])]
        twin_a = [rlc.twin_trace(log, r, label="twin A") for log, r in zip(logs_a, replays[n:])]
        real_a = [rlc._trace(log) for log in logs_a]
        real_b = [rlc._trace(log) for log in logs_b]
        cell = {}
        for subset, members in (("held_out (12 designated trajectories)", ("held_out",)), ("repeat (30)", ("repeat",)), ("return", ("return",)),
                                ("all 43", ("held_out", "repeat", "return"))):
            index = [i for i, split in enumerate(splits) if split in members]
            pick = lambda traces: [traces[i] for i in index]  # noqa: E731
            p, rb, ra, ta = (rlc.metrics(pick(x)) for x in (pred, real_b, real_a, twin_a))
            per_tape = {}
            for tape in sorted({tapes[i] for i in index}):
                own = [i for i in index if tapes[i] == tape]
                pt, rt = rlc.metrics([pred[i] for i in own]), rlc.metrics([real_b[i] for i in own])
                per_tape[tape] = {"runs": len(own), "rms": ratio_row(pt["rms_deg"], rt["rms_deg"]), "stop_p90": ratio_row(pt["stop_p90_deg"], rt["stop_p90_deg"])}
            cell[subset] = {"runs": len(index), "pooled_rms": ratio_row(p["rms_deg"], rb["rms_deg"]),
                            "pooled_rms_scaled_by_A": ratio_row(ra["rms_deg"] * p["rms_deg"] / ta["rms_deg"], rb["rms_deg"]),
                            "pooled_stop_p90": ratio_row(p["stop_p90_deg"], rb["stop_p90_deg"]),
                            "no_change_baseline_rms": ratio_row(ra["rms_deg"], rb["rms_deg"]),
                            "tapes": len(per_tape), "tapes_rms_within_20pct": sum(v["rms"]["within_20pct"] for v in per_tape.values()),
                            "tapes_stop_p90_within_20pct": sum(v["stop_p90"]["within_20pct"] for v in per_tape.values()), "per_tape": per_tape}
        out[kind] = {"twin": twin, **cell}
    results["test_C"]["C1_round8"]["by_split"] = out
    results["test_C"]["C1_round8"]["only_kpkd"] = r8_commands_check(a_runs, b_runs)  # commanded channels and configs only (NaN-safe config diff)
    log_step(results, "C1", "regraded by split (12 designated held-out / 30 repeats / return / all 43) from the same cached replays; "
                            "nothing predicted or fitted anew")
    return out


def c2_nominate(cache: Path, workers: int, results: dict[str, Any]) -> dict[str, Any]:
    """Nominate on the 2026-11-30 B logs (holdout split, the same search as real_logs_check 1b), then score on the unseen 2026-12-02 suite."""

    wait_for_peer()
    nov30 = rlc.case_1b(cache, workers, False, runs=NOV30_HOLDOUT, label="the 2026-11-30 G3 ladder v2 holdout runs (hgi1, 800 / 12 / 1.0)")
    keep = lambda b: {k: b[k] for k in ("verdict", "proposal", "gate_audit", "twin_fidelity", "deployed_si", "runs_count")}  # noqa: E731
    table = {row["label"]: {"cost_ratio": row["cost_ratio"], "gates": row["gates"], "kp_board": row["kp_board"], "kd_board": row["kd_board"]}
             for row in nov30["candidates"] if not row["family"].startswith("ki 0")}
    c2 = {"what": "TWIN-ONLY: candidates nominated by the deployed-stage search on the 2026-11-30 logs (model can11-r18a fixed, integral schedule / "
                  "feed-forward / tapes as logged), then the SAME candidates scored by twin replay of the unseen 2026-12-02 held-out suite's own "
                  "commands. No real log at a nominated gain exists (C3).",
          "nominate_on": {"runs": [str(p) for p in NOV30_HOLDOUT], **keep(nov30), "candidates": table}}
    results["test_C"]["C2_twin_only"] = c2
    log_step(results, "C2", f"nomination on 2026-11-30 written: {nov30['verdict'][:120]}")
    dec02 = rlc.case_1b(cache, workers, False)
    scored = {row["label"]: row["cost_ratio"] for row in dec02["candidates"] if not row["family"].startswith("ki 0")}
    labels = sorted(set(table) & set(scored))
    x, y = np.array([table[l]["cost_ratio"] for l in labels]), np.array([scored[l] for l in labels])
    rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    pick = nov30["proposal"]
    c2["scored_on_2026_12_02"] = {**keep(dec02), "candidates": {l: {"nov30_cost_ratio": table[l]["cost_ratio"], "dec02_cost_ratio": scored[l]} for l in labels},
                                  "spearman": float(np.corrcoef(rank(x), rank(y))[0, 1]), "pearson": float(np.corrcoef(x, y)[0, 1]),
                                  "nominated": None if pick is None else {"label": pick["label"], "nov30_cost_ratio": pick["cost_ratio"], "dec02_cost_ratio": scored.get(pick["label"])},
                                  "same_decision": (pick is None) == (dec02["proposal"] is None) and (pick is None or pick["label"] == (dec02["proposal"] or {}).get("label"))}
    results["test_C"]["C2_twin_only"] = c2
    log_step(results, "C2", "scored on 2026-12-02 (twin)")
    return c2


C3_ROOTS = ("/archive/datasets/bam_rig/onedof_2026-11-15", *sorted(str(p) for p in Path("/archive/datasets/bam_rig").glob("rack_2026-1[12]-*")))


def c3_search(results: dict[str, Any], listing: Path | None, *, run_scales: bool = True) -> dict[str, Any]:
    """Every CAN 11 session's board dump since 2026-11-15 (the onedof and rack_* folders; runtime/armhold-* never entered), grouped by the
    EFFECTIVE gains its runs commanded: board kp / kd x each run's per-command kp_scale / kd_scale, with the board's ki / ilimit."""

    if listing and listing.is_file():
        paths = listing.read_text().split()
    else:
        found = subprocess.run(["timeout", "1500", "find", *C3_ROOTS, "-path", "*/runtime/armhold-*", "-prune", "-o", "-name", "can11.cfg", "-path",
                                "*board_configs*", "-print"], capture_output=True, text=True, check=False)
        paths = found.stdout.split()
    levels: dict[str, dict[str, Any]] = {}
    unreadable = [path for path in paths if not Path(path).is_file()]  # WHY: a find killed by its time cap leaves a truncated last line
    paths = [path for path in paths if Path(path).is_file()]
    for path in paths:
        cfg = rlc.read_board_config(path)
        kp, kd, ki, ilimit = (cfg.get(f"servo.pid_position.{k}", math.nan) for k in ("kp", "kd", "ki", "ilimit"))
        session = Path(path).parent.parent
        scales = set()
        for meta in (session.glob("runs/s*_can11_*.json") if run_scales else ()):
            if ".cam_" in meta.name:
                continue
            try:
                args = json.loads(meta.read_text()).get("args") or {}
            except (OSError, ValueError):
                continue
            scales.add((float(args.get("kp_scale_cmd", 1.0) or 1.0), float(args.get("kd_scale_cmd", 1.0) or 1.0)))
        for kp_scale, kd_scale in sorted(scales) or [(math.nan, math.nan)]:
            key = f"effective kp {kp * kp_scale:g} / kd {kd * kd_scale:g} (board {kp:g} / {kd:g} x {kp_scale:g} / {kd_scale:g}), ki {ki:g}, ilimit {ilimit:g}"
            cell = levels.setdefault(key, {"sessions": 0, "examples": []})
            cell["sessions"] += 1
            if len(cell["examples"]) < 4:
                cell["examples"].append(str(session))
    where = (f"the listing {listing} (a find capped at 15 min over all of /archive/datasets/bam_rig, merged with a complete find over rack_2026-11-29 "
             "... rack_2026-12-02: ilimit 1.0 was first written to CAN 11 on 2026-11-30T08:53Z, so only those folders can hold an ilimit-1.0 log)"
             if listing and listing.is_file() else f"board_configs/can11.cfg under {list(C3_ROOTS)}")
    c3 = {"searched": where + "; runtime/armhold-* pruned; metadata only (board dumps, each session's run JSON args kp/kd_scale_cmd)", "dumps": len(paths),
          "unreadable_listing_lines": unreadable, "levels": dict(sorted(levels.items())),
          "ilimit_1_levels": sorted(k for k in levels if k.endswith("ilimit 1")),
          "run_scales_read": run_scales,
          "complete": bool(run_scales and not (listing and listing.is_file())),
          "note": None if run_scales else "PARTIAL: board dumps only; per-run kp/kd_scale_cmd NOT read (that pass timed out at 600 s on the idle "
                                          "I/O class); a session may still have sent other per-command scales (every run read elsewhere here sent 2 / 2)"}
    results["test_C"]["C3_search"] = c3
    save_results(results)
    return c3


def test_c(cache: Path, workers: int) -> dict[str, Any]:
    results = load_results()
    results.setdefault("test_C", {})
    c1_round8(cache, workers, results)
    c2_nominate(cache, workers, results)
    return results["test_C"]


# ======================================================================================================================== Test C4
C4_TWIN = "can11-r8e"  # the period-correct twin (adopted 2026-11-17T07:42:49Z, before round 8)
EXAMPLE = HERE.parent.parent / "examples" / "tune_gains_can11.py"  # the skill's CAN 11 wiring (given_servo, runner_feedforward, log_trace)


def _example():
    spec = importlib.util.spec_from_file_location("tune_gains_can11_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # WHY: its @dataclass classes look their module up in sys.modules while being defined
    spec.loader.exec_module(module)
    return module


def c4_setup(cache: Path) -> dict[str, Any]:
    """CAN 11 as round 8's A ran it, for the UNCHANGED deployed stage: the given model = twin can11-r8e set up on A's own run (A's bus voltage,
    A's board config and power settings: pendulum_twin.replay_setup), A's feed-forward args, A's envelope origin; the board as found = A's
    (stored 400 / 8 x2.0 per command, ki 16000, ilimit 0.5). The selector's logs = A's 30 repeats ONLY."""

    os.environ.setdefault("TUNE_GAINS_SCENES", str(cache / "scenes"))
    ex = _example()
    from bam_rack_twin import pendulum_twin as pt

    a_runs = r8_runs(R8_A)
    repeats = [path for path in a_runs if r8_split(path) == "repeat"]
    held = [path for path in a_runs if r8_split(path) == "held_out"]
    real, run, label, parameters, bus_v = pt.replay_setup("can11", repeats[0], twin=C4_TWIN)
    joint = pt.joint_twin(run.station, parameters, scene_dir=str(cache / "scenes"))
    pid = run.station.output_pid()
    feedforward, ff_args = ex.runner_feedforward(repeats[0])
    origin = float(ff_args["origin_rad"])
    travel = min(ex.WINDOW_BOARD_RAD[1] - origin, origin - ex.WINDOW_BOARD_RAD[0])
    servo = ex.given_servo(parameters, joint.axis_inertia_kg_m2, pid, feedforward,
                           envelope={"origin_rad": origin, "travel_rad": travel, "max_speed_rad_s": ex.MAX_SPEED_RAD_S})
    # WHY relabel: given_servo's strings name the twin of record (r18a); the terms here are r8e's, set up on A's run
    priors = dataclasses.replace(servo.priors, source=f"twin {C4_TWIN} ({parameters.version}) set up on round-8 A {repeats[0].name} (bus {bus_v:.1f} V), "
                                                      "board torque units (each term / torque_scale), as examples/tune_gains_can11.given_servo builds it")
    servo = dataclasses.replace(servo, priors=priors, part=f"moteus r4.11 + JMC 60ASM200 + 10:1 (twin {C4_TWIN})",
                                notes=(f"C4: GIVEN MODEL = TWIN {C4_TWIN} on round-8 A's own setup ({label}).",) + tuple(servo.notes[1:]))
    return {"ex": ex, "servo": servo, "repeats": repeats, "held": held, "pid": pid, "parameters": parameters, "bus_v": bus_v, "label": label,
            "ff_args": {k: v for k, v in ff_args.items() if k.startswith("ff_") or k in ("origin_rad", "kp_scale_cmd", "kd_scale_cmd")}}


def c4_log_trace(log: Mapping[str, Any], servo: Any):
    """examples/tune_gains_can11.log_trace with ONLY the tape's name changed (its name parsing assumes the 2026-12-02 folder layout): the
    logged reference from the end of the prelude as a "samples" tape about the servo's origin, the board as run (gains, ki, ilimit)."""

    from pidtuna.types import Controller, Gains, Tape, Trace

    keep = np.asarray(log["t"]) >= float(log["prelude_s"])
    t = np.asarray(log["t"], float)[keep]
    t = t - t[0]
    q_ref, qd_ref = np.asarray(log["q_ref"], float)[keep], np.asarray(log["qd_ref"], float)[keep]
    origin = float(servo.envelope.origin_rad or 0.0)
    legs = tuple((float(a), float(b - origin), float(c)) for a, b, c in zip(t, q_ref, qd_ref))
    tape = Tape(name=f"round8 A/{Path(log['source']).name.split('_')[0]}", kind="samples", legs=legs, motion_class="deployment")
    gains = log["gains"]
    controller = Controller(Gains(kp=gains["kp_si"], kd=gains["kd_si"], ki=gains["ki"] / rlc.TAU, ilimit=gains["ilimit"]), servo.feedforward,
                            label="as run: stored 400 / 8 x2.0 per command, hold integral")
    return Trace(tape=tape, controller=controller, t=t, q=np.asarray(log["q"], float)[keep], qd=np.asarray(log["qd"], float)[keep],
                 tau_nm=np.asarray(log["tau"], float)[keep], q_target=q_ref, qd_target=qd_ref, tau_ff_nm=np.asarray(log["ff"], float)[keep],
                 torque_cap_nm=float(log["cap_nm"]), prelude_s=0.0, reason=str(log["reason"]), source=str(log["source"]))


def _board_of(gains, scale: tuple[float, float] = (2.0, 2.0)) -> dict[str, float]:
    """Effective SI gains -> the board's stored registers (per rev) at the runner's per-command scale."""

    return {"kp": gains.kp * rlc.TAU / scale[0], "kd": gains.kd * rlc.TAU / scale[1], "ki": gains.ki * rlc.TAU,
            **({"ilimit": float(gains.ilimit)} if gains.ilimit is not None else {})}


def c4_choose(cache: Path, results: dict[str, Any]) -> dict[str, Any]:
    """The pre-registered choice: robot_skills deployed.propose(servo.with_gains(found), found, traces, twin_of(servo), Objective()) on A's
    30 repeats - the ProposeFromLogs leaf's own call (examples/tune_gains_can11.proposal_candidates), default Objective, no gate edited.
    Nothing of the 12 designated held-out trajectories (nor B) is read here."""

    sys.path[:0] = [str(ROBOT_SKILLS_SRC)]
    from pidtuna import Objective
    from pidtuna.gains import bandwidth_of
    from pidtuna.tune import cost
    from robot_skills.skills.tune_gains import deployed

    setup = c4_setup(cache)
    ex, servo = setup["ex"], setup["servo"]
    logs = rlc.load_pendulum_logs(setup["repeats"], group="round 8 A repeats", level="A")
    traces = [c4_log_trace(log, servo) for log in logs]
    outside = [f"{trace.tape.name}: {why}" for trace in traces if (why := ex._fits(trace.tape, servo))]
    found = servo.gains
    objective = Objective()
    began = time.perf_counter()
    proposal = deployed.propose(servo.with_gains(found), found, traces, deployed.twin_of(servo), objective, feedforward=servo.feedforward)
    seconds = time.perf_counter() - began
    reference = cost(proposal.twin_deployed, proposal.twin_deployed, objective)
    bar = 1.0 - objective.min_improvement
    rows = [{"label": row["label"], "board": _board_of(row["gains"]), "kp_si": row["gains"].kp, "kd_si": row["gains"].kd, "ki_si": row["gains"].ki,
             "ilimit": row["gains"].ilimit, "zeta_given_model": bandwidth_of(row["gains"], servo.priors)[1], "cost_ratio": row["cost"] / reference,
             "rejected": list(row["rejected"]), "tracking_rms_deg": row["score"].tracking_rms_mrad * DEG / 1e3,
             "stop_p90_deg": row["score"].stop_p90_mrad * DEG / 1e3} for row in proposal.candidates]
    finite = [row for row in rows if math.isfinite(row["cost_ratio"])]
    admissible = [row for row in finite if not row["rejected"]]
    best_admissible = min(admissible, key=lambda row: row["cost_ratio"]) if admissible else None
    cheapest = min(finite, key=lambda row: row["cost_ratio"]) if finite else None
    if proposal.fidelity > 0.30:
        binding = f"twin fidelity: the fixed twin is {100 * proposal.fidelity:.0f} % off the logs' tracking (> 30 %)"
    elif proposal.changes:
        binding = "none (a proposal)"
    elif best_admissible is None or best_admissible["cost_ratio"] > bar:
        winners = [row for row in finite if row["cost_ratio"] <= bar]
        binding = ("min_improvement: no candidate reaches the bar even with its gates ignored (cheapest "
                   f"{cheapest['label']} x{cheapest['cost_ratio']:.3f}, bar x{bar:.2f})" if not winners else
                   "the gates on every candidate under the bar: " + " | ".join(f"{row['label']} x{row['cost_ratio']:.3f}: {'; '.join(row['rejected'])}" for row in winners))
    else:
        binding = "?"
    lifted = (None if best_admissible is None else
              {"label": best_admissible["label"], "board": best_admissible["board"], "cost_ratio": best_admissible["cost_ratio"],
               "beats_bar": best_admissible["cost_ratio"] <= bar, "what": "TWIN-ONLY: fine_tune's cheapest admissible candidate with the fidelity gate "
                                                                            "lifted (no other gate touched); never flown"})
    deployed_board = _board_of(found)
    choice = {
        "what": c4_choose.__doc__.split("\n\n")[0].strip(),
        "selector_code": {"call": "robot_skills.skills.tune_gains.deployed.propose + twin_of -> pidtuna.finetune.fine_tune", "robot_skills_head": "754b16d",
                          "objective": "pidtuna Objective() defaults", "servo_built_by": "examples/tune_gains_can11.given_servo / runner_feedforward / log_trace"},
        "logs": [str(p) for p in setup["repeats"]], "logs_outside_envelope": outside, "twin_setup": {"twin": C4_TWIN, "label": setup["label"], "bus_v": setup["bus_v"],
        "parameters_version": setup["parameters"].version}, "feedforward_args": setup["ff_args"],
        "priors": {k: v for k, v in dataclasses.asdict(servo.priors).items() if k != "ci95"}, "loop": dataclasses.asdict(servo.loop),
        "deployed": {"board": deployed_board, "kp_si": found.kp, "kd_si": found.kd, "ki_si": found.ki, "ilimit": found.ilimit,
                     "zeta_given_model": bandwidth_of(found, servo.priors)[1]},
        "CHOICE": "STAY" if not proposal.changes else "PROPOSE",
        "proposed": {"board": _board_of(proposal.proposed), "kp_si": proposal.proposed.kp, "kd_si": proposal.proposed.kd, "ki_si": proposal.proposed.ki,
                     "ilimit": proposal.proposed.ilimit},
        "predicted_cost_ratio": proposal.predicted_gain, "fidelity": proposal.fidelity, "binding_gate": binding, "notes": list(proposal.notes),
        "logged": {"tracking_rms_deg": proposal.logged.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": proposal.logged.stop_p90_mrad * DEG / 1e3},
        "twin_deployed": {"tracking_rms_deg": proposal.twin_deployed.tracking_rms_mrad * DEG / 1e3, "stop_p90_deg": proposal.twin_deployed.stop_p90_mrad * DEG / 1e3},
        "candidates": rows, "fidelity_gate_lifted_step": lifted, "seconds": seconds,
        "B_can_validate": None,
    }
    c4_annotate(choice)
    results.setdefault("test_C4", {})["choice"] = choice
    log_step(results, "C4", "PRE-REGISTERED: the selector's choice on round-8 A's 30 repeats written; the 12 designated held-out trajectories and B "
                            "not read. " + choice["line"])
    return choice


def c4_annotate(choice: dict[str, Any]) -> dict[str, Any]:
    """The choice's one line and notes, from its own numbers (wording only)."""

    chosen = choice["proposed"]["board"]
    choice["B_can_validate"] = bool(abs(chosen["kp"] - 800.0) < 0.5 and abs(chosen["kd"] - 12.0) < 0.05)
    lifted = choice.get("fidelity_gate_lifted_step")
    binds = choice["fidelity"] > 0.30
    if lifted:
        lifted["what"] = ("TWIN-ONLY: fine_tune's cheapest admissible candidate with the fidelity gate lifted; never flown" if binds else
                          f"the fidelity gate did NOT bind ({100 * choice['fidelity']:.1f} % <= 30 %): lifting it leaves the choice unchanged; this is "
                          "only the cheapest admissible candidate (TWIN-ONLY, never flown)" + ("" if lifted["beats_bar"] else ", and it does not reach the bar"))
    pd_only = [row for row in choice["candidates"] if (row.get("ilimit") or 0.0) == 0.0]
    same = next((row for row in choice["candidates"] if abs(row["board"]["kp"] - choice["deployed"]["board"]["kp"]) < 0.5
                 and abs(row["board"]["kd"] - choice["deployed"]["board"]["kd"]) < 0.05), None)
    choice["integral_note"] = (f"{len(pd_only)} of {len(choice['candidates'])} candidates are spelled ki {choice['deployed']['board']['ki']:g} with ilimit 0 "
                               "(pidtuna gains.board_spelling: PD only), while the deployed keeps its hold integral (ilimit "
                               f"{choice['deployed']['ilimit']:g})" + (f"; the deployed kp / kd without the integral ({same['label']}) costs x{same['cost_ratio']:.3f}"
                                                                       if same else ""))
    choice["line"] = (f"Selector from 400 / 8 on A's 30 repeats: {choice['CHOICE']} -> board kp {chosen['kp']:.1f} / kd {chosen['kd']:.2f} "
                      f"(predicted cost ratio {choice['predicted_cost_ratio']:.3f}); binding: {choice['binding_gate']}; fidelity "
                      f"{100 * choice['fidelity']:.1f} % ({'binds' if binds else 'does not bind'}); "
                      + ("no admissible candidate" if not lifted else
                         ("with it lifted (twin-only): " if binds else "lifting it changes nothing; nearest admissible candidate (twin-only): ")
                         + f"{lifted['label']} = kp {lifted['board']['kp']:.0f} / kd {lifted['board']['kd']:.2f}"
                         + f" (ilimit {lifted['board'].get('ilimit', 'as found')}) x{lifted['cost_ratio']:.3f}"))
    return choice


def c4_score(cache: Path, workers: int, results: dict[str, Any]) -> dict[str, Any]:
    """Score the pre-registered choice (and, twin-only, the fidelity-gate-lifted step) by twin replay of the 12 designated held-out A runs'
    own commands through can11-r8e at those gains, against the same runs at A's as-found 400 / 8; the real A held-out logs give the twin's
    own error there. B validates directly only if the choice is 800 / 12."""

    from pidtuna import Objective
    from pidtuna.tune import cost

    choice = results["test_C4"]["choice"]
    held = [path for path in r8_runs(R8_A) if r8_split(path) == "held_out"]
    log_step(results, "C4", "scoring starts: the 12 designated held-out A runs loaded now")
    logs = rlc.load_pendulum_logs(held, group="round 8 A held-out", level="A")
    arms = {"as_found 400 / 8": {}}
    chosen = choice["proposed"]["board"]
    if choice["CHOICE"] != "STAY":
        arms["choice"] = chosen
    if choice.get("fidelity_gate_lifted_step"):
        name = ("fidelity gate lifted (twin-only)" if choice["fidelity"] > 0.30 else "nearest admissible candidate, not chosen (twin-only)")
        arms[name] = choice["fidelity_gate_lifted_step"]["board"]
    specs, index = [], []
    for name, board in arms.items():
        for log, path in zip(logs, held):
            specs.append(rlc.twin_spec(path, board=board, twin=C4_TWIN, tag=f"C4 {name}"))
            index.append(name)
    wait_for_peer()
    replays = rlc.run_twin_jobs(specs, cache, workers)
    n = len(held)
    scores = {}
    for i, name in enumerate(arms):
        traces = [rlc.twin_trace(log, r, label=name) for log, r in zip(logs, replays[i * n : (i + 1) * n])]
        scores[name] = rlc.metrics(traces)
    real = rlc.metrics([rlc._trace(log) for log in logs])
    objective = Objective()
    reference = scores["as_found 400 / 8"]["score"]
    out = {"held_out_runs": [str(p) for p in held], "arms_board": arms, "real_A_held_out": rlc._public(real),
           "twin": {name: {**rlc._public(m), "cost_ratio_vs_as_found": cost(m["score"], reference, objective) / cost(reference, reference, objective)}
                    for name, m in scores.items()},
           "twin_fidelity_on_held_out": {"rms": ratio_row(scores["as_found 400 / 8"]["rms_deg"], real["rms_deg"]),
                                         "stop_p90": ratio_row(scores["as_found 400 / 8"]["stop_p90_deg"], real["stop_p90_deg"])},
           "B_can_validate": choice["B_can_validate"],
           "B_note": ("the choice is 800 / 12: round-8 B's real held-out runs validate it directly" if choice["B_can_validate"] else
                      f"B (stored 800 / 12) cannot validate this choice (stored kp {chosen['kp']:.1f} / kd {chosen['kd']:.2f}): only the twin-scored number exists")}
    if choice["CHOICE"] == "STAY":
        out["choice_score"] = "STAY: the choice IS the as-found 400 / 8; its held-out twin cost ratio is 1 by construction"
    results["test_C4"]["score"] = out
    log_step(results, "C4", "scored on the 12 designated held-out trajectories (twin replay)")
    return out


# ======================================================================================================================== plots
def plots(results: Mapping[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    w = results.get("test_W")
    if w and "scored_on_r2" in w.get("held_out", {}):
        h = w["held_out"]["scored_on_r2"]
        names = {"revolute_11": "W1", "revolute_14": "W2", "revolute_17": "W3"}
        predictors = [("runner twin (archived 09:09:17Z)", "runner_twin", "absolute", "#f6ad55"), ("runner twin x real r1 / twin r1", "runner_twin", "scaled_by_r1", "#dd6b20"),
                      ("PID tuna m9 (3871fecc8)", "pid_tuna_m9", "absolute", "#90cdf4"), ("m9 x real r1 / twin r1", "pid_tuna_m9", "scaled_by_r1", "#3182ce"),
                      ("selector's twin (ServoSim, ledger priors)", "selector_twin", "absolute", "#c6f6d5"), ("selector twin x real r1 / twin r1", "selector_twin", "scaled_by_r1", "#38a169")]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [3, 1.4]})
        x = np.arange(len(W_TUNED))
        width = 0.13
        for i, (label, source, kind, color) in enumerate(predictors):
            axes[0].bar(x + (i - 2.5) * width, [100 * (h[source][j][kind]["ratio"] - 1) for j in W_TUNED], width, label=label, color=color, edgecolor="#2d3748", lw=0.3)
        axes[0].axhspan(-100 * BAND, 100 * BAND, color="#2f855a", alpha=0.08)
        axes[0].axhline(0, color="k", lw=0.6)
        axes[0].set_xticks(x, [names[j] for j in W_TUNED])
        axes[0].set_ylabel("predicted / real r2 tracking RMS - 1 (%)")
        axes[0].set_title("Wrist r1 (kp 150) -> r2 (kp 300): tracking RMS at r2 predicted from data before 09:09:20Z\n(each predictor against real r2 under its own scorer; band = +-20 %)", fontsize=10)
        axes[0].legend(fontsize=7, ncol=2)
        js = {"runner twin": h["runner_twin"]["J"]["absolute"]["ratio"], "runner twin scaled": h["runner_twin"]["J"]["scaled_by_r1"]["ratio"],
              "m9": h["pid_tuna_m9"]["J"]["absolute"]["ratio"], "m9 scaled": h["pid_tuna_m9"]["J"]["scaled_by_r1"]["ratio"]}
        axes[1].bar(range(len(js)), [100 * (v - 1) for v in js.values()], color=["#2f855a" if abs(v - 1) <= BAND else "#c53030" for v in js.values()])
        axes[1].axhspan(-100 * BAND, 100 * BAND, color="#2f855a", alpha=0.08)
        axes[1].axhline(0, color="k", lw=0.6)
        axes[1].set_xticks(range(len(js)), list(js), rotation=25, ha="right", fontsize=8)
        axes[1].set_ylabel("predicted J / real J at r2 - 1 (%)")
        axes[1].set_title("J (all four joints)")
        fig.tight_layout()
        path = OUT / "heldout_wrist_r1_to_r2.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made.append(path.name)
    c1 = (results.get("test_C") or {}).get("C1_round8")
    if c1 and "by_split" in c1:
        split = c1["by_split"]
        tapes = list(split["held_out"]["held_out (12 designated trajectories)"]["per_tape"]) + list(split["held_out"]["repeat (30)"]["per_tape"])
        fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
        x = np.arange(len(tapes))
        for row, metric in enumerate(("rms", "stop_p90")):
            ax = axes[row]
            for i, (kind, color) in enumerate((("held_out", "#2b6cb0"), ("retrospective", "#a0aec0"))):
                cells = {**split[kind]["held_out (12 designated trajectories)"]["per_tape"], **split[kind]["repeat (30)"]["per_tape"]}
                values = [100 * (cells[t][metric]["ratio"] - 1) for t in tapes]
                ax.bar(x + (i - 0.5) * 0.38, np.clip(values, -100, 200), 0.38, color=color, label=f"{split[kind]['twin']} ({kind.replace('_', '-')})")
            ax.axhspan(-100 * BAND, 100 * BAND, color="#2f855a", alpha=0.08)
            ax.axhline(0, color="k", lw=0.6)
            ax.axvline(len(split["held_out"]["held_out (12 designated trajectories)"]["per_tape"]) - 0.5, color="k", lw=0.8, ls="--")
            ax.set_ylabel(f"predicted / real {'RMS' if metric == 'rms' else 'stop p90'} at B - 1 (%)", fontsize=8)
            ax.legend(fontsize=8, loc="upper right")
        axes[1].set_xticks(x, tapes, rotation=35, ha="right", fontsize=8)
        held = split["held_out"]["held_out (12 designated trajectories)"]
        axes[0].set_title("CAN 11 round 8: B (800 / 12) predicted from A (400 / 8) alone, ki / ilimit unchanged. Left of the dashed line: the 12 designated "
                          f"held-out trajectories\n(can11-r8e: RMS {held['tapes_rms_within_20pct']}/12, stop p90 {held['tapes_stop_p90_within_20pct']}/12 within "
                          "+-20 %); right: the 6 repeated tapes (5 runs each). Clipped at +200 %.", fontsize=9)
        fig.tight_layout()
        path = OUT / "heldout_can11_round8.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made.append(path.name)
    c2 = (results.get("test_C") or {}).get("C2_twin_only")
    if c2 and "scored_on_2026_12_02" in c2:
        cands = c2["scored_on_2026_12_02"]["candidates"]
        fig, ax = plt.subplots(figsize=(6.5, 6))
        xs, ys = [v["nov30_cost_ratio"] for v in cands.values()], [v["dec02_cost_ratio"] for v in cands.values()]
        ax.scatter(xs, ys, c="#2b6cb0")
        for label, v in cands.items():
            ax.annotate(label.split(": ")[-1], (v["nov30_cost_ratio"], v["dec02_cost_ratio"]), fontsize=6, xytext=(4, 2), textcoords="offset points")
        lo, hi = min(xs + ys) * 0.95, max(xs + ys) * 1.05
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.6)
        ax.axvline(0.9, color="#c53030", lw=0.6, ls="--")
        ax.axhline(0.9, color="#c53030", lw=0.6, ls="--")
        ax.set_xlabel("twin cost / deployed, nominated on 2026-11-30 logs")
        ax.set_ylabel("twin cost / deployed, scored on unseen 2026-12-02 logs")
        ax.set_title(f"CAN 11 candidates, TWIN ONLY (Spearman {c2['scored_on_2026_12_02']['spearman']:.2f}); dashed = the 10 % bar", fontsize=9)
        fig.tight_layout()
        path = OUT / "heldout_can11_nominate_twin_only.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made.append(path.name)
    return made


def summary(results: Mapping[str, Any]) -> dict[str, Any]:
    """The headline lines, computed from the stored results (nothing typed by hand), and what evidence is still missing."""

    out: dict[str, Any] = {}
    w = results.get("test_W") or {}
    if "scored_on_r2" in w.get("held_out", {}):
        s = w["held_out"]["scored_on_r2"]
        fmt = lambda row: f"x{row['ratio']:.2f} {'PASS' if row['within_20pct'] else 'FAIL'}"  # noqa: E731
        out["W_prediction"] = "; ".join(
            f"{name}: J abs {fmt(s[key]['J']['absolute'])}, J scaled {fmt(s[key]['J']['scaled_by_r1'])}, tracking W1/W2/W3 abs "
            + "/".join(fmt(s[key][j]["absolute"]) for j in W_TUNED) + ", scaled " + "/".join(fmt(s[key][j]["scaled_by_r1"]) for j in W_TUNED)
            for name, key in (("runner twin", "runner_twin"), ("PID tuna m9", "pid_tuna_m9")))
        out["W_selector"] = w.get("selector_choice")
        out["W_only_kpkd"] = w.get("only_kpkd", {}).get("verdict")
    c1 = (results.get("test_C") or {}).get("C1_round8") or {}
    if "by_split" in c1:
        lines = []
        for kind in ("held_out", "retrospective"):
            cell = c1["by_split"][kind]
            for subset in ("held_out (12 designated trajectories)", "all 43"):
                c = cell[subset]
                lines.append(f"{cell['twin']} ({kind}) {subset}: pooled RMS x{c['pooled_rms']['ratio']:.3f}, stop p90 x{c['pooled_stop_p90']['ratio']:.2f}; "
                             f"tapes RMS {c['tapes_rms_within_20pct']}/{c['tapes']}, stop p90 {c['tapes_stop_p90_within_20pct']}/{c['tapes']} within +-20 %")
        out["C1_round8"] = lines
    c2 = (results.get("test_C") or {}).get("C2_twin_only") or {}
    if "scored_on_2026_12_02" in c2:
        out["C2_twin_only"] = (f"nominated on 2026-11-30: {c2['nominate_on']['verdict'][:160]} | on unseen 2026-12-02 (twin): "
                               f"{c2['scored_on_2026_12_02']['verdict'][:120]} | rank agreement Spearman {c2['scored_on_2026_12_02']['spearman']:.2f}")
    c3 = (results.get("test_C") or {}).get("C3_search") or {}
    if c3 and "status" in c3:
        out["C3_search"] = c3["status"].split(":")[0] + ". " + c3.get("answer", "")
    elif c3:
        out["C3_search"] = (f"{c3['dumps']} CAN 11 board dumps; ilimit 1.0 gain levels: {c3.get('ilimit_1_levels')}"
                            + ("" if c3.get("run_scales_read") else " (PARTIAL: board dumps only, per-run command scales not read)"))
    c4 = results.get("test_C4") or {}
    if "choice" in c4:
        out["C4_choice (pre-registered)"] = c4["choice"]["line"]
    if "score" in c4:
        sc = c4["score"]
        out["C4_score"] = (" | ".join(f"{name}: twin cost x{v['cost_ratio_vs_as_found']:.3f}, RMS {v['rms_deg']:.4f} deg, stop p90 {v['stop_p90_deg']:.4f} deg"
                                      for name, v in sc["twin"].items()) + f" | real A held-out RMS {sc['real_A_held_out']['rms_deg']:.4f} deg | " + sc["B_note"])
    out["missing_for_a_real_pd_only_improvement_claim"] = [
        "a REAL run at a gain the selector itself NOMINATED (every real kp / kd change here was chosen by people or ladders, not by the selector)",
        "for the wrist: a twin that passes the selector's own 30 % fidelity gate on r1-style logs (the fixed single-joint twin is 46-52 % off), "
        "so the deployed stage would propose at all; then a real run at its proposed step (wn x1.15), not a 2x jump",
        "for CAN 11 at the flashed integral (ilimit 1.0): any real log at a kp / kd other than 800 / 12 (C3 found none)",
        "stop error: no twin here predicts stop p90 within +-20 % on held-out trajectories (round 8: 0/12 with the held-out twin), while the "
        "selector's cost weighs stops equally with tracking",
        "A / B interleaving: round 8 ran A then B 20 min apart, the wrist r1 then r2 38 s apart; drift between sessions is not separated from the gains",
    ]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_wrist-arm-worker":
        return _wrist_arm_worker(argv[1], argv[2])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("wrist", "can11", "can11-regrade", "can11-search", "can11-c4-choose", "can11-c4-score", "plots", "all"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=Path, default=rlc.CACHE)
    parser.add_argument("--can11-listing", type=Path, default=None, help="a saved find of can11.cfg dumps (else the search runs here)")
    parser.add_argument("--no-run-scales", action="store_true", help="C3: board dumps only, skip reading each session's run JSONs")
    args = parser.parse_args(argv)
    if args.what in ("wrist", "all"):
        test_w(args.cache, args.workers)
    if args.what in ("can11", "all"):
        test_c(args.cache, args.workers)
    if args.what in ("can11-regrade", "all"):
        results = load_results()
        c1_regrade(args.cache, args.workers, results)
    if args.what == "can11-c4-choose":
        c4_choose(args.cache, load_results())
    if args.what == "can11-c4-score":
        c4_score(args.cache, args.workers, load_results())
    if args.what in ("can11-search", "all"):
        results = load_results()
        results.setdefault("test_C", {})
        c3_search(results, args.can11_listing, run_scales=not args.no_run_scales)
    results = load_results()
    if "selector" in (results.get("test_W") or {}).get("held_out", {}):
        w = results["test_W"]
        w["selector_choice"] = selector_choice_line(w["held_out"]["selector"], w["real_r2"]["pidtuna_score_selector_window"])
    if args.what != "can11-search":  # WHY: the search runs outside the runner venv (no matplotlib there is promised)
        results["images"] = plots(results)
    results["summary"] = summary(results)
    results["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results["script"] = str(Path(__file__).resolve())
    save_results(results)
    print(f"wrote {RESULTS} and {results.get('images')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
