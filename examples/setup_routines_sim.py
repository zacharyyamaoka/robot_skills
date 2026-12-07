"""The four setup routines on the bam_fb_v2 sim twin, three hidden cells, one truth table, one exit code.

    /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- nice -n 19 /usr/bin/python3 \
        <robot_skills>/examples/setup_routines_sim.py --seeds 7 11 23 --out <folder>

Zach, Daily Note Dec 3 2026: "I kinda feel Like I want to see each of these routines in simulation" - joint homing, conveyor
belt probing, hand-eye calibration, background image capture - with the results saved into the deployment folder. His rule:
prove in sim that an algorithm recovers a HIDDEN ground truth before hardware.

This file adds no routine and no sim. Per seed it runs examples/power_on_sim.py's COLD plug-in (`--only cold`: nothing
recorded yet, so PowerOn.xml runs every routine: Home, HandEyeCalibration with its belt touches, CaptureBackground,
FeelConveyor + FitConveyor, ticked by robot_bt with the real leaves) in its own process, on a hidden cell drawn from the
seed (power_on_sim.draw_cell: the start pose, the conveyor, the camera, the hand-eye world) plus the five-bar's hidden
power-up encoder offsets drawn here (`draw_fivebar_offsets_deg`, passed as --fivebar-offsets-deg). It then reads each
seed's summary.json into rows of hidden truth vs recovered value and gates each row with a threshold that already lives
somewhere (`GATES`, each naming its source). Exit 0 only when every routine ran and passed on every seed.

Writes <out>/seed_<n>/ (power_on_sim's run folder: deployment/bam_fb_v2/ the deployment-style result set the routines
wrote, truth/ the hidden cell, never read by the tree; summary.json; <n>.log), <out>/truth_table.json and
<out>/truth_table.md. Standard library only, so the orchestration and its tests (tests/test_setup_routines_sim.py) import
without the sim stack; the sim runs in power_on_sim.sh's environment.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUTINES = ("homing", "conveyor_probing", "hand_eye", "background")
#: the PowerOn actions (power_on.ROUTINES names) each of Zach's routines needs to have run
RAN_BY = {"homing": ("home",), "conveyor_probing": ("conveyor_touch", "conveyor_fit"), "hand_eye": ("hand_eye", "belt_touches"),
          "background": ("background",)}
PROOF_KEY = {"homing": "homing", "conveyor_probing": "conveyor", "hand_eye": "hand_eye", "background": "background"}
DEFAULT_SEEDS = (7, 11, 23)


@dataclass(frozen=True)
class Gate:
    quantity: str
    unit: str
    limit: float      # |error| allowed
    source: str       # where the number already lives (never made up here)


GATES: dict[str, tuple[Gate, ...]] = {
    "homing": (Gate("worst |zero error|", "deg", 0.1, "sim2real sim/homing/routine_ruler.py GATE_DEG (the MuJoCo rung's 0.1 deg)"),),
    "conveyor_probing": tuple(Gate(q, u, limit, "robot_skills tests/test_calibrate_conveyor_sim.py LIMITS") for q, u, limit in (
        ("belt height at the reference", "mm", 0.3), ("belt tilt across (left up)", "deg", 0.05), ("belt tilt along", "deg", 0.05))),
    "hand_eye": (Gate("camera position", "mm", 5.0,
                      "Zach 2026-12-04, bam_ws memory feedback-hand-eye-5mm-ok (\"even within like 5 mm is ok for now\")"),),
    "background": (Gate("p95 |depth - true depth|", "mm", 6.0, "bam_belt_background BuilderConfig.belt_tol_m (6 mm belt cluster)"),
                   Gate("coverage shortfall", "fraction", 0.05, "bam_belt_background BuilderConfig.min_coverage (0.95)")),
}

#: What does not run in sim the way the brief asks, the missing piece, and the smallest change that would fix it.
NOT_RUNNABLE: tuple[Mapping[str, str], ...] = (
    {"what": "one twin for all four routines",
     "missing": "the routines run on three separate sims with their own hidden truths and base frames: homing on sim2real's "
                "FullArmHomingPlant (MuJoCo), the hand-eye on the hand-eye box's belt_hover_sim world (the real rig's frame, "
                "belt at x -0.49..-0.19 m), background + conveyor on conveyor_cell_sim's contact twin (belt at x +0.35 m); "
                "the zeros the homing recovers are not the zeros the hand-eye or conveyor sims run on",
     "smallest_fix": "have PowerOnSimCell hand the homing's error (recovered minus hidden offset, per joint) to the hand-eye "
                     "World(zeros=...) and the conveyor twin's FivebarNominal, so a homing error shows up downstream; one "
                     "shared sim2real RobotTwin under all three is the full fix"},
    {"what": "opening the pick loop's twin from the output",
     "missing": "pick_loop_agent rig.open_rig('twin_items') reads the rig's own record formats at /archive paths (rig_fixture."
                "RECORDS: full_arm/homed/latest.json + its fivebar homed map, a READY record, belt_touch_plane.json, the D435 "
                "hand-eye latest.json + joint_offsets.json, power_on_*.json); the PowerOn sim writes bam-homing/1, "
                "bam-camera-pose/1, BackgroundStore maps and bam-conveyor-calibration/1 instead",
     "smallest_fix": "an exporter that writes the sim run's records as a PICK_LOOP_RIG_FIXTURE folder (path-mirrored, the rig's "
                     "schemas), which open_rig already accepts as `PICK_LOOP_RIG_FIXTURE=<folder>`; needs the conveyor twin's "
                     "frame to be the rig's first (row above)"},
    {"what": "a different hidden camera pose per seed",
     "missing": "the hand-eye world's TRUE camera (belt_hover_sim truth T_cam) and its true belt (the 12-01 look_1201 plane) "
                "are the same on every seed; per seed only the prior the calibration starts from (the ruler's 1 deg / 10 mm "
                "cam_seed_err), the arm's hidden zeros and the noise are drawn. The hidden conveyor that probing recovers "
                "is conveyor_cell_sim's, drawn per seed",
     "smallest_fix": "in the hand-eye box's hand_eye_subtree_sim.World, draw a small per-seed transform onto tr['T_cam'] "
                     "(and TRUE_BELT) in __post_init__; every render already reads world.true_camera"},
    {"what": "PowerOn on origin/main",
     "missing": "the PowerOn tree, power_on.py and these sims (robot_skills ef2ee09) live on branch power-on-sim, never merged; "
                "the main checkout carries them as untracked copies",
     "smallest_fix": "merge origin/power-on-sim (merges clean onto origin/main f72faab; this lane carries it)"},
)


def draw_fivebar_offsets_deg(seed: int) -> dict[str, float]:
    """The five-bar drives' hidden power-up encoder offsets for this seed (sim2real fullarm_plant.FIVEBAR_HIDDEN_RAD's role:
    what the boards read at power-on is the joint plus an offset nothing may assume). Uniform in (-170, 170) deg."""
    rng = random.Random(f"setup-routines-sim/{int(seed)}")
    return {joint: round(rng.uniform(-170.0, 170.0), 3) for joint in ("J1", "J2", "C1")}


# ---------------------------------------------------------------------------------------------------------------- the rows

def _row(seed, routine, quantity, unit, hidden, recovered, error, gate: Gate | None, note: str = "") -> dict:
    passed = None if gate is None or error is None else bool(abs(float(error)) <= gate.limit)
    return {"seed": seed, "routine": routine, "quantity": quantity, "unit": unit, "hidden": hidden, "recovered": recovered,
            "error": error, "limit": None if gate is None else gate.limit, "source": "" if gate is None else gate.source,
            "passed": passed, "note": note}


def _gate(routine: str, quantity: str) -> Gate:
    return next(g for g in GATES[routine] if g.quantity == quantity)


def _translation_mm(T) -> list[float]:
    return [float(T[i][3]) * 1e3 for i in range(3)]


def _rpy_deg(T) -> list[float]:
    """(roll, pitch, yaw) deg with R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return [math.degrees(math.atan2(T[2][1], T[2][2])), math.degrees(-math.asin(max(-1.0, min(1.0, T[2][0])))),
            math.degrees(math.atan2(T[1][0], T[0][0]))]


def homing_rows(seed: int, proof: Mapping) -> list[dict]:
    gate = _gate("homing", "worst |zero error|")
    hidden = proof.get("fivebar_hidden_offset_deg") or {}
    rows = [_row(seed, "homing", "worst |zero error|", "deg", None, None, proof.get("worst_deg"), gate,
                 f"outcome {proof.get('outcome')}")]
    for joint, error in (proof.get("zero_error_deg") or {}).items():
        offset = hidden.get(joint)
        recovered = None if offset is None or error is None else offset + error
        rows.append(_row(seed, "homing", f"{joint} zero", "deg", offset, recovered, error, gate,
                         "hidden = the board's power-up encoder offset" if offset is not None else
                         "hidden = the wrist/claw board's sub-turn reading at this start (not exported by the plant)"))
    return rows


def conveyor_rows(seed: int, proof: Mapping) -> list[dict]:
    table = {r["quantity"]: r for r in proof.get("table") or []}
    rows = []
    for gate in GATES["conveyor_probing"]:
        r = table.get(gate.quantity)
        rows.append(_row(seed, "conveyor_probing", gate.quantity, gate.unit, None if r is None else r["truth"],
                         None if r is None else r["recovered"], None if r is None else r["error"], gate,
                         "" if r is not None else "missing from the fit's table"))
    return rows


def hand_eye_rows(seed: int, proof: Mapping) -> list[dict]:
    true_T, fit_T = proof.get("camera_true"), proof.get("camera_fit")
    if true_T is None or fit_T is None:
        return [_row(seed, "hand_eye", "camera position", "mm", None, None, None, _gate("hand_eye", "camera position"),
                     "no fitted camera")]
    hidden, recovered = _translation_mm(true_T), _translation_mm(fit_T)
    error = math.dist(hidden, recovered)
    picks = proof.get("pick_error_at_belt_mm") or {}
    return [_row(seed, "hand_eye", "camera position", "mm", hidden, recovered, error, _gate("hand_eye", "camera position"),
                 "fitted on the actual (encoder) joints at each stop"),
            _row(seed, "hand_eye", "camera rotation", "deg", _rpy_deg(true_T), _rpy_deg(fit_T),
                 proof.get("camera_rotation_error_deg"), None, "reported only: no rotation gate exists to cite"),
            _row(seed, "hand_eye", "worst pick error at the belt (48 places)", "mm", None, None, picks.get("worst"), None,
                 "reported only: Zach's 1 mm tool gate is about joint encoders; 5 mm holds for hand-eye (12-04)")]


def background_rows(seed: int, proof: Mapping) -> list[dict]:
    coverage = proof.get("coverage")
    return [_row(seed, "background", "p95 |depth - true depth|", "mm", None, None, proof.get("p95_abs_error_mm"),
                 _gate("background", "p95 |depth - true depth|"), "true depth = the ray-cast belt through the hidden camera"),
            _row(seed, "background", "coverage shortfall", "fraction", 1.0, coverage,
                 None if coverage is None else 1.0 - float(coverage), _gate("background", "coverage shortfall")),
            _row(seed, "background", "median depth - true depth", "mm", None, None, proof.get("median_error_mm"), None,
                 "reported only: the sim camera's +1 mm range bias")]


ROWS_OF = {"homing": homing_rows, "conveyor_probing": conveyor_rows, "hand_eye": hand_eye_rows, "background": background_rows}


def _cold(summary: Mapping) -> Mapping:
    return next((s for s in summary.get("scenarios") or [] if s.get("scenario") == "cold"), {})


def rows_from_summary(seed: int, summary: Mapping) -> list[dict]:
    """Every routine's hidden-vs-recovered rows from power_on_sim's summary.json (its cold plug-in)."""
    proof = _cold(summary).get("proof") or {}
    rows = []
    for routine in ROUTINES:
        p = proof.get(PROOF_KEY[routine])
        if p is not None:
            rows.extend(ROWS_OF[routine](seed, p))
    return rows


def verdicts_from_summary(seed: int, summary: Mapping, rows: Sequence[Mapping]) -> list[dict]:
    """One verdict per routine: it ran (the tree ran its actions, SUCCESS, agreeing with power_on_plan), every gated row
    passed, and the routine's own gates passed (the homing's outcome, the hand-eye subtree's report, the conveyor fit's
    full limits)."""
    cold = _cold(summary)
    ran, proof = set(cold.get("ran") or []), cold.get("proof") or {}
    out = []
    for routine in ROUTINES:
        why = []
        missing = [a for a in RAN_BY[routine] if a not in ran]
        p = proof.get(PROOF_KEY[routine])
        if missing or p is None:
            why.append(f"did not run ({', '.join(missing) or 'no proof'})")
        if cold.get("result") != "SUCCESS" or not cold.get("agrees"):
            why.append(f"PowerOn tick {cold.get('result')}, agrees with power_on_plan: {cold.get('agrees')}")
        mine = [r for r in rows if r["seed"] == seed and r["routine"] == routine and r["limit"] is not None]
        if p is not None and not mine:
            why.append("no gated row")
        why += [f"{r['quantity']}: |{r['error']}| over {r['limit']} {r['unit']}" for r in mine if r["passed"] is not True]
        if p is not None:
            own = {"homing": p.get("outcome") == "homed", "hand_eye": bool(p.get("passed_own_gates")),
                   "conveyor_probing": bool(p.get("passed")), "background": bool(p.get("passed"))}[routine]
            if not own:
                why.append({"homing": f"homing outcome {p.get('outcome')}",
                            "hand_eye": f"the subtree's own gates refused: {p.get('reasons')}",
                            "conveyor_probing": f"over the conveyor test's limits: {p.get('over_limit')}",
                            "background": "the background's own check failed"}[routine])
        out.append({"seed": seed, "routine": routine, "passed": not why, "why": "; ".join(why)})
    return out


# ---------------------------------------------------------------------------------------------------------------- the table

def _fmt(value, digits=3) -> str:
    if value is None:
        return "-"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(f"{float(v):.1f}" for v in value) + ")"
    return f"{float(value):.{digits}f}"


def write_tables(out: Path, seeds: Sequence[int], rows: Sequence[Mapping], verdicts: Sequence[Mapping], extra: Mapping) -> bool:
    passed = bool(verdicts) and all(v["passed"] for v in verdicts)
    doc = {"schema": "setup-routines-sim/1", "seeds": list(seeds), "passed": passed, "gates": {r: [asdict(g) for g in gs]
           for r, gs in GATES.items()}, "rows": list(rows), "verdicts": list(verdicts),
           "not_runnable": [dict(g) for g in NOT_RUNNABLE], **extra}
    (out / "truth_table.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    lines = [f"# Setup routines on the bam_fb_v2 sim twin: {'ALL PASS' if passed else 'NOT ALL PASS'}", "",
             f"Seeds {', '.join(map(str, seeds))}; PowerOn's cold plug-in per seed (examples/power_on_sim.py --only cold); "
             f"notes {json.dumps(extra.get('notes') or {})}.", "",
             "## Verdicts", "", "| seed | routine | verdict | why |", "|---|---|---|---|"]
    lines += [f"| {v['seed']} | {v['routine']} | {'pass' if v['passed'] else 'FAIL'} | {v['why']} |" for v in verdicts]
    lines += ["", "## Hidden truth vs recovered", "",
              "| seed | routine | quantity | unit | hidden | recovered | error | gate | pass |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = {True: "yes", False: "NO", None: "(reported)"}[r["passed"]]
        lines.append(f"| {r['seed']} | {r['routine']} | {r['quantity']} | {r['unit']} | {_fmt(r['hidden'])} | "
                     f"{_fmt(r['recovered'])} | {_fmt(r['error'], 4)} | {_fmt(r['limit'], 3)} | {ok} |")
    lines += ["", "## Gates and where each lives", ""]
    lines += [f"- {routine} / {g.quantity}: {g.limit} {g.unit} - {g.source}" for routine, gs in GATES.items() for g in gs]
    lines += ["", "## Not runnable in sim as asked", ""]
    lines += [f"- **{g['what']}**: {g['missing']}. Smallest fix: {g['smallest_fix']}." for g in NOT_RUNNABLE]
    (out / "truth_table.md").write_text("\n".join(lines) + "\n")
    return passed


# ---------------------------------------------------------------------------------------------------------------- the run

Runner = Callable[[int, Path, Mapping[str, float]], Path]


def power_on_runner(workers: int = 2, homing_start: str = "drawn") -> Runner:
    """Each seed in its own process through power_on_sim.sh (the twin's Python), its log beside its folder."""
    def run(seed: int, seed_out: Path, fivebar_offsets_deg: Mapping[str, float]) -> Path:
        log = seed_out.with_suffix(".log")
        command = ["bash", str(HERE / "power_on_sim.sh"), "--seed", str(seed), "--out", str(seed_out), "--only", "cold",
                   "--workers", str(workers), "--homing-start", homing_start, "--fivebar-offsets-deg", *(f"{j}={v}" for j, v in fivebar_offsets_deg.items())]
        began = time.time()
        with log.open("w") as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        print(f"   seed {seed}: power_on_sim exit {code} in {time.time() - began:.0f} s (log {log})", flush=True)
        return seed_out / "summary.json"

    return run


def run(seeds: Sequence[int], out: Path, runner: Runner, notes: Mapping | None = None) -> int:
    seeds = [int(s) for s in seeds]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError(f"three or more distinct seeds, each a different hidden cell (got {seeds})")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, verdicts, runs = [], [], {}
    for seed in seeds:
        offsets = draw_fivebar_offsets_deg(seed)
        print(f"== seed {seed}: hidden five-bar offsets {offsets} deg", flush=True)
        path = runner(seed, out / f"seed_{seed}", offsets)
        summary = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        seed_rows = rows_from_summary(seed, summary)
        seed_verdicts = verdicts_from_summary(seed, summary, seed_rows)
        rows += seed_rows
        verdicts += seed_verdicts
        runs[str(seed)] = {"summary": str(path), "deployment": str(out / f"seed_{seed}" / "deployment" / "bam_fb_v2"),
                           "truth": str(out / f"seed_{seed}" / "truth"), "fivebar_offsets_deg": offsets,
                           "code": summary.get("code")}
        for v in seed_verdicts:
            print(f"   {v['routine']}: {'pass' if v['passed'] else 'FAIL ' + v['why']}", flush=True)
    passed = write_tables(out, seeds, rows, verdicts, {"runs": runs, "notes": dict(notes or {})})
    print(f"{'ALL PASS' if passed else 'NOT ALL PASS'}: {out / 'truth_table.md'}", flush=True)
    return 0 if passed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The four setup routines on the bam_fb_v2 sim twin over hidden cells.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--out", required=True, help="the run folder (one seed_<n>/ per seed, truth_table.json/.md)")
    ap.add_argument("--workers", type=int, default=2, help="touch twin processes per seed")
    ap.add_argument("--homing-start", choices=("drawn", "calibration"), default="drawn",
                    help="power_on_sim's homing start: a drawn READY-family pose per seed (default) or CALIBRATION_START")
    a = ap.parse_args(argv)
    return run(a.seeds, Path(a.out).resolve(), power_on_runner(a.workers, a.homing_start), {"homing_start": a.homing_start})


if __name__ == "__main__":
    sys.exit(main())
